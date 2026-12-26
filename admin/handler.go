package admin

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
	"llm-api-router/pkg/log"
	"llm-api-router/proxy"
	"llm-api-router/trace"
)

// probeClient returns the client used to reach a server's /v1/models probe,
// routed through the proxy configured for the server's OpenAI protocol.
func probeClient(srv *domain.Server) (*http.Client, error) {
	transport, err := proxy.TransportFor(srv.ProxyURL(), srv.InsecureTLS, srv.TLSCACert)
	if err != nil {
		return nil, proxy.SanitizeError(err)
	}
	return &http.Client{Transport: transport, Timeout: 10 * time.Second, CheckRedirect: proxy.NoRedirect}, nil
}

// Handler serves the admin API for managing servers and routing rules.
type Handler struct {
	store     *config.Store
	metrics   *metrics.Store
	health    *config.HealthTracker
	rateLimit *config.RateLimiter
	trace     *trace.Store
	// onReload runs after a successful config reload: the client-facing
	// middleware chain is assembled from settings once, so a reload has to
	// rebuild it (main installs the hook).
	onReload func()
	// inboundDenied reports how many requests the client-facing rate limit has
	// turned away (nil = no limiter installed).
	inboundDenied func() int64
}

// NewHandler creates a new admin handler.
func NewHandler(store *config.Store, m *metrics.Store, health *config.HealthTracker, tr *trace.Store) *Handler {
	return &Handler{store: store, metrics: m, health: health, trace: tr}
}

// audit records a config-mutating admin write: who, from where, what changed.
// The GUI edits the live config, which holds every backend api_key, and the
// store keeps one generation of .bak — so without a log line "what changed
// routing at 03:14" is unrecoverable once the file is rewritten, and a box more
// than one person can reach has no answer for who did it. The actor is the peer
// address, never X-Forwarded-For (the same stance as RequestMetric.ClientIP: a
// header any client can write is no attribution), and the payload is never
// logged — the server body is where the api_key lives.
func (h *Handler) audit(req *http.Request, format string, args ...any) {
	actor := req.RemoteAddr
	if host, _, err := net.SplitHostPort(actor); err == nil {
		actor = host
	}
	log.Infof("[admin] %s %s %s", actor, req.Method, fmt.Sprintf(format, args...))
}

// SetRateLimiter installs the rate limiter whose cooldown the server list
// reports. Installed separately (like the per-server limit overrides) so the
// handler's existing call sites stay as they are.
func (h *Handler) SetRateLimiter(rl *config.RateLimiter) {
	h.rateLimit = rl
}

// SetOnReload installs the hook run after POST /admin/api/config/reload succeeds.
func (h *Handler) SetOnReload(fn func()) {
	h.onReload = fn
}

// SetInboundLimiter installs the client-facing rate limit's denial counter, so
// the metrics view can show shedding that no routed request records. It is a
// lookup, not the limiter itself: a config reload rebuilds the chain, and the
// handler must read the limiter that exists now.
func (h *Handler) SetInboundLimiter(denied func() int64) {
	h.inboundDenied = denied
}

// ServeHTTP routes admin API requests.
func (h *Handler) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	path := strings.TrimPrefix(req.URL.Path, "/admin/api")

	switch {
	case path == "/servers" && req.Method == http.MethodGet:
		h.listServers(w, req)
	case path == "/servers" && req.Method == http.MethodPost:
		h.addServer(w, req)
	case strings.HasPrefix(path, "/servers/") && req.Method == http.MethodPut:
		h.updateServer(w, req, strings.TrimPrefix(path, "/servers/"))
	case strings.HasPrefix(path, "/servers/") && req.Method == http.MethodDelete:
		h.deleteServer(w, req, strings.TrimPrefix(path, "/servers/"))
	case strings.HasPrefix(path, "/servers/") && strings.HasSuffix(path, "/models") && req.Method == http.MethodGet:
		h.getServerModels(w, req, strings.TrimSuffix(strings.TrimPrefix(path, "/servers/"), "/models"))
	case path == "/servers/test" && req.Method == http.MethodPost:
		h.testServer(w, req)
	case path == "/rules" && req.Method == http.MethodGet:
		h.listRules(w, req)
	case path == "/rules" && req.Method == http.MethodPost:
		h.addRule(w, req)
	case strings.HasPrefix(path, "/rules/") && req.Method == http.MethodPut:
		h.updateRule(w, req, strings.TrimPrefix(path, "/rules/"))
	case strings.HasPrefix(path, "/rules/") && req.Method == http.MethodDelete:
		h.deleteRule(w, req, strings.TrimPrefix(path, "/rules/"))
	case path == "/profiles" && req.Method == http.MethodGet:
		h.listProfiles(w, req)
	case path == "/profiles" && req.Method == http.MethodPost:
		h.addProfile(w, req)
	case strings.HasPrefix(path, "/profiles/") && strings.HasSuffix(path, "/activate") && req.Method == http.MethodPost:
		h.activateProfile(w, req, strings.TrimSuffix(strings.TrimPrefix(path, "/profiles/"), "/activate"))
	case strings.HasPrefix(path, "/profiles/") && req.Method == http.MethodPut:
		h.renameProfile(w, req, strings.TrimPrefix(path, "/profiles/"))
	case strings.HasPrefix(path, "/profiles/") && req.Method == http.MethodDelete:
		h.deleteProfile(w, req, strings.TrimPrefix(path, "/profiles/"))
	case path == "/config" && req.Method == http.MethodGet:
		h.getConfig(w, req)
	case path == "/config/reload" && req.Method == http.MethodPost:
		h.reloadConfig(w, req)
	case path == "/metrics" && req.Method == http.MethodGet:
		h.getMetrics(w, req)
	case path == "/metrics/recent" && req.Method == http.MethodGet:
		h.getRecentRequests(w, req)
	case path == "/metrics/reset" && req.Method == http.MethodPost:
		h.resetMetrics(w, req)
	case path == "/trace" && req.Method == http.MethodGet:
		h.getTrace(w, req)
	case path == "/trace/reset" && req.Method == http.MethodPost:
		h.resetTrace(w, req)
	case path == "/trace" && req.Method == http.MethodPost:
		h.setTrace(w, req)
	case path == "/convert/preview" && req.Method == http.MethodPost:
		h.convertPreview(w, req)
	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Errorf("failed to encode JSON response: %v", err)
	}
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

// maxAdminBodyBytes bounds an admin JSON body: a server, rule or profile is a
// few KB of config, so 1MB is generous headroom and an unbounded read is not
// needed. decodeAdminJSON answers 400 and reports false on any decode error,
// including one raised by the cap.
const maxAdminBodyBytes = 1 << 20

// maxBackendModelsBytes bounds a backend's /v1/models listing fetched by the
// admin console. Listings can carry architecture/spec metadata, so the admin
// body cap is too tight for them; the cap stays finite and bounded.
const maxBackendModelsBytes = 8 << 20

func decodeAdminJSON(w http.ResponseWriter, req *http.Request, dst any) bool {
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, maxAdminBodyBytes)).Decode(dst); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return false
	}
	return true
}

// --- Servers ---

func (h *Handler) listServers(w http.ResponseWriter, req *http.Request) {
	cfg := h.store.GetConfig()
	var status map[string]bool
	if h.health != nil {
		status = h.health.GetStatus()
	}
	servers := make([]serverResponse, 0, len(cfg.Servers))
	for _, srv := range cfg.Servers {
		resp := serverResponse{Server: *srv, Healthy: status[srv.ID]}
		// A cooling-down server is skipped by the router while the probe calls it
		// healthy, so report both the fact and the reason — "healthy" alone is a
		// server that answers nothing, with no clue why.
		if expiry, reason, ok := h.rateLimit.Cooldown(srv.ID); ok {
			resp.CooldownSeconds = int(time.Until(expiry).Round(time.Second).Seconds())
			resp.CooldownReason = reason
		}
		servers = append(servers, resp)
	}
	writeJSON(w, http.StatusOK, servers)
}

// serverResponse wraps a Server with its health status.
type serverResponse struct {
	domain.Server
	Healthy         bool   `json:"healthy"`
	CooldownSeconds int    `json:"cooldown_seconds,omitempty"`
	CooldownReason  string `json:"cooldown_reason,omitempty"`
}

func (h *Handler) addServer(w http.ResponseWriter, req *http.Request) {
	var srv domain.Server
	if !decodeAdminJSON(w, req, &srv) {
		return
	}
	if srv.ID == "" {
		writeError(w, http.StatusBadRequest, "id is required")
		return
	}
	if err := h.store.AddServer(&srv); err != nil {
		writeError(w, http.StatusConflict, err.Error())
		return
	}
	if h.health != nil {
		h.health.MarkHealthy(srv.ID)
	}
	h.audit(req, "add server %s", srv.ID)
	writeJSON(w, http.StatusCreated, srv)
}

func (h *Handler) updateServer(w http.ResponseWriter, req *http.Request, id string) {
	var srv domain.Server
	if !decodeAdminJSON(w, req, &srv) {
		return
	}
	if err := h.store.UpdateServer(id, &srv); err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	srv.ID = id
	h.audit(req, "update server %s", id)
	writeJSON(w, http.StatusOK, srv)
}

func (h *Handler) deleteServer(w http.ResponseWriter, req *http.Request, id string) {
	if err := h.store.DeleteServer(id); err != nil {
		// A referenced server is not "not found" — it is a delete that would
		// strand rules, which is the operator's problem to resolve first.
		if errors.Is(err, config.ErrServerReferenced) {
			writeError(w, http.StatusConflict, err.Error())
			return
		}
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	h.audit(req, "delete server %s", id)
	writeJSON(w, http.StatusOK, map[string]string{"status": "deleted"})
}

func (h *Handler) getServerModels(w http.ResponseWriter, req *http.Request, id string) {
	srv, ok := h.store.GetServer(id)
	if !ok {
		writeError(w, http.StatusNotFound, "server not found")
		return
	}

	proxyReq, err := http.NewRequestWithContext(req.Context(), http.MethodGet, config.ModelsURL(srv), nil)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid server URL: "+proxy.SanitizeError(err).Error())
		return
	}

	if srv.APIKey != "" {
		proxyReq.Header.Set("Authorization", "Bearer "+srv.APIKey)
		proxyReq.Header.Set("x-api-key", srv.APIKey)
	}

	client, err := probeClient(srv)
	if err != nil {
		writeError(w, http.StatusBadRequest, proxy.SanitizeError(err).Error())
		return
	}
	resp, err := client.Do(proxyReq)
	if err != nil {
		writeError(w, http.StatusBadGateway, "failed to reach server: "+proxy.SanitizeError(err).Error())
		return
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			log.Errorf("getServerModels: failed to close response body: %v", proxy.SanitizeError(err))
		}
	}()

	if resp.StatusCode != http.StatusOK {
		writeError(w, resp.StatusCode, fmt.Sprintf("server returned %d", resp.StatusCode))
		return
	}

	var result struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Value string `json:"value"`
			} `json:"status"`
		} `json:"data"`
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBackendModelsBytes+1))
	if err != nil {
		writeError(w, http.StatusBadGateway, "failed to read server response: "+proxy.SanitizeError(err).Error())
		return
	}
	if len(body) > maxBackendModelsBytes {
		writeError(w, http.StatusBadGateway, "server returned too large a models response")
		return
	}
	if err := json.Unmarshal(body, &result); err != nil {
		writeError(w, http.StatusInternalServerError, "failed to parse response: "+err.Error())
		return
	}

	models := make([]modelInfo, 0, len(result.Data))
	for _, m := range result.Data {
		// Use backend's status field if available (llama-server returns "loaded"/"unloaded")
		loaded := m.Status.Value == "loaded"
		models = append(models, modelInfo{ID: m.ID, Loaded: loaded})
	}

	writeJSON(w, http.StatusOK, models)
}

// modelInfo describes a model available on a backend server.
type modelInfo struct {
	ID     string `json:"id"`
	Loaded bool   `json:"loaded"`
}

func (h *Handler) testServer(w http.ResponseWriter, req *http.Request) {
	var srv domain.Server
	if !decodeAdminJSON(w, req, &srv) {
		return
	}

	testReq, err := http.NewRequestWithContext(req.Context(), http.MethodGet, config.ModelsURL(&srv), nil)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "failed to create request: "+proxy.SanitizeError(err).Error())
		return
	}

	if srv.APIKey != "" {
		testReq.Header.Set("Authorization", "Bearer "+srv.APIKey)
		testReq.Header.Set("x-api-key", srv.APIKey)
	}

	client, err := probeClient(&srv)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":      false,
			"message": proxy.SanitizeError(err).Error(),
		})
		return
	}
	start := time.Now()
	resp, err := client.Do(testReq)
	elapsed := time.Since(start)

	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":      false,
			"message": "connection failed: " + proxy.SanitizeError(err).Error(),
		})
		return
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			log.Errorf("testServer: failed to close response body: %v", proxy.SanitizeError(err))
		}
	}()

	var bodySnippet string
	if resp.Body != nil {
		buf := make([]byte, 200)
		n, err := resp.Body.Read(buf)
		if err != nil && err != io.EOF {
			log.Errorf("testServer: failed to read response body: %v", proxy.SanitizeError(err))
		}
		bodySnippet = string(buf[:n])
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":               resp.StatusCode == http.StatusOK,
		"status_code":      resp.StatusCode,
		"elapsed_ms":       elapsed.Milliseconds(),
		"response_snippet": bodySnippet,
	})
}

// --- Rules ---

// rulesProfileID extracts the optional ?profile_id= query parameter. Empty
// means the active profile.
func rulesProfileID(req *http.Request) string {
	return req.URL.Query().Get("profile_id")
}

func (h *Handler) listRules(w http.ResponseWriter, req *http.Request) {
	rules, err := h.store.GetRules(rulesProfileID(req))
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rules)
}

func (h *Handler) addRule(w http.ResponseWriter, req *http.Request) {
	var rule domain.RoutingRule
	if !decodeAdminJSON(w, req, &rule) {
		return
	}
	pid := rulesProfileID(req)
	if !h.store.ProfileExists(pid) {
		writeError(w, http.StatusNotFound, "profile not found")
		return
	}
	if err := h.validateRule(&rule); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := h.store.AddRuleToProfile(pid, &rule); err != nil {
		status := http.StatusBadRequest
		if strings.Contains(err.Error(), "not found") {
			status = http.StatusNotFound
		}
		writeError(w, status, err.Error())
		return
	}
	h.audit(req, "add rule %s -> %s in profile %s", strings.Join(rule.IncomingModels, ","), rule.ServerID, pid)
	writeJSON(w, http.StatusCreated, rule)
}

func (h *Handler) updateRule(w http.ResponseWriter, req *http.Request, idxStr string) {
	idx, err := strconv.Atoi(idxStr)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid index")
		return
	}

	if idx < 0 || idx >= h.store.RuleCount(rulesProfileID(req)) {
		writeError(w, http.StatusNotFound, "rule index out of range")
		return
	}

	var rule domain.RoutingRule
	if !decodeAdminJSON(w, req, &rule) {
		return
	}
	if err := h.validateRule(&rule); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := h.store.UpdateRuleInProfile(rulesProfileID(req), idx, &rule); err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	h.audit(req, "update rule #%d (%s) in profile %s", idx, strings.Join(rule.IncomingModels, ","), rulesProfileID(req))
	writeJSON(w, http.StatusOK, rule)
}

// validateRuleRefs refuses a rule that names a server the config does not
// define: every request on its models would answer 500 "server not found", far
// from the click that created it.
func (h *Handler) validateRule(rule *domain.RoutingRule) error {
	if err := rule.Validate(); err != nil {
		return err
	}
	if missing := h.store.MissingServers(rule); len(missing) > 0 {
		return fmt.Errorf("rule names undefined servers: %s", strings.Join(missing, ", "))
	}
	return nil
}

func (h *Handler) deleteRule(w http.ResponseWriter, req *http.Request, idxStr string) {
	idx, err := strconv.Atoi(idxStr)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid index")
		return
	}
	if err := h.store.DeleteRuleFromProfile(rulesProfileID(req), idx); err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	h.audit(req, "delete rule #%d in profile %s", idx, rulesProfileID(req))
	writeJSON(w, http.StatusOK, map[string]string{"status": "deleted"})
}

// --- Profiles ---

func (h *Handler) listProfiles(w http.ResponseWriter, req *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"profiles":          h.store.GetProfiles(),
		"active_profile_id": h.store.GetActiveProfileID(),
	})
}

func (h *Handler) addProfile(w http.ResponseWriter, req *http.Request) {
	var body struct {
		Name           string `json:"name"`
		CopyFromActive bool   `json:"copy_from_active"`
	}
	if !decodeAdminJSON(w, req, &body) {
		return
	}
	id, err := h.store.AddProfile(body.Name, body.CopyFromActive)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	h.audit(req, "add profile %q (id %s, copy_from_active=%t)", body.Name, id, body.CopyFromActive)
	writeJSON(w, http.StatusCreated, map[string]string{"id": id, "name": body.Name})
}

func (h *Handler) renameProfile(w http.ResponseWriter, req *http.Request, id string) {
	var body struct {
		Name string `json:"name"`
	}
	if !decodeAdminJSON(w, req, &body) {
		return
	}
	if err := h.store.RenameProfile(id, body.Name); err != nil {
		status := http.StatusBadRequest
		if strings.Contains(err.Error(), "not found") {
			status = http.StatusNotFound
		}
		writeError(w, status, err.Error())
		return
	}
	h.audit(req, "rename profile %s -> %q", id, body.Name)
	writeJSON(w, http.StatusOK, map[string]string{"status": "renamed"})
}

func (h *Handler) deleteProfile(w http.ResponseWriter, req *http.Request, id string) {
	if err := h.store.DeleteProfile(id); err != nil {
		status := http.StatusBadRequest
		if strings.Contains(err.Error(), "not found") {
			status = http.StatusNotFound
		}
		writeError(w, status, err.Error())
		return
	}
	h.audit(req, "delete profile %s", id)
	writeJSON(w, http.StatusOK, map[string]string{"status": "deleted"})
}

func (h *Handler) activateProfile(w http.ResponseWriter, req *http.Request, id string) {
	if err := h.store.SetActiveProfile(id); err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	h.audit(req, "activate profile %s", id)
	writeJSON(w, http.StatusOK, map[string]string{"status": "activated", "active_profile_id": id})
}

// --- Config ---

func (h *Handler) getConfig(w http.ResponseWriter, req *http.Request) {
	cfg := h.store.GetConfig()
	writeJSON(w, http.StatusOK, cfg)
}

func (h *Handler) reloadConfig(w http.ResponseWriter, req *http.Request) {
	if err := h.store.Load(); err != nil {
		writeError(w, http.StatusInternalServerError, "failed to reload config: "+err.Error())
		return
	}
	if h.onReload != nil {
		h.onReload()
	}
	h.audit(req, "reload config from file")
	writeJSON(w, http.StatusOK, map[string]string{"status": "reloaded"})
}

// --- Metrics ---

func (h *Handler) getMetrics(w http.ResponseWriter, req *http.Request) {
	summaries := h.metrics.Summaries()
	active := h.metrics.ActiveRequests()
	payload := map[string]any{
		"summaries":       summaries,
		"active_requests": active,
	}
	// The inbound limit lives outside this handler (it is a client middleware, not
	// a routed one), so its counter arrives as a lookup. An operator watching the
	// GUI has to see shedding here: "the router is idle and my requests vanish" is
	// otherwise indistinguishable from a sick backend.
	if h.inboundDenied != nil {
		payload["inbound_denied"] = h.inboundDenied()
	}
	writeJSON(w, http.StatusOK, payload)
}

func (h *Handler) getRecentRequests(w http.ResponseWriter, req *http.Request) {
	recent := h.metrics.Recent()
	writeJSON(w, http.StatusOK, recent)
}

func (h *Handler) resetMetrics(w http.ResponseWriter, req *http.Request) {
	h.metrics.Reset()
	h.audit(req, "reset metrics")
	writeJSON(w, http.StatusOK, map[string]string{"status": "reset"})
}

// --- Trace ---

// getTrace returns the live window plus the ring. The list is compact: bodies
// and the reassembled response text are the expensive fields, so a polling
// client pays for them per entry (?id=), not per poll.
func (h *Handler) getTrace(w http.ResponseWriter, req *http.Request) {
	if id := req.URL.Query().Get("id"); id != "" {
		entry, ok := h.trace.Get(id)
		if !ok {
			writeError(w, http.StatusNotFound, "trace entry not found")
			return
		}
		writeJSON(w, http.StatusOK, entry)
		return
	}

	entries := h.trace.List()
	for i := range entries {
		entries[i].Request = ""
		entries[i].Response = ""
		entries[i].Digest.Text = ""
	}
	win := h.trace.Window()
	writeJSON(w, http.StatusOK, map[string]any{
		"enabled":    win.Enabled,
		"expires_at": win.ExpiresAt,
		"models":     win.Models,
		"servers":    win.Servers,
		"entries":    entries,
	})
}

// setTrace arms or disarms the capture window. The state lives in the trace
// store only — a live toggle is an action, not a setting — so it is never
// written to config.json and a restart never restores it.
func (h *Handler) setTrace(w http.ResponseWriter, req *http.Request) {
	var body struct {
		Enabled bool     `json:"enabled"`
		Seconds int      `json:"seconds"`
		Models  []string `json:"models"`
		Servers []string `json:"servers"`
	}
	if !decodeAdminJSON(w, req, &body) {
		return
	}
	if body.Enabled {
		h.trace.Start(body.Seconds, body.Models, body.Servers)
	} else {
		h.trace.Stop()
	}
	// Prompt capture is the one admin toggle that turns a privacy trade-off on,
	// so the switch itself belongs in the log.
	h.audit(req, "trace capture %s (seconds=%d models=%v servers=%v)",
		map[bool]string{true: "armed", false: "disarmed"}[body.Enabled], body.Seconds, body.Models, body.Servers)
	writeJSON(w, http.StatusOK, h.trace.Window())
}

// resetTrace clears the ring; the live window keeps running (clearing the ring
// is not switching collection off).
func (h *Handler) resetTrace(w http.ResponseWriter, req *http.Request) {
	h.trace.Reset()
	h.audit(req, "clear trace ring")
	writeJSON(w, http.StatusOK, map[string]string{"status": "reset"})
}
