package config

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"

	"llm-api-router/domain"
	"llm-api-router/pkg/log"
	"llm-api-router/proxy"
)

// capabilitiesTTL bounds how long a server's model-capability probe is reused.
// The probe is lazy (first image request that needs it) and negative results
// are cached too, so an unavailable or capability-silent backend is not
// re-probed on every request.
const capabilitiesTTL = 10 * time.Minute

// capabilitiesProbeTimeout bounds a single /v1/models capability probe.
const capabilitiesProbeTimeout = 2 * time.Second

// CapabilitiesCache answers "does this server's model accept image input?" and
// "is it an audio model?" from the backend's own /v1/models listing. It is
// intentionally lazy and fail-open: an unknown answer (no listing, no modality
// fields, probe failure) is reported as known=false, and the caller keeps the
// candidate in the pool.
type CapabilitiesCache struct {
	mu      sync.Mutex
	ttl     time.Duration
	entries map[string]serverCapabilities
}

type serverCapabilities struct {
	fetched time.Time
	vision  map[string]*bool // model id -> nil when the backend reports no modalities
	audio   map[string]bool  // model id -> present when the model declares an audio `task`
	context map[string]int   // model id -> the context window the backend declares (0 = silent)
}

// NewCapabilitiesCache creates an empty cache.
func NewCapabilitiesCache() *CapabilitiesCache {
	return &CapabilitiesCache{
		ttl:     capabilitiesTTL,
		entries: make(map[string]serverCapabilities),
	}
}

// capabilityKey identifies the backend a cached listing came from: the server
// ID alone lets a repointed server keep answering from its old backend's listing
// for the rest of the cache TTL. Every input to the /v1/models probe is part of
// the key, so an admin edit changes the key and the next read probes afresh.
func capabilityKey(srv *domain.Server) string {
	insecure := "0"
	if srv.InsecureTLS {
		insecure = "1"
	}
	return srv.ID + "\x00" + ModelsURL(srv) + "\x00" + srv.APIKey + "\x00" +
		srv.ProxyURL() + "\x00" + insecure + "\x00" + srv.TLSCACert
}

// Vision reports whether srv's model accepts image input. known=false means the
// backend did not say (absent modality fields, unknown model, probe failure),
// in which case the caller must treat the candidate as vision-unknown.
func (c *CapabilitiesCache) Vision(ctx context.Context, srv *domain.Server, model string) (vision bool, known bool) {
	if c == nil || srv == nil || model == "" {
		return false, false
	}

	key := capabilityKey(srv)
	c.mu.Lock()
	entry, ok := c.entries[key]
	fresh := ok && time.Since(entry.fetched) < c.ttl
	if !fresh {
		c.mu.Unlock()
		entry = probeServerCapabilities(ctx, srv)
		c.mu.Lock()
		entry.fetched = time.Now()
		c.entries[key] = entry
	}
	defer c.mu.Unlock()

	v, ok := entry.vision[model]
	if !ok || v == nil {
		return false, false
	}
	return *v, true
}

// Audio reports whether srv's model is an audio-domain model, as declared by the
// `task` field of its /v1/models entry (audio.cpp: tts/asr/s2s/diar/...) or by an
// `architecture.output_modalities` list with no `text` in it (llama.cpp: `["audio"]`
// for a TTS-only checkpoint, and `["decisions"]` for a decision model — neither can
// serve a chat completion). Text engines report neither, so known=false is the
// normal answer for a chat backend and the caller must treat the model as a text
// candidate.
func (c *CapabilitiesCache) Audio(ctx context.Context, srv *domain.Server, model string) (audio bool, known bool) {
	if c == nil || srv == nil || model == "" {
		return false, false
	}

	key := capabilityKey(srv)
	c.mu.Lock()
	entry, ok := c.entries[key]
	if !ok || time.Since(entry.fetched) >= c.ttl {
		c.mu.Unlock()
		entry = probeServerCapabilities(ctx, srv)
		c.mu.Lock()
		entry.fetched = time.Now()
		c.entries[key] = entry
	}
	defer c.mu.Unlock()
	return entry.audio[model], entry.audio[model]
}

// Context returns the context window srv declares for model, from its own
// /v1/models entry (llama.cpp's `context_length`). 0 means the backend said
// nothing, which is not a declaration of zero: the caller gates nothing.
func (c *CapabilitiesCache) Context(ctx context.Context, srv *domain.Server, model string) int {
	if c == nil || srv == nil || model == "" {
		return 0
	}

	key := capabilityKey(srv)
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.entries[key]
	if !ok || time.Since(entry.fetched) >= c.ttl {
		c.mu.Unlock()
		entry = probeServerCapabilities(ctx, srv)
		c.mu.Lock()
		entry.fetched = time.Now()
		c.entries[key] = entry
	}
	return entry.context[model]
}

// Observe records a /v1/models listing the caller already fetched (the health
// probe fetches one every interval) as the server's capabilities.
func (c *CapabilitiesCache) Observe(srv *domain.Server, body []byte) {
	if c == nil || srv == nil || srv.ID == "" {
		return
	}
	caps, ok := parseCapabilities(body)
	if !ok {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	caps.fetched = time.Now()
	c.entries[capabilityKey(srv)] = caps
}

func probeServerCapabilities(ctx context.Context, srv *domain.Server) serverCapabilities {
	out := serverCapabilities{vision: make(map[string]*bool), audio: make(map[string]bool), context: make(map[string]int)}

	// Detach from the request context: a client disconnect must not poison the
	// capability cache with a negative entry for the next ten minutes.
	probeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), capabilitiesProbeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, ModelsURL(srv), nil)
	if err != nil {
		log.Debugf("[capabilities] %s: build probe request: %v", srv.Name, proxy.SanitizeError(err))
		return out
	}
	if srv.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+srv.APIKey)
		req.Header.Set("x-api-key", srv.APIKey)
	}

	transport, err := proxy.TransportFor(srv.ProxyURL(), srv.InsecureTLS, srv.TLSCACert)
	if err != nil {
		log.Debugf("[capabilities] %s: probe transport: %v", srv.Name, proxy.SanitizeError(err))
		return out
	}

	resp, err := (&http.Client{Transport: transport, CheckRedirect: proxy.NoRedirect}).Do(req)
	if err != nil {
		log.Debugf("[capabilities] %s: probe failed: %v", srv.Name, proxy.SanitizeError(err))
		return out
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			log.Debugf("[capabilities] %s: close probe response: %v", srv.Name, proxy.SanitizeError(err))
		}
	}()
	if resp.StatusCode != http.StatusOK {
		log.Debugf("[capabilities] %s: probe returned %d", srv.Name, resp.StatusCode)
		return out
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		log.Debugf("[capabilities] %s: read probe response: %v", srv.Name, proxy.SanitizeError(err))
		return out
	}
	caps, ok := parseCapabilities(body)
	if !ok {
		return out
	}
	return caps
}

// parseCapabilities reads a /v1/models listing into per-model capability facts.
// The boolean is false when the body is not a model listing; callers must keep
// their previous capabilities in that case.
func parseCapabilities(body []byte) (serverCapabilities, bool) {
	out := serverCapabilities{vision: make(map[string]*bool), audio: make(map[string]bool), context: make(map[string]int)}

	var payload struct {
		Data []struct {
			ID            string `json:"id"`
			Task          string `json:"task"`
			ContextLength int    `json:"context_length"`
			Architecture  struct {
				InputModalities  *[]string `json:"input_modalities"`
				OutputModalities *[]string `json:"output_modalities"`
			} `json:"architecture"`
			SupportedModalities *[]string `json:"supported_modalities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		log.Debugf("[capabilities] probe response is not a model listing: %v", err)
		return out, false
	}

	if payload.Data == nil {
		log.Debugf("[capabilities] probe response is not a model listing: missing data")
		return out, false
	}

	for _, m := range payload.Data {
		if m.ID == "" {
			continue
		}
		// The declared window is read for every entry, modality fields or not:
		// an engine that says nothing about modalities can still say how much
		// context its checkpoint was built with.
		if m.ContextLength > 0 {
			out.context[m.ID] = m.ContextLength
		}
		// A declared task is audio.cpp's vocabulary (tts/asr/s2s/diar/clon/...):
		// such a model has no chat completion to serve. Text engines never send
		// the field, so they stay absent (= unknown).
		if m.Task != "" {
			out.audio[m.ID] = true
		}
		// No modality fields at all: the backend does not report capabilities
		// (old vLLM, Anthropic) — leave the model unknown, not blindly false.
		if m.Architecture.InputModalities == nil && m.SupportedModalities == nil {
			continue
		}
		// llama.cpp's listing: a model that can only emit audio (a TTS-only
		// checkpoint) or only decisions (a decision model) has no chat
		// completion to serve either. A chat model that can also speak keeps
		// "text" in the list and stays a candidate.
		if emits := m.Architecture.OutputModalities; emits != nil && !slices.Contains(*emits, "text") {
			out.audio[m.ID] = true
		}
		seen := containsImageModality(m.Architecture.InputModalities) ||
			containsImageModality(m.SupportedModalities)
		v := seen
		out.vision[m.ID] = &v
	}
	return out, true
}

func containsImageModality(modalities *[]string) bool {
	return modalities != nil && slices.Contains(*modalities, "image")
}
