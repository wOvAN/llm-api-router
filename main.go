package main

import (
	"context"
	"crypto/subtle"
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"llm-api-router/admin"
	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
	"llm-api-router/pkg/log"
	"llm-api-router/router"
	"llm-api-router/trace"
)

//go:embed admin/static/*
var staticFS embed.FS

// readyState is the load-balancer-facing readiness flag. A replica under a load
// balancer has to leave the pool the moment it starts draining — otherwise the
// balancer keeps feeding it new generations that its 10s shutdown will cut short.
type readyState struct{ draining atomic.Bool }

func (rs *readyState) SetDraining(v bool) { rs.draining.Store(v) }

func (rs *readyState) ServeHTTP(w http.ResponseWriter, _ *http.Request) {
	if rs.draining.Load() {
		http.Error(w, "draining", http.StatusServiceUnavailable)
		return
	}
	_, _ = w.Write([]byte("ready"))
}

// serverStateMetrics renders the router's live view of its backends — health and
// rate-limit cooldown — as Prometheus gauges. The GUI shows both; a scrape has to
// see them too, or alerting is blind to the exact state that moves traffic.
func serverStateMetrics(health *config.HealthTracker, rl *config.RateLimiter,
	servers map[string]*domain.Server, inboundDenied int64) string {
	var sb strings.Builder
	sb.WriteString("# HELP llm_router_server_healthy Server marked healthy by the health tracker (1) or not (0).\n")
	sb.WriteString("# TYPE llm_router_server_healthy gauge\n")
	ids := make([]string, 0, len(servers))
	for id := range servers {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	for _, id := range ids {
		healthy := 0
		if health.IsHealthy(id) {
			healthy = 1
		}
		sb.WriteString("llm_router_server_healthy{server=\"" + metrics.EscapeLabel(id) + "\"} " + strconv.Itoa(healthy) + "\n")
	}
	sb.WriteString("# HELP llm_router_server_cooldown_seconds Remaining rate-limit cooldown per server.\n")
	sb.WriteString("# TYPE llm_router_server_cooldown_seconds gauge\n")
	for _, id := range ids {
		if d := rl.CooldownRemaining(id); d > 0 {
			sb.WriteString("llm_router_server_cooldown_seconds{server=\"" + metrics.EscapeLabel(id) + "\"} " +
				strconv.Itoa(int(d.Round(time.Second).Seconds())) + "\n")
		}
	}
	sb.WriteString("# HELP llm_router_inbound_denied_total Requests the inbound rate limit turned away.\n")
	sb.WriteString("# TYPE llm_router_inbound_denied_total counter\n")
	sb.WriteString("llm_router_inbound_denied_total " + strconv.FormatInt(inboundDenied, 10) + "\n")
	return sb.String()
}

// tokenGuard gates a handler behind a bearer token. An empty token means open,
// which is the default: an existing deployment changes nothing until ADMIN_TOKEN
// is set. The comparison is constant-time because the token is a secret.
func tokenGuard(token string, next http.Handler) http.Handler {
	if token == "" {
		return next
	}
	const prefix = "Bearer "
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		got := req.Header.Get("Authorization")
		if !strings.HasPrefix(got, prefix) ||
			subtle.ConstantTimeCompare([]byte(strings.TrimPrefix(got, prefix)), []byte(token)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="llm-api-router admin"`)
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, req)
	})
}

func main() {
	log.InitFromEnv()

	showVersion := flag.Bool("version", false, "print version and exit")
	// A deploy-time validator: the same audit the router runs on startup, with an
	// exit code. A config with a dangling server reference boots happily and
	// answers 500 "server not found" on every request that rule routes, which is
	// the worst possible moment to find out.
	checkConfig := flag.Bool("check-config", false, "audit the config file and exit (non-zero on a dangling server reference)")
	portFlag := flag.String("port", "", "listen port (beats $PORT; default 8080)")
	hostFlag := flag.String("host", "", "listen address (default 0.0.0.0, every interface)")
	certFlag := flag.String("tls-cert", "", "TLS certificate file (with -tls-key; both or neither)")
	keyFlag := flag.String("tls-key", "", "TLS private key file")
	flag.Parse()
	if *showVersion {
		fmt.Println(Version)
		return
	}

	port := listenPort(*portFlag)
	// Resolved before anything binds: a half-set pair or a path that does not
	// exist is a startup error naming the flag, not a handshake failure on the
	// first client after the port is already open.
	certPath, keyPath, err := tlsPair(*certFlag, *keyFlag)
	if err != nil {
		log.Fatalf("TLS: %v", err)
	}
	scheme := "http"
	if certPath != "" {
		scheme = "https"
	}

	configFile := os.Getenv("CONFIG_FILE")
	if configFile == "" {
		configFile = "config.json"
	}

	// Admin API and /metrics carry every backend's api_key and the routing
	// config, so they can be gated behind a bearer token. Unset = open, which is
	// the historical behavior; a Prometheus scraper sets `authorization:` in its
	// scrape config, and the GUI asks for the token on its first 401.
	adminToken := os.Getenv("ADMIN_TOKEN")

	// Readiness: the load balancer pulls the replica out of the pool the moment
	// it starts draining, so a shutdown never cuts a generation short mid-stream.
	var ready readyState

	store, err := config.NewStore(configFile)
	if err != nil {
		log.Fatalf("Failed to load config: %v", err)
	}

	if _, err := os.Stat(configFile); os.IsNotExist(err) {
		if *checkConfig {
			fmt.Fprintf(os.Stderr, "%s does not exist\n", configFile)
			os.Exit(1)
		}
		if err := store.Save(); err != nil {
			log.Fatalf("Failed to create default config: %v", err)
		}
		log.Infof("Created default config file: %s", configFile)
	}

	// Two ways a config silently stops saying what it means, both reported here
	// where the operator is still looking at the file: a key nobody reads (a
	// typo, a key from a newer router) and a rule naming a server that is not
	// defined (a rename, a delete by hand). At startup both are warnings — a
	// router configured for yesterday must still boot. Under -check-config the
	// same two lists answer in the language a pipeline reads, and only the class
	// that breaks requests is an exit code: refusing to deploy over a typo'd key
	// would train people to ignore the exit code.
	unknownKeys, danglingRefs := auditConfig(configFile, store)
	if *checkConfig {
		for _, key := range unknownKeys {
			fmt.Printf("warning: unknown key %q (nothing reads it)\n", key)
		}
		for _, ref := range danglingRefs {
			fmt.Printf("error: %s\n", ref)
		}
		fmt.Printf("%s: %d unknown key(s), %d dangling server reference(s)\n",
			configFile, len(unknownKeys), len(danglingRefs))
		if len(danglingRefs) > 0 {
			os.Exit(1)
		}
		return
	}
	for _, key := range unknownKeys {
		log.Warnf("Config: unknown key %q — nothing reads it (a typo? it is ignored)", key)
	}
	for _, ref := range danglingRefs {
		log.Warnf("Config: %s — requests on it will fail until the server exists", ref)
	}

	metricsStore := metrics.New(100)

	capsCache := config.NewCapabilitiesCache()
	healthTracker := config.NewHealthTracker(store, 30*time.Second, capsCache)

	// Rate limiter: skip server after 5 failures within 60s, cooldown for 5min.
	// 429/401/403 cooldown immediately; per-server cooldown_time (seconds)
	// overrides the global duration.
	rateLimiter := config.NewRateLimiter(5, 60*time.Second, 5*time.Minute)
	rateLimiter.SetCooldownOverride(func(id string) time.Duration {
		if srv, ok := store.GetServer(id); ok && srv.CooldownTime > 0 {
			return time.Duration(srv.CooldownTime) * time.Second
		}
		return 0
	})

	// Quota tracker: per-server TPM/RPM limits from config (lazy lookup).
	quotaTracker := config.NewQuotaTracker()
	quotaTracker.SetLimitOverride(func(id string) (tpm, rpm int64) {
		if srv, ok := store.GetServer(id); ok {
			return srv.TPMLimit, srv.RPMLimit
		}
		return 0, 0
	})

	// On-demand request trace: a memory-only ring plus the live capture window,
	// armed from the config defaults at startup (the admin toggle is never
	// persisted, so a restart can not leave prompt capture switched on).
	traceStore := trace.New(100, store.GetSettings().Trace)

	apiRouter := router.New(store, metricsStore, healthTracker, rateLimiter, quotaTracker, traceStore, capsCache)
	// The client-facing edge, wrapped outside-in: CORS (a browser client reads the
	// answer, then needs permission to read the routing headers) and the inbound
	// rate limit (one runaway agent loop otherwise occupies the whole box).
	// Mounted on the routed endpoints only: the admin GUI and /metrics keep their
	// own story, and a limiter there is how an operator locks themselves out of
	// the console during an incident. Both are nil (pass-through) by default.
	settings := store.GetSettings()
	apiHandler := newClientEdge(store, http.HandlerFunc(apiRouter.Handle))

	adminHandler := admin.NewHandler(store, metricsStore, healthTracker, traceStore)
	// The GUI reports which servers are in their rate-limit cooldown, and why.
	adminHandler.SetRateLimiter(rateLimiter)
	// The metrics view reports what the client-facing limit shed. Read through the
	// edge, not the limiter it built at startup: a reload rebuilds the chain, and a
	// captured limiter would freeze the counter at the object it replaced.
	adminHandler.SetInboundLimiter(apiHandler.Denied)
	// A reload changes the settings the client edge is built from and the ones the
	// probe and the failure tracker read, so all of them move together.
	adminHandler.SetOnReload(func() {
		apiHandler.Rebuild()
		applyRuntimeSettings(store, healthTracker, rateLimiter)
	})
	applyRuntimeSettings(store, healthTracker, rateLimiter)
	healthTracker.Start()

	adminStatic, err := fs.Sub(staticFS, "admin/static")
	if err != nil {
		log.Fatalf("Failed to load admin static files: %v", err)
	}

	if settings.Inbound.RPS > 0 {
		scope := "shared"
		if settings.Inbound.PerIP {
			scope = "per client address"
		}
		log.Infof("Inbound rate limit: %.4g rps (burst %d, %s)", settings.Inbound.RPS,
			max(settings.Inbound.Burst, 1), scope)
	}
	if len(settings.CORS.Origins) == 0 && settings.CORS.Enabled {
		log.Warnf("CORS is enabled for ANY origin — set settings.cors.origins to name the ones you mean")
	}
	// The URL itself stays out of the log: a Slack/Discord webhook is a secret
	// anyone who can read the container logs would have.
	if settings.Alerts.Webhook != "" {
		log.Infof("Alerting webhook armed (settings.alerts.webhook): backend down/back and cooldown events are posted there")
	}

	mux := http.NewServeMux()

	mux.Handle("/readyz", &ready)
	// `/health` is the name the rest of this ecosystem uses for the same question
	// (llama.cpp, vLLM, SGLang, audio.cpp, llama-swap all answer it, LiteLLM names
	// it its health path, opencode asks it before reading /v1/models), so a probe
	// pointed at the conventional path gets the honest answer, not a 404.
	mux.Handle("/health", &ready)
	mux.Handle("/v1/", apiHandler)
	// Cohere answers rerank at `/v2/rerank`, and a reranker behind this router is
	// configured like any other server, so the family has to reach the router too.
	// The join already handles it: a server URL ending with `/v1` loses that suffix
	// for a path that does not start with `/v1` (the rule llama.cpp's `/tts` needs),
	// so `api.cohere.com/v1` + `/v2/rerank` lands on `api.cohere.com/v2/rerank`.
	mux.Handle("/v2/", apiHandler)
	// llama.cpp keeps its TTS route (and the STT alias) outside /v1 — route them
	// like any other endpoint so audio traffic isn't 404'd at the mux.
	mux.Handle("/tts", apiHandler)
	mux.Handle("/audio/", apiHandler)
	mux.Handle("/admin/api/", tokenGuard(adminToken, adminHandler))

	// Build version (exact pattern beats the /admin/api/ catch-all above).
	mux.Handle("/admin/api/version", tokenGuard(adminToken, http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(map[string]string{"version": Version}); err != nil {
			log.Errorf("failed to encode version response: %v", err)
		}
	})))

	// Prometheus text-format metrics endpoint (zero deps).
	mux.Handle("/metrics", tokenGuard(adminToken, http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		out := metricsStore.PrometheusMetrics() +
			serverStateMetrics(healthTracker, rateLimiter, store.GetConfig().Servers, apiHandler.Denied())
		if _, err := w.Write([]byte(out)); err != nil {
			log.Errorf("[%s] failed to write metrics response: %v", req.URL.Path, err)
		}
	})))

	mux.HandleFunc("/admin/", func(w http.ResponseWriter, req *http.Request) {
		path := strings.TrimPrefix(req.URL.Path, "/admin/")

		if path == "" {
			http.ServeFileFS(w, req, adminStatic, "index.html")
			return
		}

		f, err := adminStatic.Open(path)
		if err != nil {
			http.ServeFileFS(w, req, adminStatic, "index.html")
			return
		}
		if err := f.Close(); err != nil {
			log.Errorf("[%s] failed to close admin static file: %v", req.URL.Path, err)
		}

		http.ServeFileFS(w, req, adminStatic, path)
	})

	// JoinHostPort, not ":"+port: it brackets an IPv6 host, so `-host ::` is a
	// valid address instead of `:::8080`.
	addr := net.JoinHostPort(listenHost(*hostFlag), port)

	srv := &http.Server{
		Addr: addr,
		// Bound the header read: without it a client that opens a connection and
		// dribbles bytes (Slowloris) holds a connection slot forever. The body and
		// the response stay unbounded on purpose — a long generation is normal
		// here, and the upstream side has its own bounds
		// (proxy.ResponseHeaderTimeout, the drain cap).
		ReadHeaderTimeout: 10 * time.Second,
		Handler:           mux,
	}

	// Graceful shutdown on SIGINT/SIGTERM
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-stop
		log.Infof("Shutting down...")
		ready.SetDraining(true)
		healthTracker.Stop()
		ctx, cancel := context.WithTimeout(context.Background(), drainTimeout())
		defer cancel()
		if err := srv.Shutdown(ctx); err != nil {
			log.Errorf("Server shutdown error: %v", err)
		}
	}()

	log.Infof("LLM API Router %s starting on %s", Version, addr)
	log.Infof("Admin GUI: %s://localhost:%s/admin", scheme, port)
	log.Infof("API routes: %s://localhost:%s/v1/*", scheme, port)
	log.Infof("Shutdown drain: %s (DRAIN_TIMEOUT)", drainTimeout())
	if adminToken == "" {
		log.Warnf("ADMIN_TOKEN is unset — the admin API (backend keys, routing config) and /metrics are unauthenticated")
	}

	if certPath == "" {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("Server failed: %v", err)
		}
		return
	}
	// ServeTLS takes a listener, so the bind is ours: the same address the plain
	// path uses, and the drain above shuts this server down the same way.
	l, err := net.Listen("tcp", addr)
	if err != nil {
		log.Fatalf("Server failed: %v", err)
	}
	if err := srv.ServeTLS(l, certPath, keyPath); err != nil && err != http.ErrServerClosed {
		log.Fatalf("Server failed: %v", err)
	}
}

// auditConfig reports the two ways a config silently stops saying what it
// means: a key nobody reads (a typo, a key written for a newer router), and a
// rule naming a server the config does not define (a rename, a delete by hand).
// The severities differ, so the two lists are returned apart: the first is a
// warning the router boots past, the second fails every request the rule routes.
func auditConfig(configFile string, store *config.Store) (unknownKeys, danglingRefs []string) {
	if data, err := os.ReadFile(configFile); err == nil {
		unknownKeys = config.UnknownFields(data)
	}
	danglingRefs = store.AuditServerRefs()
	return unknownKeys, danglingRefs
}

// drainTimeout bounds the graceful-shutdown drain. 10s is the right answer for
// an API that answers in milliseconds and a footgun for one that generates for
// five minutes: /readyz pulls the replica out of the pool the moment the signal
// lands, so nothing new arrives during the drain and the only thing the bound
// protects is a wedged connection. A deployment that streams long generations
// wants minutes, not seconds.
// applyRuntimeSettings moves the health probe and the failure tracker to the
// settings the config holds now: a probe interval, a probe path, a failure
// threshold and a cooldown are all things an operator tunes while the box is
// running (a backend that does not serve /v1/models reads as an outage until the
// path is fixed; a flaky-but-recovering GPU is why the threshold exists).
func applyRuntimeSettings(store *config.Store, health *config.HealthTracker, limiter *config.RateLimiter) {
	s := store.GetSettings()
	interval := time.Duration(s.Health.IntervalSeconds) * time.Second
	if interval <= 0 {
		interval = 30 * time.Second
	}
	health.SetInterval(interval)

	probePath := s.Health.Path
	if probePath == "" {
		probePath = "/v1/models"
	}
	timeout := time.Duration(s.Health.TimeoutSeconds) * time.Second
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	health.SetProbe(probePath, timeout)

	maxFails := s.Limiter.AllowedFails
	if maxFails <= 0 {
		maxFails = 5
	}
	cooldown := time.Duration(s.Limiter.CooldownSeconds) * time.Second
	if cooldown <= 0 {
		cooldown = 5 * time.Minute
	}
	limiter.SetThresholds(maxFails, cooldown)
	// A nil alerter (no webhook configured) is the silent case, so the install is
	// unconditional: a reload that clears the webhook has to clear the hook too.
	alerter := config.NewWebhookAlerter(s.Alerts)
	health.SetAlerter(alerter)
	limiter.SetAlerter(alerter)
}

// clientEdge is the client-facing middleware chain, rebuilt on a config reload.
// A middleware is built once from its settings, so mounting the built chain
// freezes settings.inbound and settings.cors at their startup values: raising the
// rate limit in config.json and hitting reload — the GUI's natural apply — would
// edit a file nothing reads any more. settings.convert is read per request; these
// two are the only chain assembled at startup, so the chain itself is what has to
// be swappable.
type clientEdge struct {
	store   *config.Store
	inner   http.Handler
	next    atomic.Pointer[http.Handler]
	limiter atomic.Pointer[config.InboundLimiter] // the current limiter; retained for the structural test
	denied  atomic.Int64                          // cumulative across rebuilds (see Denied)
}

func newClientEdge(store *config.Store, inner http.Handler) *clientEdge {
	e := &clientEdge{store: store, inner: inner}
	e.Rebuild()
	return e
}

// Denied reports how many requests the inbound rate limit has turned away since
// the process started (0 when the limit never denied one). Shedding traffic has
// to reach the operator, not only the client that got the 429.
func (e *clientEdge) Denied() int64 {
	return e.denied.Load()
}

// Rebuild assembles the chain from the settings the store holds right now.
func (e *clientEdge) Rebuild() {
	s := e.store.GetSettings()
	h := e.inner
	limiter := config.NewInboundLimiter(s.Inbound)
	if limiter != nil {
		limiter.SetDeniedCounter(&e.denied)
	}
	h = limiter.Middleware(h)
	h = config.NewCORS(s.CORS).Middleware(h)
	e.limiter.Store(limiter)
	e.next.Store(&h)
}

func (e *clientEdge) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if h := e.next.Load(); h != nil {
		(*h).ServeHTTP(w, req)
	}
}

func drainTimeout() time.Duration {
	v := os.Getenv("DRAIN_TIMEOUT")
	if v == "" {
		return 10 * time.Second
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		log.Warnf("DRAIN_TIMEOUT=%q is not a duration (try 30s, 5m) — using 10s", v)
		return 10 * time.Second
	}
	return d
}

// listenPort resolves the listen port: an explicit `-port` beats `PORT`, which
// beats the 8080 default. A container sets the env var, a person running the
// binary once types the flag, and the flag is the more specific statement about
// this run. The value goes straight into the address, so an unparseable one
// fails at ListenAndServe exactly as the env var always did.
func listenPort(flagValue string) string {
	if flagValue != "" {
		return flagValue
	}
	if env := os.Getenv("PORT"); env != "" {
		return env
	}
	return "8080"
}

// listenHost is the other half of the listen address: every interface by
// default (what `:port` meant), a loopback-only bind one flag away for a box
// that should not answer from the LAN.
func listenHost(flagValue string) string {
	if flagValue != "" {
		return flagValue
	}
	return "0.0.0.0"
}

// tlsPair resolves -tls-cert/-tls-key into the two paths ServeTLS wants, or
// ("", "", nil) when TLS is off and the router serves plain http as before. A
// half-set pair is a typo with a certificate in it, so it is refused here - at
// startup, naming the flag - instead of at the first handshake after the port
// is already bound. A path that does not exist is refused for the same reason.
func tlsPair(certPath, keyPath string) (string, string, error) {
	if certPath == "" && keyPath == "" {
		return "", "", nil
	}
	for _, f := range []struct{ flag, partner, path string }{
		{"-tls-cert", "-tls-key", certPath},
		{"-tls-key", "-tls-cert", keyPath},
	} {
		if f.path == "" {
			return "", "", fmt.Errorf("%s needs %s: TLS takes both or neither", f.flag, f.partner)
		}
		st, err := os.Stat(f.path)
		if err != nil {
			return "", "", fmt.Errorf("%s: %w", f.flag, err)
		}
		if st.IsDir() {
			return "", "", fmt.Errorf("%s: %s is a directory, not a certificate", f.flag, f.path)
		}
	}
	return certPath, keyPath, nil
}
