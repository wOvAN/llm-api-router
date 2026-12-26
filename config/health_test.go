package config

import (
	"context"
	"encoding/pem"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"llm-api-router/domain"
	"llm-api-router/pkg/log"
)

func newHealthStore(t *testing.T, url string) *Store {
	t.Helper()
	store, err := NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "s1", Name: "s1", URL: url}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	return store
}

// A deleted server leaves nothing behind. The tracker records an entry per server
// it has ever probed, so a long-lived process with churned config would keep
// answering about ghosts: GetStatus is the admin server list's view of health.
func TestHealthTrackerForgetsDeletedServers(t *testing.T) {
	store := newHealthStore(t, "http://127.0.0.1:1")
	tt := NewHealthTracker(store, time.Hour, nil)
	tt.MarkUnhealthy("s1")
	if _, ok := tt.GetStatus()["s1"]; !ok {
		t.Fatal("the fixture left no status entry to sweep")
	}
	if err := store.DeleteServer("s1"); err != nil {
		t.Fatalf("DeleteServer: %v", err)
	}
	tt.checkAll()
	if _, ok := tt.GetStatus()["s1"]; ok {
		t.Error("the tracker still reports health for a server the config does not define")
	}
}

// A probe that answers 401/403/429 is a backend that is up and refusing us (a
// missing or expired api_key, a throttled /v1/models) — not an outage. Marking
// it down hides the real cause: the GUI prints "down", the router skips it, and
// nobody sees the key problem. Real traffic still fails on its 401, and the
// status-aware rate limiter cools it down with a reason that says so.
func TestHealthProbeAcceptsRefusalAsUp(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		want   bool
	}{
		{"ok", http.StatusOK, true},
		{"unauthorized", http.StatusUnauthorized, true},
		{"forbidden", http.StatusForbidden, true},
		{"rate limited", http.StatusTooManyRequests, true},
		{"server error", http.StatusInternalServerError, false},
		{"not found", http.StatusNotFound, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
			}))
			defer backend.Close()

			tt := NewHealthTracker(newHealthStore(t, backend.URL), time.Hour, nil)
			tt.MarkUnhealthy("s1") // the probe only re-checks a server it thinks is down
			tt.checkAll()

			if got := tt.IsHealthy("s1"); got != tc.want {
				t.Errorf("probe answered %d: healthy = %v, want %v", tc.status, got, tc.want)
			}
		})
	}
}

// Anthropic-compatible backends authenticate with x-api-key, not only
// Authorization: a probe that sends just one reads as 401/403 on those.
func TestHealthProbeSendsBothAuthHeaders(t *testing.T) {
	var auth, apiKey string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth, apiKey = r.Header.Get("Authorization"), r.Header.Get("x-api-key")
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	store := newHealthStore(t, backend.URL)
	srv, _ := store.GetServer("s1")
	srv.APIKey = "secret"
	tt := NewHealthTracker(store, time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	if auth != "Bearer secret" {
		t.Errorf("Authorization = %q, want Bearer secret", auth)
	}
	if apiKey != "secret" {
		t.Errorf("x-api-key = %q, want secret", apiKey)
	}
}

// The other side of the same gate: a probe that gets no HTTP answer at all is an
// outage, and must stay down.
func TestHealthProbeDoesNotFollowCrossOriginRedirectWithCredentials(t *testing.T) {
	redirected := make(chan http.Header, 1)
	destination := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirected <- r.Header.Clone()
		w.WriteHeader(http.StatusOK)
	}))
	defer destination.Close()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", destination.URL)
		w.WriteHeader(http.StatusFound)
	}))
	defer backend.Close()

	store := newHealthStore(t, backend.URL)
	srv, _ := store.GetServer("s1")
	srv.APIKey = "secret"
	tt := NewHealthTracker(store, time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	select {
	case h := <-redirected:
		t.Errorf("cross-origin redirect followed; x-api-key=%q", h.Get("x-api-key"))
	default:
	}
}

func TestCustomHealthProbeDoesNotOverwriteCapabilities(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte("ready"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	}))
	defer backend.Close()

	store := newHealthStore(t, backend.URL)
	srv, _ := store.GetServer("s1")
	caps := NewCapabilitiesCache()
	caps.Observe(srv, []byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	tt := NewHealthTracker(store, time.Hour, caps)
	tt.SetProbe("/health", 2*time.Second)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	if vision, known := caps.Vision(context.Background(), srv, "chat"); !known || !vision {
		t.Errorf("Vision(chat) = %v,%v, want the earlier model listing to survive", vision, known)
	}
}

func TestHealthProbeMarksUnreachableServerDown(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}
	url := "http://" + ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	tt := NewHealthTracker(newHealthStore(t, url), time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	if tt.IsHealthy("s1") {
		t.Error("a server that refuses connections must stay unhealthy")
	}
}

func TestHealthProbeErrorLogRedactsURLCredentials(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	rawURL := dead.URL
	dead.Close()
	rawURL = strings.Replace(rawURL, "http://", "http://usersecret:passwordsecret@", 1) + "/v1?token=querysecret"

	var logs lockedLogBuffer
	prev := log.Default()
	log.SetDefault(log.New(&logs, log.LevelDebug))
	t.Cleanup(func() { log.SetDefault(prev) })

	tt := NewHealthTracker(newHealthStore(t, rawURL), time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	out := logs.String()
	if !strings.Contains(out, "probe failed") {
		t.Fatalf("the failed probe was not logged: %s", out)
	}
	for _, secret := range []string{"usersecret", "passwordsecret", "querysecret"} {
		if strings.Contains(out, secret) {
			t.Errorf("health probe log exposes URL credential %q: %s", secret, out)
		}
	}
}

// The probe already GETs /v1/models and threw the payload away, while the
// capability cache walks to the same URL for the same listing on its own
// schedule. The probe answers feed the cache (and a server that comes back
// re-discovers its models on the call that found it).
func TestHealthProbeFeedsCapabilities(t *testing.T) {
	var hits atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"whisper","task":"asr"},{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	}))
	defer backend.Close()

	caps := NewCapabilitiesCache()
	tt := NewHealthTracker(newHealthStore(t, backend.URL), time.Hour, caps)
	tt.MarkUnhealthy("s1")
	tt.checkAll()

	if got := hits.Load(); got != 1 {
		t.Fatalf("backend probed %d times, want 1", got)
	}
	srv, ok := tt.store.GetServer("s1")
	if !ok {
		t.Fatal("server gone")
	}
	if audio, known := caps.Audio(context.Background(), srv, "whisper"); !audio || !known {
		t.Errorf("Audio(whisper) = %v,%v, want true,true (the probe's listing said asr)", audio, known)
	}
	if vision, known := caps.Vision(context.Background(), srv, "chat"); !vision || !known {
		t.Errorf("Vision(chat) = %v,%v, want true,true (the probe's listing said image)", vision, known)
	}
	if got := hits.Load(); got != 1 {
		t.Errorf("backend probed %d times, want 1 (the capability answers came from the cache)", got)
	}
}

// A backend that says "come back in two minutes" to the probe is obeyed: the
// next probe happens after the window, not on the next 30s tick.
func TestHealthProbeBacksOffAfter429(t *testing.T) {
	var hits atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Retry-After", "120")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer backend.Close()

	tt := NewHealthTracker(newHealthStore(t, backend.URL), time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()
	if got := hits.Load(); got != 1 {
		t.Fatalf("backend probed %d times, want 1", got)
	}
	tt.checkAll()
	tt.checkAll()
	if got := hits.Load(); got != 1 {
		t.Errorf("backend probed %d times within its Retry-After window, want 1", got)
	}
}

// The throttle belongs to the backend, not to the particular probe answer: a
// probe that says 429 marks the server healthy, but if the router later sees a
// transport failure and marks it down, the next probe must still obey the window.
func TestHealthProbeRetryAfterSurvivesServerGoingDown(t *testing.T) {
	var hits atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.Header().Set("Retry-After", "120")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer backend.Close()

	tt := NewHealthTracker(newHealthStore(t, backend.URL), time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()
	if got := hits.Load(); got != 1 {
		t.Fatalf("first probe hits = %d, want 1", got)
	}
	tt.MarkUnhealthy("s1") // the router saw a failure; the probe must not hammer inside the window
	tt.checkAll()
	if got := hits.Load(); got != 1 {
		t.Errorf("backend probed %d times inside its Retry-After window, want 1", got)
	}
}

// A backend that does not serve /v1/models is not an outage: the probe has to be
// pointed at the readiness route it does serve, and the per-probe bound is the
// same knob a slow-loading model needs.
func TestHealthProbeEndpointIsConfigurable(t *testing.T) {
	var seen []string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, r.URL.Path)
		if r.URL.Path == "/ready" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer backend.Close()

	tt := NewHealthTracker(newHealthStore(t, backend.URL), time.Hour, nil)
	tt.MarkUnhealthy("s1")
	tt.checkAll()
	if tt.IsHealthy("s1") {
		t.Fatal("the default probe path is /v1/models, which this backend 404s")
	}

	tt.SetProbe("/ready", 2*time.Second)
	tt.checkAll()
	if !tt.IsHealthy("s1") {
		t.Errorf("the probe still probes %v, want the configured /ready", seen)
	}
}

// A local backend serving a self-signed certificate is unreachable to a client
// that verifies the chain: the handshake fails before the probe reaches it. The
// health tracker owns "reachable", so without the per-server flag reaching the
// probe it benches a perfectly good box and the router skips it forever.
func TestHealthProbeHonoursInsecureTLSOrACACert(t *testing.T) {
	backend := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"chat"}]}`))
	}))
	defer backend.Close()

	caPath := filepath.Join(t.TempDir(), "ca.pem")
	cert := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: backend.Certificate().Raw})
	if err := os.WriteFile(caPath, cert, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	newTracker := func(srv domain.Server) *HealthTracker {
		store, err := NewStore(filepath.Join(t.TempDir(), "config.json"))
		if err != nil {
			t.Fatalf("NewStore: %v", err)
		}
		srv.ID, srv.Name, srv.URL = "s1", "s1", backend.URL
		if err := store.AddServer(&srv); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
		tt := NewHealthTracker(store, time.Hour, nil)
		tt.MarkUnhealthy("s1")
		tt.checkAll()
		return tt
	}

	if !newTracker(domain.Server{InsecureTLS: true}).IsHealthy("s1") {
		t.Error("a self-signed backend declared insecure_tls must probe healthy")
	}
	if !newTracker(domain.Server{TLSCACert: caPath}).IsHealthy("s1") {
		t.Error("a self-signed backend whose certificate the operator supplied must probe healthy")
	}
	if newTracker(domain.Server{}).IsHealthy("s1") {
		t.Error("the same backend must stay down for a server that declares neither")
	}
}
