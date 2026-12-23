package router

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
	"llm-api-router/trace"
)

// The TPM reservation is released by quota.Complete on every exit path, and
// Complete is the only release there is (no TTL). A client that gives up while
// the router is sleeping in the retry backoff returns through the
// context.Done() branch of the backoff select, which is an exit path too.
func TestHandleClientDisconnectInBackoffReleasesQuotaReservation(t *testing.T) {
	var hits atomic.Int32
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		hits.Add(1)
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			t.Fatal("response writer is not a hijacker")
		}
		conn, _, err := hijacker.Hijack()
		if err != nil {
			t.Fatalf("Hijack: %v", err)
		}
		_ = conn.Close() // accepted then closed: a transport error, retried
	}))
	defer dead.Close()

	store, err := config.NewStore(t.TempDir() + "/config.json")
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	quota := config.NewQuotaTracker()
	quota.SetLimitOverride(func(string) (int64, int64) { return 1000, 0 })
	r := New(store, metrics.New(100), nil, nil, quota, trace.New(100, domain.TraceSettings{}), nil)

	if err := store.AddServer(&domain.Server{ID: "s1", Name: "s1", URL: dead.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		ServerID: "s1", TargetModel: "gpt-4", NumRetries: 5, Enabled: true}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4","max_tokens":1000,`+
			`"messages":[{"role":"user","content":"hi"}]}`))
	req = req.WithContext(ctx)
	// The first attempt fails on the closed connection in milliseconds, so the
	// cancel lands while the router is in its 100ms backoff.
	time.AfterFunc(20*time.Millisecond, cancel)
	r.Handle(httptest.NewRecorder(), req)

	if hits.Load() == 0 {
		t.Fatal("the backend was never contacted; the test proves nothing")
	}
	// Nothing completed, so the whole window is free again: a request that
	// declares the full budget must be admitted.
	if !quota.Reserve("s1", 1000) {
		t.Error("the disconnected request left its 1000-token reservation on the server, " +
			"want the TPM window free (a leaked reservation silently erodes capacity)")
	}
}

// A conversion refusal is a local decision: nothing was sent, so it must not
// burn the RPM slot the admission check reserves. The slot used to be taken
// before the dialect plan, and a refused attempt benched the server for the
// rest of the window.
func TestHandleRefusalDoesNotBurnRPMSlot(t *testing.T) {
	var primaryCalls, fallbackCalls atomic.Int32
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		primaryCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4","choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer primary.Close()
	fallback := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		fallbackCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer fallback.Close()

	store, err := config.NewStore(t.TempDir() + "/config.json")
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	quota := config.NewQuotaTracker()
	quota.SetLimitOverride(func(id string) (int64, int64) {
		if id == "primary" {
			return 0, 1 // one request per minute
		}
		return 0, 0
	})
	r := New(store, metrics.New(100), nil, nil, quota, trace.New(100, domain.TraceSettings{}), nil)

	if err := store.AddServer(&domain.Server{ID: "primary", Name: "primary", URL: primary.URL,
		APITypes:  []domain.APIType{domain.APITypeOpenAI},
		Protocols: []domain.ServerProtocol{{Path: "/v1/chat/completions"}}}); err != nil {
		t.Fatalf("AddServer primary: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "fallback", Name: "fallback", URL: fallback.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer fallback: %v", err)
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		ServerID: "primary", TargetModel: "gpt-4",
		Fallbacks: []domain.FallbackEntry{{ServerID: "fallback", TargetModel: "gpt-4"}},
		Enabled:   true}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	// First request: legacy /v1/completions against a declared chat-only
	// primary. The router refuses it locally (the chat template lives in the
	// backend's tokenizer) and the fallback serves; no RPM slot may be spent
	// on a request nothing was sent for.
	req1 := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(
		`{"model":"gpt-4","prompt":"hi"}`))
	w1 := httptest.NewRecorder()
	r.Handle(w1, req1)
	if w1.Code != http.StatusOK {
		t.Fatalf("first request status = %d, want 200 (fallback)", w1.Code)
	}
	if primaryCalls.Load() != 0 || fallbackCalls.Load() != 1 {
		t.Fatalf("calls = primary %d, fallback %d, want 0 and 1", primaryCalls.Load(), fallbackCalls.Load())
	}

	// Second request: a chat request the primary CAN speak to. The refusal did
	// not spend its RPM slot, so the primary serves it.
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
		`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))
	w2 := httptest.NewRecorder()
	r.Handle(w2, req2)
	if w2.Code != http.StatusOK {
		t.Fatalf("second request status = %d, want 200", w2.Code)
	}
	if primaryCalls.Load() != 1 || fallbackCalls.Load() != 1 {
		t.Errorf("calls = primary %d, fallback %d, want 1 and 1 (the refusal must not burn the RPM slot)",
			primaryCalls.Load(), fallbackCalls.Load())
	}
}

// Every upstream call costs an RPM slot, however many retries the attempt
// takes: the provider sees each of them.
func TestHandleRetriesRecordRPMPerUpstreamCall(t *testing.T) {
	var calls atomic.Int32
	flaky := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		if calls.Add(1) == 1 {
			hijacker, ok := w.(http.Hijacker)
			if !ok {
				t.Fatal("response writer is not a hijacker")
			}
			conn, _, err := hijacker.Hijack()
			if err != nil {
				t.Fatalf("Hijack: %v", err)
			}
			_ = conn.Close() // accepted then closed: a transport error, retried
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4","choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer flaky.Close()

	store, err := config.NewStore(t.TempDir() + "/config.json")
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	quota := config.NewQuotaTracker()
	quota.SetLimitOverride(func(string) (int64, int64) { return 0, 100 })
	r := New(store, metrics.New(100), nil, nil, quota, trace.New(100, domain.TraceSettings{}), nil)

	if err := store.AddServer(&domain.Server{ID: "s1", Name: "s1", URL: flaky.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		ServerID: "s1", TargetModel: "gpt-4", NumRetries: 3, Enabled: true}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (served on the retry)", w.Code)
	}
	if calls.Load() != 2 {
		t.Fatalf("backend calls = %d, want 2 (one failure, one retry)", calls.Load())
	}
	_, requests := quota.Usage("s1")
	if requests != 2 {
		t.Errorf("RPM requests = %d, want 2 (one slot per upstream call)", requests)
	}
}

// The last attempt is sent over the quota limit by design; the call still has
// to be accounted, or the window understates the provider's load.
func TestHandleLastAttemptOverRPMRecordsTheCall(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4","choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer srv.Close()

	store, err := config.NewStore(t.TempDir() + "/config.json")
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	quota := config.NewQuotaTracker()
	quota.SetLimitOverride(func(string) (int64, int64) { return 0, 1 })
	r := New(store, metrics.New(100), nil, nil, quota, trace.New(100, domain.TraceSettings{}), nil)

	if err := store.AddServer(&domain.Server{ID: "s1", Name: "s1", URL: srv.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		ServerID: "s1", TargetModel: "gpt-4", NumRetries: 0, Enabled: true}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	doRequest := func() {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))
		w := httptest.NewRecorder()
		r.Handle(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200 (the last attempt is sent anyway)", w.Code)
		}
	}
	doRequest()
	doRequest()

	if calls.Load() != 2 {
		t.Fatalf("backend calls = %d, want 2", calls.Load())
	}
	_, requests := quota.Usage("s1")
	if requests != 2 {
		t.Errorf("RPM requests = %d, want 2 (the over-limit last attempt still costs a slot)", requests)
	}
}

// When admission denies an attempt AFTER the TPM reservation succeeded, the
// reservation must be handed back: Complete is the only release and the
// tracker keeps no TTL, so a leaked reservation silently erodes the window.
func TestHandleQuotaDeniedAttemptReleasesTPMReservation(t *testing.T) {
	var primaryCalls, fallbackCalls atomic.Int32
	newBackend := func(calls *atomic.Int32) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			if answerProbe(w, req) {
				return
			}
			calls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"model":"gpt-4","choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
		}))
	}
	primary := newBackend(&primaryCalls)
	defer primary.Close()
	fallback := newBackend(&fallbackCalls)
	defer fallback.Close()

	store, err := config.NewStore(t.TempDir() + "/config.json")
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	var rpm atomic.Int64
	rpm.Store(1)
	quota := config.NewQuotaTracker()
	quota.SetLimitOverride(func(id string) (int64, int64) {
		if id == "primary" {
			return 20, rpm.Load() // TPM 20, RPM raised mid-test
		}
		return 0, 0
	})
	r := New(store, metrics.New(100), nil, nil, quota, trace.New(100, domain.TraceSettings{}), nil)

	for _, s := range []*domain.Server{
		{ID: "primary", Name: "primary", URL: primary.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "fallback", Name: "fallback", URL: fallback.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer %s: %v", s.ID, err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		ServerID: "primary", TargetModel: "gpt-4",
		Fallbacks: []domain.FallbackEntry{{ServerID: "fallback", TargetModel: "gpt-4"}},
		Enabled:   true}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	doRequest := func() {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
			`{"model":"gpt-4","max_tokens":15,"messages":[{"role":"user","content":"hi"}]}`))
		w := httptest.NewRecorder()
		r.Handle(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", w.Code)
		}
	}

	doRequest() // primary serves: 2 actual tokens, RPM window now 1/1
	doRequest() // primary over RPM: skipped, but its 15-token reservation must be released
	doRequest() // same again
	if primaryCalls.Load() != 1 || fallbackCalls.Load() != 2 {
		t.Fatalf("calls = primary %d, fallback %d, want 1 and 2", primaryCalls.Load(), fallbackCalls.Load())
	}

	rpm.Store(10) // raise the RPM limit: the primary must be admitted again
	doRequest()
	if primaryCalls.Load() != 2 {
		t.Errorf("primary calls = %d, want 2 (a leaked TPM reservation from the skipped attempts blocks it)",
			primaryCalls.Load())
	}
}
