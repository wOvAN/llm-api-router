package router

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"llm-api-router/config"
	"llm-api-router/domain"
)

// A request whose estimated prompt is bigger than the window a backend declares
// can not be served by it — the engine will answer 400 after eating the whole
// prompt. Declaring the window is the operator's word, so the router moves the
// request to the attempt that declares room for it (the last attempt is always
// tried anyway). A rule that declares no window gates nothing.
func TestHandleSkipsAttemptTooSmallForContext(t *testing.T) {
	var small, big atomic.Int32
	smallSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		small.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"the request context size exceeds the model's context size"}}`))
	}))
	defer smallSrv.Close()
	bigSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		big.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"long-ctx","choices":[{"finish_reason":"stop"}]}`))
	}))
	defer bigSrv.Close()

	r, store, ms, _ := newTestRouter(t)
	for _, s := range []*domain.Server{
		{ID: "small", Name: "Small", URL: smallSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "big", Name: "Big", URL: bigSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"chat"},
		TargetModel:    "chat",
		ServerID:       "small",
		ContextWindow:  1000,
		Fallbacks: []domain.FallbackEntry{
			{ServerID: "big", ContextWindow: 200000},
		},
		Enabled: true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	prompt := strings.Repeat("word ", 4000) // ~5k chars ≈ 1.25k tokens > 1000
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"chat","messages":[{"role":"user","content":"`+prompt+`"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", got, w.Body.String())
	}
	if got := small.Load(); got != 0 {
		t.Errorf("the 1000-token backend was hit %d times, want 0 (the prompt is bigger)", got)
	}
	if got := big.Load(); got != 1 {
		t.Errorf("the 200k backend hit %d times, want 1", got)
	}
	if rec := ms.Recent(); len(rec) != 1 || !rec[0].WasFallback {
		t.Errorf("recent = %+v, want one fallback request", rec)
	}
}

// The other side of the gate: a request that fits is untouched, and a rule with
// no declared window routes exactly as before (an absent declaration is not a
// declaration of zero).
func TestHandleContextWindowGateStaysInert(t *testing.T) {
	var hits, fallbacks atomic.Int32
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4","choices":[{"finish_reason":"stop"}]}`))
	}))
	defer primary.Close()
	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		fallbacks.Add(1)
	}))
	defer backup.Close()

	r, store, _, _ := newTestRouter(t)
	for _, s := range []*domain.Server{
		{ID: "s1", Name: "S1", URL: primary.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "s2", Name: "S2", URL: backup.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"gpt-4"},
		TargetModel:    "gpt-4",
		ServerID:       "s1",
		ContextWindow:  8000,
		Fallbacks:      []domain.FallbackEntry{{ServerID: "s2"}},
		Enabled:        true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", got, w.Body.String())
	}
	if hits.Load() != 1 || fallbacks.Load() != 0 {
		t.Errorf("hits = %d, fallbacks = %d, want 1 and 0", hits.Load(), fallbacks.Load())
	}
}

// The same gate with no operator declaration: a backend that states its own
// window in its /v1/models entry is enough to move an oversized request to the
// sibling that states room. An operator declaration still outranks it.
func TestHandleContextWindowGateUsesTheBackendsOwnDeclaration(t *testing.T) {
	var small, big atomic.Int32
	smallSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		small.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"the request context size exceeds the model's context size"}}`))
	}))
	defer smallSrv.Close()
	bigSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if answerProbe(w, req) {
			return
		}
		big.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"chat","choices":[{"finish_reason":"stop"}]}`))
	}))
	defer bigSrv.Close()

	_, store, ms, ts := newTestRouter(t)
	for _, s := range []*domain.Server{
		{ID: "small", Name: "Small", URL: smallSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "big", Name: "Big", URL: bigSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"chat"},
		TargetModel:    "chat",
		ServerID:       "small",
		Fallbacks:      []domain.FallbackEntry{{ServerID: "big"}},
		Enabled:        true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	// What the health probe feeds the shared cache with.
	caps := config.NewCapabilitiesCache()
	smallServer, _ := store.GetServer("small")
	bigServer, _ := store.GetServer("big")
	caps.Observe(smallServer, []byte(`{"data":[{"id":"chat","context_length":1024}]}`))
	caps.Observe(bigServer, []byte(`{"data":[{"id":"chat","context_length":200000}]}`))
	r := New(store, ms, nil, nil, nil, ts, caps)

	prompt := strings.Repeat("word ", 4000) // ~5k chars ≈ 1.25k tokens > 1024
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"chat","messages":[{"role":"user","content":"`+prompt+`"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", got, w.Body.String())
	}
	if got := small.Load(); got != 0 {
		t.Errorf("the 1024-token backend was hit %d times, want 0 (the prompt is bigger)", got)
	}
	if got := big.Load(); got != 1 {
		t.Errorf("the 200k backend hit %d times, want 1", got)
	}
}

// The health tracker pings the servers it thinks are DOWN, so in the default
// deployment a server that is up has never been asked for its listing: the
// request path is the only thing that learns a backend's declared window. This
// is that probe, end to end, with a config that declares nothing.
func TestHandleContextWindowGateProbesTheBackendItself(t *testing.T) {
	var small, big atomic.Int32
	listing := func(counter *atomic.Int32, window int) http.HandlerFunc {
		return func(w http.ResponseWriter, req *http.Request) {
			if req.Method == http.MethodGet {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"data":[{"id":"chat","context_length":` + strconv.Itoa(window) + `}]}`))
				return
			}
			counter.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"model":"chat","choices":[{"finish_reason":"stop"}]}`))
		}
	}
	smallSrv := httptest.NewServer(listing(&small, 1024))
	defer smallSrv.Close()
	bigSrv := httptest.NewServer(listing(&big, 200000))
	defer bigSrv.Close()

	_, store, ms, ts := newTestRouter(t)
	for _, s := range []*domain.Server{
		{ID: "small", Name: "Small", URL: smallSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "big", Name: "Big", URL: bigSrv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"chat"},
		TargetModel:    "chat",
		ServerID:       "small",
		Fallbacks:      []domain.FallbackEntry{{ServerID: "big"}},
		Enabled:        true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	r := New(store, ms, nil, nil, nil, ts, config.NewCapabilitiesCache())

	prompt := strings.Repeat("word ", 4000) // ~5k chars ≈ 1.25k tokens > 1024
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"chat","messages":[{"role":"user","content":"`+prompt+`"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", got, w.Body.String())
	}
	if got := small.Load(); got != 0 {
		t.Errorf("the 1024-token backend was hit %d times, want 0 (the probe is what knows)", got)
	}
	if got := big.Load(); got != 1 {
		t.Errorf("the 200k backend hit %d times, want 1", got)
	}
}

// The listing and the gate must read the same window. A config that declares
// nothing still advertises what the backend states for its own model (clients
// size prompts off context_window), an operator declaration still outranks it,
// and a model the backend says nothing about stays absent rather than 0.
func TestListModelsReportsTheBackendsOwnContextWindow(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method == http.MethodGet {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"chat","context_length":32768},{"id":"declared","context_length":1024}]}`))
			return
		}
		answerProbe(w, req)
	}))
	defer backend.Close()

	_, store, ms, ts := newTestRouter(t)
	if err := store.AddServer(&domain.Server{ID: "s1", Name: "S1", URL: backend.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	for _, rule := range []*domain.RoutingRule{
		{IncomingModels: []string{"chat"}, TargetModel: "chat", ServerID: "s1", Enabled: true},
		{IncomingModels: []string{"declared"}, TargetModel: "declared", ServerID: "s1", ContextWindow: 8000, Enabled: true},
		{IncomingModels: []string{"silent"}, TargetModel: "silent", ServerID: "s1", Enabled: true},
	} {
		if err := store.AddRule(rule); err != nil {
			t.Fatalf("AddRule: %v", err)
		}
	}
	r := New(store, ms, nil, nil, nil, ts, config.NewCapabilitiesCache())

	w := httptest.NewRecorder()
	r.Handle(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))

	var payload struct {
		Data []struct {
			ID             string `json:"id"`
			ContextWindow  *int   `json:"context_window"`
			MaxInputTokens *int   `json:"max_input_tokens"`
			MaxModelLen    *int   `json:"max_model_len"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode /v1/models: %v (%s)", err, w.Body.String())
	}
	type windows struct{ cw, mit, mml *int }
	got := map[string]windows{}
	for _, m := range payload.Data {
		got[m.ID] = windows{m.ContextWindow, m.MaxInputTokens, m.MaxModelLen}
	}
	if len(got) != 3 {
		t.Fatalf("listed %d models, want 3: %s", len(got), w.Body.String())
	}
	// The same number under every spelling a harness decodes off this listing:
	// opencode's litellm plugin reads max_input_tokens, its vllm plugin
	// max_model_len, and neither reads context_window - so a client that only
	// knows those two would compact at its own default on a 1M backend.
	for id, want := range map[string]int{"chat": 32768, "declared": 8000} {
		for field, p := range map[string]*int{
			"context_window": got[id].cw, "max_input_tokens": got[id].mit, "max_model_len": got[id].mml,
		} {
			switch {
			case p == nil:
				t.Errorf("%s: %s absent, want %d", id, field, want)
			case *p != want:
				t.Errorf("%s: %s = %d, want %d", id, field, *p, want)
			}
		}
	}
	for field, p := range map[string]*int{
		"context_window": got["silent"].cw, "max_input_tokens": got["silent"].mit, "max_model_len": got["silent"].mml,
	} {
		if p != nil {
			t.Errorf("silent: %s = %d, want absent (nobody states a window)", field, *p)
		}
	}
}
