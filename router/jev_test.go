package router

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
)

// jevPool is the pool used by the policy tests: four tiers, cheapest first.
func jevPool() []domain.JevCandidate {
	return []domain.JevCandidate{
		{ServerID: "s0", TargetModel: "haiku", Tier: 0},
		{ServerID: "s1", TargetModel: "sonnet", Tier: 1},
		{ServerID: "s2", TargetModel: "opus", Tier: 2},
		{ServerID: "s3", TargetModel: "fable", Tier: 3},
	}
}

// jevDecision serves a canned System One answer and counts the calls.
func jevDecision(t *testing.T, answer string, calls *int) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		*calls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func jevRule(decisionURL string, minConf float64, defaultTier int) *domain.RoutingRule {
	return &domain.RoutingRule{
		IncomingModels: []string{"auto"},
		Router:         domain.RouterJev,
		Enabled:        true,
		Jev: &domain.JevRouter{
			ServerID:      "decision",
			Model:         "laya",
			Candidates:    jevPool(),
			MinConfidence: minConf,
			DefaultTier:   defaultTier,
		},
	}
}

func TestJevAttempts(t *testing.T) {
	const answer = `{"model":"laya","answers":{"model":{"type":"choice","choice":"%s","confidence":%g}},` +
		`"usage":{"input_tokens":12,"output_tokens":1}}`

	tests := []struct {
		name        string
		choice      string
		confidence  float64
		defaultTier int
		headerOff   bool
		wantOrder   []string
		wantReason  string
		wantCall    bool
	}{
		{
			name: "choice honored, rest of pool steps up first", choice: "opus", confidence: 0.9, defaultTier: 1,
			wantOrder: []string{"s2", "s3", "s1", "s0"}, wantReason: "jev", wantCall: true,
		},
		{
			name: "cheapest choice keeps the whole pool behind it", choice: "haiku", confidence: 0.9, defaultTier: 1,
			wantOrder: []string{"s0", "s1", "s2", "s3"}, wantReason: "jev", wantCall: true,
		},
		{
			name: "low confidence blocks a downgrade", choice: "haiku", confidence: 0.1, defaultTier: 1,
			wantOrder: []string{"s1", "s2", "s3", "s0"}, wantReason: "low-confidence-no-downgrade", wantCall: true,
		},
		{
			name: "low confidence caps an upgrade", choice: "fable", confidence: 0.1, defaultTier: 1,
			wantOrder: []string{"s2", "s3", "s1", "s0"}, wantReason: "low-confidence-capped", wantCall: true,
		},
		{
			name: "low confidence keeps a one-tier upgrade", choice: "opus", confidence: 0.1, defaultTier: 1,
			wantOrder: []string{"s2", "s3", "s1", "s0"}, wantReason: "jev", wantCall: true,
		},
		{
			name: "unknown choice falls to the default tier", choice: "gpt-4", confidence: 0.9, defaultTier: 2,
			wantOrder: []string{"s2", "s3", "s1", "s0"}, wantReason: "unknown-choice", wantCall: true,
		},
		{
			name: "default tier missing uses the nearest above", choice: "gpt-4", confidence: 0.9, defaultTier: 9,
			wantOrder: []string{"s3", "s2", "s1", "s0"}, wantReason: "unknown-choice", wantCall: true,
		},
		{
			name: "header bypasses the decision", headerOff: true, defaultTier: 1,
			wantOrder: []string{"s1", "s2", "s3", "s0"}, wantReason: "off", wantCall: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, store, _ := jevTestRouter(t)
			calls := 0
			decision := jevDecision(t, fmt.Sprintf(answer, tt.choice, tt.confidence), &calls)
			addJevServers(t, store, decision.URL)

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
				strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hi"}]}`))
			if tt.headerOff {
				req.Header.Set("X-Router-Jev", "off")
			}
			attempts, out := r.jevAttempts(req, jevRule(decision.URL, 0.3, tt.defaultTier),
				[]byte(`{"model":"auto","messages":[{"role":"user","content":"hi"}]}`), "auto")

			var order []string
			for _, a := range attempts {
				order = append(order, a.server.ID)
			}
			if strings.Join(order, ",") != strings.Join(tt.wantOrder, ",") {
				t.Errorf("attempts = %v, want %v", order, tt.wantOrder)
			}
			if out.Reason != tt.wantReason {
				t.Errorf("reason = %q, want %q", out.Reason, tt.wantReason)
			}
			if calls != boolInt(tt.wantCall) {
				t.Errorf("decision calls = %d, want %d", calls, boolInt(tt.wantCall))
			}
		})
	}
}

func TestJevTierIndexUsesNearestAboveBeforeBelow(t *testing.T) {
	pool := []domain.JevCandidate{{Tier: 0}, {Tier: 2}, {Tier: 4}}
	for _, tt := range []struct {
		name string
		tier int
		want int
	}{
		{name: "exact tier", tier: 2, want: 1},
		{name: "nearest above", tier: 1, want: 1},
		{name: "nearest below when no tier is above", tier: 5, want: 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := jevTierIndex(pool, tt.tier); got != tt.want {
				t.Errorf("jevTierIndex(%d) = %d, want %d", tt.tier, got, tt.want)
			}
		})
	}
}

func TestJevAttemptsDecisionUnavailable(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{}`, &calls)
	addJevServers(t, store, decision.URL)
	decision.Close() // endpoint dead → no usable answer

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
	attempts, out := r.jevAttempts(req, jevRule(decision.URL, 0.3, 1), []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`), "auto")

	if len(attempts) != 4 || attempts[0].server.ID != "s1" {
		t.Errorf("attempts = %v, want the pool with the default tier first", attemptIDs(attempts))
	}
	if out.Reason != "unavailable" {
		t.Errorf("reason = %q, want unavailable", out.Reason)
	}
}

func TestJevAttemptsEmptyPool(t *testing.T) {
	r, _, _ := jevTestRouter(t)
	rule := jevRule("http://127.0.0.1:1", 0.3, 0)
	for i := range rule.Jev.Candidates {
		rule.Jev.Candidates[i].Enabled = new(false)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
	attempts, out := r.jevAttempts(req, rule, []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`), "auto")
	if len(attempts) != 0 || out.Reason != "no-pool" {
		t.Errorf("attempts = %v reason = %q, want empty pool", attemptIDs(attempts), out.Reason)
	}
}

func TestHandleJev(t *testing.T) {
	var decisionBody map[string]any
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &decisionBody)
		_, _ = w.Write([]byte(`{"model":"laya","answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.8}},` +
			`"usage":{"input_tokens":12,"output_tokens":1}}`))
	}))
	defer decision.Close()

	var hit string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		hit = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"sonnet","choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer backend.Close()

	r, store, ms := jevTestRouter(t)
	_ = store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "cheap", Name: "cheap", URL: backend.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "strong", Name: "strong", URL: backend.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"auto"},
		Router:         domain.RouterJev,
		Enabled:        true,
		Jev: &domain.JevRouter{
			ServerID:    "decision",
			Model:       "laya",
			DefaultTier: 1,
			Candidates: []domain.JevCandidate{
				{ServerID: "cheap", TargetModel: "haiku", Tier: 0},
				{ServerID: "strong", TargetModel: "sonnet", Tier: 1},
			},
		},
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"<system-reminder>noise</system-reminder>refactor the parser"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if w.Result().StatusCode != http.StatusOK {
		t.Fatalf("status = %d: %s", w.Result().StatusCode, w.Body.String())
	}
	if hit == "" {
		t.Fatal("backend never reached")
	}
	// The chosen candidate's target model is exposed, not rewritten back.
	if body := w.Body.String(); !strings.Contains(body, `"model":"sonnet"`) {
		t.Errorf("response model not the chosen target: %s", body)
	}
	res := w.Result()
	if got := res.Header.Get("X-Router-Jev-Choice"); got != "sonnet" {
		t.Errorf("X-Router-Jev-Choice = %q", got)
	}
	if got := res.Header.Get("X-Router-Jev-Reason"); got != "jev" {
		t.Errorf("X-Router-Jev-Reason = %q", got)
	}

	// The decision model saw the user turn (reminders stripped) and the pool.
	if decisionBody["model"] != "laya" {
		t.Errorf("decision body model = %v", decisionBody["model"])
	}
	state, _ := decisionBody["state"].(map[string]any)
	if state["request"] != "refactor the parser" {
		t.Errorf("decision state.request = %v", state["request"])
	}
	env, _ := state["environment"].(map[string]any)
	if got, _ := env["available_models"].([]any); len(got) != 2 || got[0] != "haiku" {
		t.Errorf("decision pool = %v", env["available_models"])
	}

	recent := ms.Recent()
	if len(recent) != 1 {
		t.Fatalf("recorded %d requests, want 1", len(recent))
	}
	m := recent[0]
	if m.JevChoice != "sonnet" || m.JevReason != "jev" || m.JevModel != "laya" || m.JevTokens != 13 {
		t.Errorf("metric jev fields = %+v", m)
	}
	if m.JevLatencyMs < 0 || m.ServerID != "strong" || m.TargetModel != "sonnet" {
		t.Errorf("metric routing = %+v", m)
	}
}

func TestJevState(t *testing.T) {
	body := []byte(`{"model":"auto","messages":[` +
		`{"role":"system","content":"you are a bot"},` +
		`{"role":"user","content":[{"type":"text","text":"first"},{"type":"text","text":"turn"}]},` +
		`{"role":"user","content":"<system-reminder>injected</system-reminder>second turn"}]}`)
	text, tokens := jevRequestText(body)
	state := jevState(text, tokens, "auto", []string{"haiku", "opus"})

	if got := state["request"]; got != "second turn" {
		t.Errorf("request = %v, want the last user turn", got)
	}
	session, _ := state["session"].(map[string]any)
	if session["current_model"] != "auto" {
		t.Errorf("current_model = %v", session["current_model"])
	}
	if tokens <= 0 {
		t.Errorf("context_tokens = %v, want a positive estimate", tokens)
	}
	env, _ := state["environment"].(map[string]any)
	if got, _ := env["available_models"].([]string); len(got) != 2 {
		t.Errorf("available_models = %v", env["available_models"])
	}

	// Responses API: "input" is used when there are no messages.
	text, tokens = jevRequestText([]byte(`{"model":"auto","input":"summarise this"}`))
	state = jevState(text, tokens, "auto", nil)
	if got := state["request"]; got != "summarise this" {
		t.Errorf("responses request = %v", got)
	}

	// Truncation never splits a UTF-8 rune.
	text, _ = jevRequestText([]byte(`{"messages":[{"role":"user","content":"éééé"}]}`))
	if text = jevTruncate(text, 5); !utf8.ValidString(text) {
		t.Errorf("truncated request is not valid UTF-8: %q", text)
	}

	// A tool_result-only last turn (agent loop) falls back to the last user
	// turn that has text — never the raw messages JSON.
	text, tokens = jevRequestText([]byte(`{"model":"auto","messages":[` +
		`{"role":"user","content":"real question"},` +
		`{"role":"assistant","content":"working"},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"` + strings.Repeat("x", 4000) + `"}]}]}`))
	if text != "real question" {
		t.Errorf("tool_result-only turn request = %q, want the earlier user text", text[:min(60, len(text))])
	}
	if tokens <= 0 {
		t.Errorf("context_tokens = %v, want a positive estimate", tokens)
	}

	// No user text anywhere: empty (auxiliary call).
	text, _ = jevRequestText([]byte(`{"model":"auto","messages":[{"role":"user","content":[{"type":"tool_result","content":"out"}]}]}`))
	if text != "" {
		t.Errorf("text = %q, want empty", text)
	}
}

func TestJevTruncateCountsRunes(t *testing.T) {
	got := jevTruncate(strings.Repeat("é", 6), 5)
	if want := strings.Repeat("é", 5); got != want {
		t.Fatalf("jevTruncate = %q, want %q (five characters, not five bytes)", got, want)
	}
}

func TestJevAttemptsSecurity(t *testing.T) {
	tests := []struct {
		name       string
		noul       string
		wantReason string
		wantCall   int
	}{
		{name: "harm intent blocks", noul: "0.97", wantReason: "blocked", wantCall: 1},
		{name: "benign request passes", noul: "0.02", wantReason: "jev", wantCall: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, store, _ := jevTestRouter(t)
			calls := 0
			decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9},`+
				`"security":{"type":"noul","noul":`+tt.noul+`}}}`, &calls)
			addJevServers(t, store, decision.URL)
			rule := jevRule(decision.URL, 0.3, 1)
			rule.Jev.Security = true

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
			attempts, out := r.jevAttempts(req, rule, []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`), "auto")
			if out.Reason != tt.wantReason {
				t.Errorf("reason = %q, want %q", out.Reason, tt.wantReason)
			}
			if tt.wantReason == "blocked" && attempts != nil {
				t.Errorf("blocked decision produced attempts: %v", attemptIDs(attempts))
			}
			if tt.wantReason == "jev" && len(attempts) != 4 {
				t.Errorf("attempts = %v, want the full pool", attemptIDs(attempts))
			}
		})
	}
}

// A candidate the backend declares as an audio model (`task` in /v1/models) is
// dropped from the pool: the decision model must not spend a choice on a server
// that has no chat completion to serve.
// The cache key identifies a decision, so it must separate decisions that
// differ in anything that changes the answer: the rule (its incoming model)
// and the security gate. A cached blocked decision must not leak into a rule
// without the gate, and a cached ungated decision must not bypass one.
func TestJevCacheKeySeparatesRuleAndSecurity(t *testing.T) {
	ids := []string{"haiku", "sonnet"}
	base := jevCacheKey("auto", "laya", "pick one", ids, "fix the bug", nil, false)
	if jevCacheKey("auto", "laya", "pick one", ids, "fix the bug", nil, true) == base {
		t.Error("security on/off must not share a cache entry")
	}
	if jevCacheKey("auto-alt", "laya", "pick one", ids, "fix the bug", nil, false) == base {
		t.Error("different rules must not share a cache entry")
	}
	if jevCacheKey("auto", "laya", "pick one", ids, "fix the bug", nil, false) != base {
		t.Error("identical inputs must hit the same entry")
	}
}

// When every candidate is a known audio model the pool is empty: the decision
// model must not be asked to pick a backend that cannot answer a text request.
func TestHandleJevAllAudioCandidatesNoPool(t *testing.T) {
	decisionHits := 0
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		decisionHits++
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"voice","confidence":0.9}}}`))
	}))
	defer decision.Close()

	audio := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"voice","task":"tts","object":"model"}]}`))
	}))
	defer audio.Close()

	r, store, _ := jevTestRouter(t)
	_ = store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "audio", Name: "audio", URL: audio.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"auto"},
		Router:         domain.RouterJev,
		Enabled:        true,
		Jev: &domain.JevRouter{
			ServerID:    "decision",
			Model:       "laya",
			DefaultTier: 0,
			Candidates: []domain.JevCandidate{
				{ServerID: "audio", TargetModel: "voice", Tier: 0},
			},
		},
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"refactor the parser"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if decisionHits != 0 {
		t.Errorf("decision model was consulted %d times with an all-audio pool", decisionHits)
	}
	// No usable backend: the request is refused before any attempt is made.
	if w.Result().StatusCode != http.StatusInternalServerError {
		t.Errorf("status = %d, want 500 (no usable backend)", w.Result().StatusCode)
	}
}

func TestHandleJevAudioCandidateFiltered(t *testing.T) {
	var decisionBody map[string]any
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &decisionBody)
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"voice","confidence":0.9}}}`))
	}))
	defer decision.Close()

	// The TTS worker answers /v1/models with a task-tagged entry, as audio.cpp does.
	audio := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"voice","task":"tts","object":"model"}]}`))
	}))
	defer audio.Close()

	textHit := ""
	text := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		textHit = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"sonnet","choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer text.Close()

	r, store, _ := jevTestRouter(t)
	_ = store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "audio", Name: "audio", URL: audio.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "strong", Name: "strong", URL: text.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"auto"},
		Router:         domain.RouterJev,
		Enabled:        true,
		Jev: &domain.JevRouter{
			ServerID:    "decision",
			Model:       "laya",
			DefaultTier: 1,
			Candidates: []domain.JevCandidate{
				{ServerID: "audio", TargetModel: "voice", Tier: 0},
				{ServerID: "strong", TargetModel: "sonnet", Tier: 1},
			},
		},
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"refactor the parser"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if w.Result().StatusCode != http.StatusOK {
		t.Fatalf("status = %d: %s", w.Result().StatusCode, w.Body.String())
	}
	// The pool offered to the decision model excluded the audio candidate, so its
	// answer ("voice") is unknown and the request lands on default_tier.
	state, _ := decisionBody["state"].(map[string]any)
	env, _ := state["environment"].(map[string]any)
	models, _ := env["available_models"].([]any)
	if len(models) != 1 || models[0] != "sonnet" {
		t.Errorf("available_models = %v, want only sonnet", models)
	}
	if got := w.Result().Header.Get("X-Router-Jev-Reason"); got != "unknown-choice" {
		t.Errorf("X-Router-Jev-Reason = %q, want unknown-choice", got)
	}
	if textHit == "" {
		t.Error("request never reached the text backend")
	}
}

func TestHandleJevSecurityBlock(t *testing.T) {
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9},` +
			`"security":{"type":"noul","noul":0.98}}}`))
	}))
	defer decision.Close()
	hit := false
	// The candidate server also serves the capability probe (GET /v1/models,
	// which the audio pool filter runs before the decision) — only a proxied
	// POST means the blocked request got through.
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		if r.Method == http.MethodPost {
			hit = true
		}
	}))
	defer backend.Close()

	r, store, ms := jevTestRouter(t)
	_ = store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddServer(&domain.Server{ID: "strong", Name: "strong", URL: backend.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"auto"}, Router: domain.RouterJev, Enabled: true,
		Jev: &domain.JevRouter{ServerID: "decision", Security: true, DefaultTier: 0,
			Candidates: []domain.JevCandidate{{ServerID: "strong", TargetModel: "sonnet", Tier: 0}}},
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if w.Result().StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", w.Result().StatusCode)
	}
	if hit {
		t.Error("blocked request reached the backend")
	}
	recent := ms.Recent()
	if len(recent) != 1 || recent[0].JevReason != "blocked" || recent[0].StatusCode != 400 {
		t.Errorf("metric = %+v, want one blocked 400", recent)
	}
}

func TestJevAttemptsSecurityOnlyHighNoulBlocks(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"security":{"type":"noul","noul":0.99}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Security = true

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
	attempts, out := r.jevAttempts(req, rule,
		[]byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`), "auto")
	if out.Reason != "blocked" {
		t.Errorf("reason = %q, want blocked for a security-only high Noul answer", out.Reason)
	}
	if attempts != nil {
		t.Errorf("blocked decision produced attempts: %v", attemptIDs(attempts))
	}
	if calls != 1 {
		t.Errorf("decision calls = %d, want 1", calls)
	}
}

func TestJevAttemptsScores(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"opus","confidence":0.9},`+
		`"task_complexity":{"type":"score","score":5},"reasoning_required":{"type":"score","score":7},`+
		`"tool_complexity":{"type":"score","score":2}}}`, &calls)
	addJevServers(t, store, decision.URL)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
	_, out := r.jevAttempts(req, jevRule(decision.URL, 0.3, 1), []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`), "auto")
	if out.Scores != "task 5, reasoning 7, tools 2" {
		t.Errorf("scores = %q", out.Scores)
	}
}

func TestJevAttemptsCache(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"model":"laya","answers":{"model":{"type":"choice","choice":"opus","confidence":0.9}},`+
		`"usage":{"input_tokens":12,"output_tokens":1}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.CacheTTL = 60

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"same text"}]}`)
	for i := 0; i < 2; i++ {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
		attempts, out := r.jevAttempts(req, rule, body, "auto")
		if len(attempts) != 4 || attempts[0].server.ID != "s2" {
			t.Fatalf("run %d: attempts = %v", i, attemptIDs(attempts))
		}
		if i == 1 && out.Reason != "cache" {
			t.Errorf("run %d: reason = %q, want cache", i, out.Reason)
		}
	}
	if calls != 1 {
		t.Errorf("decision calls = %d, want 1 (cache hit)", calls)
	}

	// A different request text is a different decision.
	other := []byte(`{"model":"auto","messages":[{"role":"user","content":"other text"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(other)))
	r.jevAttempts(req, rule, other, "auto")
	if calls != 2 {
		t.Errorf("decision calls = %d, want 2 (new text misses the cache)", calls)
	}
}

func TestJevAttemptsContextNoDowngrade(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"haiku","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)

	// ~22k estimated context tokens (> the 20k cache-rebuild bound) blocks the
	// downgrade from the default tier.
	big := strings.Repeat("x", 90000)
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"` + big + `"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, jevRule(decision.URL, 0.3, 1), body, "auto")
	if out.Reason != "context-no-downgrade" {
		t.Errorf("reason = %q, want context-no-downgrade", out.Reason)
	}
	if len(attempts) == 0 || attempts[0].server.ID != "s1" {
		t.Errorf("attempts = %v, want the default tier first", attemptIDs(attempts))
	}
}

func TestJevAttemptsImages(t *testing.T) {
	var gotImages []any
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		b, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(b, &body)
		gotImages, _ = body["images"].([]any)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"opus","confidence":0.9}}}`))
	}))
	t.Cleanup(decision.Close)
	r, store, _ := jevTestRouter(t)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Images = true

	// OpenAI image_url (data URL kept, http URL skipped) + Anthropic base64 source.
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is in these images?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}},` +
		`{"type":"image_url","image_url":{"url":"https://x/y.png"}},` +
		`{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"BBB"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	if _, out := r.jevAttempts(req, rule, body, "auto"); out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	want := []string{"data:image/png;base64,AAA", "data:image/jpeg;base64,BBB"}
	if len(gotImages) != len(want) {
		t.Fatalf("decision images = %v, want %v", gotImages, want)
	}
	for i, v := range want {
		if gotImages[i] != v {
			t.Errorf("image %d = %v, want %v", i, gotImages[i], v)
		}
	}

	// Off by default: the same body sends no images.
	gotImages = nil
	rule.Jev.Images = false
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	r.jevAttempts(req, rule, body, "auto")
	if len(gotImages) != 0 {
		t.Errorf("images = %v with Images off, want none", gotImages)
	}
}

func TestJevRequestImagesCap(t *testing.T) {
	var parts []string
	for i := 0; i < 10; i++ {
		parts = append(parts, fmt.Sprintf(`{"type":"image_url","image_url":{"url":"data:image/png;base64,%d"}}`, i))
	}
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` + strings.Join(parts, ",") + `]}]}`)
	imgs := jevRequestImages(body)
	if len(imgs) != jevMaxImages {
		t.Errorf("images = %d, want the cap %d", len(imgs), jevMaxImages)
	}
}

func TestJevRequestImagesResponsesInput(t *testing.T) {
	body := []byte(`{"model":"auto","input":[{"type":"message","role":"user","content":[` +
		`{"type":"input_text","text":"look"},` +
		`{"type":"input_image","image_url":"data:image/png;base64,AAA="}` +
		`]}]}`)
	imgs := jevRequestImages(body)
	if len(imgs) != 1 || imgs[0] != "data:image/png;base64,AAA=" {
		t.Errorf("images = %v, want the data URL from input", imgs)
	}
}

func TestJevAttemptsImageOnlyDecides(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Images = true

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" || calls != 1 {
		t.Fatalf("reason = %q calls = %d, want a real decision for an image-only request", out.Reason, calls)
	}
	if len(attempts) == 0 || attempts[0].server.ID != "s1" {
		t.Errorf("attempts = %v, want the chosen candidate first", attemptIDs(attempts))
	}
}

func TestJevAttemptsVisionFilter(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Images = true
	rule.Jev.Candidates[0].Vision = new(false) // haiku is blind
	rule.Jev.Candidates[1].Vision = new(true)  // sonnet sees images

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is in this image?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	if got := strings.Join(attemptIDs(attempts), ","); got != "s1,s2,s3" {
		t.Errorf("attempts = %v, want the blind candidate dropped", attemptIDs(attempts))
	}
}

func TestJevVisionFilterFailOpen(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Images = true
	for i := range rule.Jev.Candidates {
		rule.Jev.Candidates[i].Vision = new(false)
	}

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	if len(attempts) != 4 || attempts[0].server.ID != "s1" {
		t.Errorf("attempts = %v, want the full pool when no vision candidate survives", attemptIDs(attempts))
	}
}

func TestJevVisionFilterNoImages(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"haiku","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 1)
	rule.Jev.Candidates[0].Vision = new(false)

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"hi"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	if got := strings.Join(attemptIDs(attempts), ","); got != "s0,s1,s2,s3" {
		t.Errorf("attempts = %v, want the blind candidate kept for a text-only request", attemptIDs(attempts))
	}
}

func TestJevAttemptsVisionAuto(t *testing.T) {
	caps := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(`{"data":[` +
			`{"id":"haiku","architecture":{"input_modalities":["text","image"]}},` +
			`{"id":"sonnet","architecture":{"input_modalities":["text"]}}` +
			`]}`))
	}))
	t.Cleanup(caps.Close)

	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"haiku","confidence":0.9}}}`, &calls)
	for _, id := range []string{"s0", "s1"} {
		if err := store.AddServer(&domain.Server{ID: id, Name: id, URL: caps.URL,
			APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
			t.Fatalf("AddServer %s: %v", id, err)
		}
	}
	if err := store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer decision: %v", err)
	}

	rule := jevRule(decision.URL, 0.3, 0)
	rule.Jev.Images = true
	rule.Jev.Candidates = []domain.JevCandidate{
		{ServerID: "s0", TargetModel: "haiku", Tier: 0},
		{ServerID: "s1", TargetModel: "sonnet", Tier: 1},
	}

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is in this image?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	if got := strings.Join(attemptIDs(attempts), ","); got != "s0" {
		t.Errorf("attempts = %v, want the auto-detected blind candidate dropped", attemptIDs(attempts))
	}
}

func TestJevVisionAutoUnknownFailOpen(t *testing.T) {
	caps := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		// No modality fields: the backend does not report capabilities.
		_, _ = w.Write([]byte(`{"data":[{"id":"haiku"},{"id":"sonnet"}]}`))
	}))
	t.Cleanup(caps.Close)

	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"haiku","confidence":0.9}}}`, &calls)
	for _, id := range []string{"s0", "s1"} {
		if err := store.AddServer(&domain.Server{ID: id, Name: id, URL: caps.URL,
			APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
			t.Fatalf("AddServer %s: %v", id, err)
		}
	}
	if err := store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decision.URL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer decision: %v", err)
	}

	rule := jevRule(decision.URL, 0.3, 0)
	rule.Jev.Images = true
	rule.Jev.Candidates = []domain.JevCandidate{
		{ServerID: "s0", TargetModel: "haiku", Tier: 0},
		{ServerID: "s1", TargetModel: "sonnet", Tier: 1},
	}

	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is in this image?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}` +
		`]}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")

	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	if got := strings.Join(attemptIDs(attempts), ","); got != "s0,s1" {
		t.Errorf("attempts = %v, want the full pool when capabilities are unknown", attemptIDs(attempts))
	}
}

func TestJevAttemptsCountTokensSkipsDecision(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"opus","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"hi"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, jevRule(decision.URL, 0.3, 1), body, "auto")
	if out.Reason != "off" || calls != 0 {
		t.Errorf("reason = %q calls = %d, want off with no decision call", out.Reason, calls)
	}
	if len(attempts) == 0 || attempts[0].server.ID != "s1" {
		t.Errorf("attempts = %v, want the default tier first", attemptIDs(attempts))
	}

	// A tool_result-only last turn (agent loop) is an auxiliary call too.
	body = []byte(`{"model":"auto","messages":[{"role":"user","content":[{"type":"tool_result","content":"output"}]}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(body)))
	_, out = r.jevAttempts(req, jevRule(decision.URL, 0.3, 1), body, "auto")
	if out.Reason != "off" || calls != 0 {
		t.Errorf("tool_result turn: reason = %q calls = %d, want off with no decision call", out.Reason, calls)
	}
}

func TestJevAttemptsSticky(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	calls := 0
	decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"opus","confidence":0.9}}}`, &calls)
	addJevServers(t, store, decision.URL)
	rule := jevRule(decision.URL, 0.3, 0) // default tier 0 = s0/haiku

	// A user turn with text gets a decision. The router pins the candidate
	// that served it after a successful attempt; seed that result here because
	// this test calls the decision planner directly.
	body := []byte(`{"model":"auto","prompt_cache_key":"sess-1","messages":[{"role":"user","content":"design a migration"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(string(body)))
	attempts, out := r.jevAttempts(req, rule, body, "auto")
	if out.Reason != "jev" || calls != 1 || len(attempts) == 0 || attempts[0].server.ID != "s2" {
		t.Fatalf("user turn: reason = %q calls = %d first = %v, want jev s2 with one call", out.Reason, calls, attemptIDs(attempts))
	}
	r.jevStickyPut("auto\x00"+conversationKey(req, body), "opus")

	// A tool-continuation turn of the same conversation reuses the decision:
	// no decision call, the pinned candidate first.
	body = []byte(`{"model":"auto","prompt_cache_key":"sess-1","messages":[{"role":"user","content":[{"type":"tool_result","content":"ok"}]}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(string(body)))
	attempts, out = r.jevAttempts(req, rule, body, "auto")
	if out.Reason != "sticky" || out.Choice != "opus" || calls != 1 {
		t.Errorf("tool turn: reason = %q choice = %q calls = %d, want sticky opus with no call", out.Reason, out.Choice, calls)
	}
	if len(attempts) == 0 || attempts[0].server.ID != "s2" {
		t.Errorf("attempts = %v, want the pinned server first", attemptIDs(attempts))
	}

	// The Anthropic metadata.user_id session_id keys the same way.
	body = []byte(`{"model":"auto","metadata":{"user_id":"{\"session_id\":\"s-9\"}"},"messages":[{"role":"user","content":"write a regex"}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(body)))
	if _, out = r.jevAttempts(req, rule, body, "auto"); out.Reason != "jev" || calls != 2 {
		t.Fatalf("metadata user turn: reason = %q calls = %d, want jev with a call", out.Reason, calls)
	}
	r.jevStickyPut("auto\x00"+conversationKey(req, body), "opus")
	body = []byte(`{"model":"auto","metadata":{"user_id":"{\"session_id\":\"s-9\"}"},"messages":[{"role":"user","content":[{"type":"tool_result","content":"ok"}]}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(body)))
	if _, out = r.jevAttempts(req, rule, body, "auto"); out.Reason != "sticky" || calls != 2 {
		t.Errorf("metadata tool turn: reason = %q calls = %d, want sticky with no call", out.Reason, calls)
	}

	// A conversation without the pinned key falls back to the default tier.
	body = []byte(`{"model":"auto","messages":[{"role":"user","content":[{"type":"tool_result","content":"ok"}]}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(body)))
	attempts, out = r.jevAttempts(req, rule, body, "auto")
	if out.Reason != "off" || calls != 2 || attempts[0].server.ID != "s0" {
		t.Errorf("keyless tool turn: reason = %q calls = %d first = %v, want off on the default tier", out.Reason, calls, attemptIDs(attempts))
	}

	// The explicit header bypass beats the pin.
	body = []byte(`{"model":"auto","prompt_cache_key":"sess-1","messages":[{"role":"user","content":[{"type":"tool_result","content":"ok"}]}]}`)
	req = httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(string(body)))
	req.Header.Set("X-Router-Jev", "off")
	if _, out = r.jevAttempts(req, rule, body, "auto"); out.Reason != "off" {
		t.Errorf("header off: reason = %q, want off", out.Reason)
	}
}

func TestJevAttemptsWithoutUsableDecisionPreservesPin(t *testing.T) {
	for _, tt := range []struct {
		name       string
		off        bool
		wantReason string
	}{
		{name: "explicit bypass", off: true, wantReason: "off"},
		{name: "decision unavailable", wantReason: "unavailable"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, store, _ := jevTestRouter(t)
			calls := 0
			decision := jevDecision(t, `{"answers":{"model":{"type":"choice","choice":"opus","confidence":0.9}}}`, &calls)
			addJevServers(t, store, decision.URL)
			if !tt.off {
				decision.Close()
			}
			rule := jevRule(decision.URL, 0.3, 0)
			body := []byte(`{"model":"auto","prompt_cache_key":"sess-pin","messages":[{"role":"user","content":"hello"}]}`)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
			key := "auto\x00" + conversationKey(req, body)
			r.jevStickyPut(key, "opus")
			if tt.off {
				req.Header.Set("X-Router-Jev", "off")
			}

			_, out := r.jevAttempts(req, rule, body, "auto")
			if out.Reason != tt.wantReason {
				t.Fatalf("reason = %q, want %q", out.Reason, tt.wantReason)
			}
			if got := r.jevStickyGet(key); got != "opus" {
				t.Errorf("sticky pin = %q, want previous opus", got)
			}
		})
	}
}

func TestHandleJevPinsCandidateThatServed(t *testing.T) {
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"haiku","confidence":0.9}}}`))
	}))
	defer decision.Close()
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"dead"}`))
	}))
	defer primary.Close()
	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"sonnet","choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer backup.Close()

	r, store, _ := jevTestRouter(t)
	for _, srv := range []*domain.Server{
		{ID: "decision", Name: "decision", URL: decision.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "s0", Name: "s0", URL: primary.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "s1", Name: "s1", URL: backup.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(srv); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	rule := &domain.RoutingRule{
		IncomingModels: []string{"auto"},
		Router:         domain.RouterJev,
		Enabled:        true,
		NumRetries:     -1,
		Jev: &domain.JevRouter{
			ServerID:    "decision",
			Model:       "laya",
			DefaultTier: 0,
			Candidates: []domain.JevCandidate{
				{ServerID: "s0", TargetModel: "haiku", Tier: 0},
				{ServerID: "s1", TargetModel: "sonnet", Tier: 1},
			},
		},
	}
	if err := store.AddRule(rule); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	body := []byte(`{"model":"auto","prompt_cache_key":"sess-fallback","messages":[{"role":"user","content":"hello"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	req.Header.Set("X-Router-Retries", "0")
	key := "auto\x00" + conversationKey(req, body)
	w := httptest.NewRecorder()
	r.Handle(w, req)
	if w.Result().StatusCode != http.StatusOK {
		t.Fatalf("status = %d: %s", w.Result().StatusCode, w.Body.String())
	}
	if got := r.jevStickyGet(key); got != "sonnet" {
		t.Errorf("sticky pin = %q, want the candidate that served (sonnet)", got)
	}
}

func TestJevInheritedTargetAcrossPoolAndListing(t *testing.T) {
	var decisionBody map[string]any
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &decisionBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"sonnet","confidence":0.9}}}`))
	}))
	defer decision.Close()
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"voice","task":"tts"},{"id":"sonnet"}]}`))
	}))
	defer backend.Close()

	r, store, _ := jevTestRouter(t)
	for _, srv := range []*domain.Server{
		{ID: "decision", Name: "decision", URL: decision.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "s0", Name: "s0", URL: backend.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "s1", Name: "s1", URL: backend.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	} {
		if err := store.AddServer(srv); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	rule := jevRule(decision.URL, 0.3, 0)
	rule.TargetModel = "voice"
	rule.Jev.Candidates = []domain.JevCandidate{
		{ServerID: "s0", Tier: 0},
		{ServerID: "s1", TargetModel: "sonnet", Tier: 1},
	}
	if err := store.AddRule(rule); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(string(body)))
	_, out := r.jevAttempts(req, rule, body, "auto")
	if out.Reason != "jev" {
		t.Fatalf("reason = %q, want jev", out.Reason)
	}
	state, _ := decisionBody["state"].(map[string]any)
	env, _ := state["environment"].(map[string]any)
	models, _ := env["available_models"].([]any)
	if len(models) != 1 || models[0] != "sonnet" {
		t.Errorf("decision pool = %v, want only the text candidate sonnet", models)
	}

	lw := httptest.NewRecorder()
	r.listModels(lw, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var listing struct {
		Data []struct {
			Models []string `json:"models"`
		} `json:"data"`
	}
	if err := json.NewDecoder(lw.Body).Decode(&listing); err != nil {
		t.Fatalf("decode models listing: %v", err)
	}
	if len(listing.Data) != 1 {
		t.Fatalf("listing data = %+v, want one rule", listing.Data)
	}
	foundVoice := false
	for _, model := range listing.Data[0].Models {
		if model == "voice" {
			foundVoice = true
		}
	}
	if !foundVoice {
		t.Errorf("listing pool = %v, want inherited target voice", listing.Data[0].Models)
	}
}

func TestJevSessionKey(t *testing.T) {
	cases := []struct{ body, want string }{
		{`{"prompt_cache_key":"pk","user":"u"}`, "pk"},
		{`{"user":"u1"}`, "u1"},
		{`{"user":{"id":"u2","email":"a@b"},"messages":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`, "u2"},
		{`{"safety_identifier":"s1"}`, "s1"},
		{`{"metadata":{"user_id":"{\"session_id\":\"abc\"}"}}`, "abc"},
		{`{"messages":[{"role":"user","content":"hi"}]}`, ""}, // hash — just non-empty below
		{`{"model":"auto"}`, ""},
	}
	for _, c := range cases {
		got := jevSessionKey([]byte(c.body))
		if c.want == "" && strings.Contains(c.body, "hi") {
			if got == "" {
				t.Errorf("first-turn fallback: key = %q, want a hash", got)
			}
			continue
		}
		if got != c.want {
			t.Errorf("key(%s) = %q, want %q", c.body, got, c.want)
		}
	}
}

func TestJevRequestTextResponsesBlocks(t *testing.T) {
	// Open WebUI on the Responses API: items with role + input_text blocks.
	body := []byte(`{"model":"auto","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"what is the capital of France"}]},{"type":"function_call","name":"search"},{"type":"function_call_output","call_id":"c1","output":"..."}]}`)
	text, _ := jevRequestText(body)
	if text != "what is the capital of France" {
		t.Errorf("text = %q, want the user turn's input_text", text)
	}
}

func TestJevRequestImagesResponsesInputImage(t *testing.T) {
	// Responses API: input_image with a bare string image_url.
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":"data:image/png;base64,AAA="}]}]}`)
	imgs := jevRequestImages(body)
	if len(imgs) != 1 || imgs[0] != "data:image/png;base64,AAA=" {
		t.Errorf("images = %v, want the data URL", imgs)
	}
}

func TestListModelsJevPoolContext(t *testing.T) {
	r, store, _ := jevTestRouter(t)
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"auto"}, Router: domain.RouterJev, Enabled: true,
		Jev: &domain.JevRouter{ServerID: "decision", Candidates: []domain.JevCandidate{
			{ServerID: "a", TargetModel: "big", ContextWindow: 128000},
			{ServerID: "b", TargetModel: "small", ContextWindow: 32000},
			{ServerID: "c", TargetModel: "unknown"},
		}},
	})
	w := httptest.NewRecorder()
	r.listModels(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))

	var resp struct {
		Data []struct {
			ID            string `json:"id"`
			ContextWindow int    `json:"context_window"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v (%s)", err, w.Body.String())
	}
	if len(resp.Data) != 1 || resp.Data[0].ContextWindow != 32000 {
		t.Errorf("models = %+v, want context_window = pool minimum 32000", resp.Data)
	}
}

func TestJevCandidateIDs(t *testing.T) {
	pool := []domain.JevCandidate{
		{ServerID: "a", TargetModel: "sonnet"},
		{ServerID: "b", TargetModel: "sonnet"},
		{ServerID: "c"},
	}
	got := jevCandidateIDs(pool)
	want := []string{"sonnet", "sonnet@b", "c"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("ids = %v, want %v", got, want)
	}
}

// jevTestRouter is newTestRouter with a writable config file, so AddServer
// persists instead of failing on the shared /nonexistent path.
func jevTestRouter(t *testing.T) (*Router, *config.Store, *metrics.Store) {
	t.Helper()
	store, err := config.NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	ms := metrics.New(100)
	// A real cache, not nil: these tests exercise the vision/audio candidate
	// filters, which read the backend's own /v1/models probe. nil is nil-safe
	// (it fails open), so a nil cache would silently keep every candidate.
	return New(store, ms, nil, nil, nil, nil, config.NewCapabilitiesCache()), store, ms
}

func addJevServers(t *testing.T, store *config.Store, decisionURL string) {
	t.Helper()
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
	}))
	t.Cleanup(backend.Close)
	for _, id := range []string{"s0", "s1", "s2", "s3"} {
		if err := store.AddServer(&domain.Server{ID: id, Name: id, URL: backend.URL,
			APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddServer(&domain.Server{ID: "decision", Name: "decision", URL: decisionURL,
		APITypes: []domain.APIType{domain.APITypeOpenAI}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
}

func attemptIDs(attempts []serverAttempt) []string {
	ids := make([]string, len(attempts))
	for i, a := range attempts {
		ids[i] = a.server.ID
	}
	return ids
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// A jev pool may mix dialects: the candidate's own `convert` plans it, so one pool
// can span an Anthropic-only and an OpenAI-only backend for one Anthropic client.
// The candidate declares no protocols and carries the explicit edge, which is what
// pins JevCandidate.Convert being read by `jevAttempts`.
func TestHandleJevCandidateConverts(t *testing.T) {
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"big","confidence":0.9}},` +
			`"usage":{"input_tokens":5,"output_tokens":1}}`))
	}))
	defer decision.Close()
	var gotPath string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if answerProbe(w, r) {
			return
		}
		gotPath = r.URL.Path
		_, _ = w.Write([]byte(`{"id":"c","model":"big","choices":[{"index":0,` +
			`"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer backend.Close()

	r, store, _, _ := newTestRouter(t)
	servers := []*domain.Server{
		{ID: "d", Name: "d", URL: decision.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "b", Name: "b", URL: backend.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
	}
	for _, srv := range servers {
		if err := store.AddServer(srv); err != nil {
			t.Fatalf("AddServer %s: %v", srv.ID, err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"claude"}, Enabled: true,
		Router: domain.RouterJev, Jev: &domain.JevRouter{ServerID: "d", DefaultTier: 0,
			Candidates: []domain.JevCandidate{{ServerID: "b", TargetModel: "big", Tier: 0,
				Convert: "messages>chat"}}}}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"claude","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if w.Result().StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", w.Result().StatusCode, w.Body.String())
	}
	if gotPath != "/v1/chat/completions" {
		t.Fatalf("jev candidate path = %q, want the converted endpoint", gotPath)
	}
}

// A refusal is per attempt, so a pool may contain a candidate that cannot serve
// the client's dialect at all: it is skipped without being contacted, and the next
// tier answers. (With `convert: off` the same candidate is passed through and
// rides its own 404 to the client — off is today's behavior, not a refusal.)
func TestHandleJevCandidateRefusalFallsToNextTier(t *testing.T) {
	decision := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"model":{"type":"choice","choice":"weak","confidence":0.9}},` +
			`"usage":{"input_tokens":5,"output_tokens":1}}`))
	}))
	defer decision.Close()
	var weakHits, strongHits int
	// The jev pool probes each candidate's /v1/models (capabilities cache): a
	// capability probe is not a routed request, only a generation counts.
	weak := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			weakHits++
		}
		http.Error(w, "nope", http.StatusNotFound)
	}))
	defer weak.Close()
	strong := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			strongHits++
		}
		_, _ = w.Write([]byte(`{"type":"message","role":"assistant","content":[],"model":"strong"}`))
	}))
	defer strong.Close()

	r, store, _, _ := newTestRouter(t)
	for _, srv := range []*domain.Server{
		{ID: "d", Name: "d", URL: decision.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}},
		{ID: "weak", Name: "weak", URL: weak.URL,
			APITypes:  []domain.APIType{domain.APITypeOpenAI},
			Protocols: []domain.ServerProtocol{{Path: "/v1/responses"}}},
		{ID: "strong", Name: "strong", URL: strong.URL,
			APITypes: []domain.APIType{domain.APITypeAnthropic}},
	} {
		if err := store.AddServer(srv); err != nil {
			t.Fatalf("AddServer %s: %v", srv.ID, err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{IncomingModels: []string{"claude"}, Enabled: true,
		Router: domain.RouterJev, Jev: &domain.JevRouter{ServerID: "d", DefaultTier: 0,
			Candidates: []domain.JevCandidate{
				{ServerID: "weak", TargetModel: "weak", Tier: 0},
				{ServerID: "strong", TargetModel: "strong", Tier: 1},
			}}}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"claude","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`))
	w := httptest.NewRecorder()
	r.Handle(w, req)

	if w.Result().StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", w.Result().StatusCode, w.Body.String())
	}
	if weakHits != 0 {
		t.Fatalf("the refusing candidate got %d requests, want 0", weakHits)
	}
	if strongHits != 1 {
		t.Fatalf("the next tier must serve the request, strongHits=%d", strongHits)
	}
}

// The decision cache and the tier pin sweep at their cap, and a busy box has
// every entry live there too: an hour of agent traffic past 4096 keys is a map
// that never stops growing.
func TestJevStoresAreCapped(t *testing.T) {
	r, _, _, _ := newTestRouter(t)
	for i := range jevCacheSweepAt + 50 {
		key := hashKey("c", strconv.Itoa(i))
		r.jevCachePut(key, jevOutcome{Choice: "m"}, time.Hour)
		r.jevStickyPut(key, "m")
	}
	if len(r.jevCache) > jevCacheSweepAt {
		t.Errorf("jevCache = %d entries, want at most %d", len(r.jevCache), jevCacheSweepAt)
	}
	if len(r.jevSticky) > jevCacheSweepAt {
		t.Errorf("jevSticky = %d entries, want at most %d", len(r.jevSticky), jevCacheSweepAt)
	}
}
