package admin

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
	"llm-api-router/pkg/log"
	"llm-api-router/trace"
)

func newTestHandler(t *testing.T) (*Handler, *config.Store, *trace.Store) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	ms := metrics.New(100)
	ts := trace.New(100, domain.TraceSettings{})
	return NewHandler(store, ms, nil, ts), store, ts
}

func TestListServersEmpty(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	var servers []domain.Server
	if err := json.NewDecoder(w.Body).Decode(&servers); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(servers) != 0 {
		t.Errorf("got %d servers, want 0", len(servers))
	}
}

func TestAddServer(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`{"id":"s1","name":"Test","url":"http://localhost:8080","api_types":["openai"]}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusCreated {
		t.Errorf("got status %d, want 201", w.Code)
	}

	var srv domain.Server
	if err := json.NewDecoder(w.Body).Decode(&srv); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if srv.ID != "s1" {
		t.Errorf("got id %q, want %q", srv.ID, "s1")
	}
}

func TestAddServerStartsHealthy(t *testing.T) {
	h, store, _ := newTestHandler(t)
	health := config.NewHealthTracker(store, time.Hour, nil)
	h.health = health

	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers",
		strings.NewReader(`{"id":"s1","name":"Test","url":"http://localhost:8080"}`))
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Fatalf("got status %d, want 201", w.Code)
	}
	if !health.IsHealthy("s1") {
		t.Error("a server added through the admin API must start healthy")
	}
}

func TestAddServerDuplicate(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})

	body := strings.NewReader(`{"id":"s1","url":"http://other"}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusConflict {
		t.Errorf("got status %d, want 409", w.Code)
	}
}

func TestAddServerMissingID(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`{"url":"http://localhost"}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestAddServerInvalidJSON(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`not json`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestUpdateServer(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", Name: "Old", URL: "http://old.com"})

	body := strings.NewReader(`{"name":"New","url":"http://new.com","api_types":["openai"]}`)
	req := httptest.NewRequest(http.MethodPut, "/admin/api/servers/s1", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	srv, _ := store.GetServer("s1")
	if srv.Name != "New" {
		t.Errorf("got name %q, want %q", srv.Name, "New")
	}
	if srv.URL != "http://new.com" {
		t.Errorf("got url %q, want %q", srv.URL, "http://new.com")
	}
}

func TestUpdateServerNotFound(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`{"name":"New","url":"http://new.com"}`)
	req := httptest.NewRequest(http.MethodPut, "/admin/api/servers/nonexistent", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestDeleteServer(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://test.com"})

	req := httptest.NewRequest(http.MethodDelete, "/admin/api/servers/s1", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	if _, ok := store.GetServer("s1"); ok {
		t.Error("server should be deleted")
	}
}

func TestDeleteServerNotFound(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodDelete, "/admin/api/servers/nonexistent", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestListRulesEmpty(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/rules", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	var rules []domain.RoutingRule
	if err := json.NewDecoder(w.Body).Decode(&rules); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(rules) != 0 {
		t.Errorf("got %d rules, want 0", len(rules))
	}
}

func TestAddRule(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})

	body := strings.NewReader(`{"incoming_models":["gpt-4"],"target_model":"gpt-4","server_id":"s1","enabled":true}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/rules", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusCreated {
		t.Errorf("got status %d, want 201", w.Code)
	}

	cfg := store.GetConfig()
	if len(cfg.Profiles[0].Rules) != 1 {
		t.Errorf("got %d rules, want 1", len(cfg.Profiles[0].Rules))
	}
}

func TestAddRuleInvalidJSON(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`not json`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/rules", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestUpdateRule(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"old-model"},
		TargetModel:    "old-model",
		ServerID:       "s1",
		Enabled:        true,
	})

	body := strings.NewReader(`{"incoming_models":["new-model"],"target_model":"new-model","server_id":"s1","enabled":true}`)
	req := httptest.NewRequest(http.MethodPut, "/admin/api/rules/0", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	rule, ok := store.GetRuleByModel("new-model")
	if !ok {
		t.Fatal("updated rule not found")
	}
	if !rule.Enabled {
		t.Error("rule should be enabled")
	}
}

func TestUpdateRuleInvalidIndex(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`{"incoming_models":["m1"],"server_id":"s1"}`)
	req := httptest.NewRequest(http.MethodPut, "/admin/api/rules/abc", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestUpdateRuleOutOfRange(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`{"incoming_models":["m1"],"server_id":"s1"}`)
	req := httptest.NewRequest(http.MethodPut, "/admin/api/rules/99", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestDeleteRule(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"m1"},
		ServerID:       "s1",
		Enabled:        true,
	})

	req := httptest.NewRequest(http.MethodDelete, "/admin/api/rules/0", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	if len(store.GetConfig().Profiles[0].Rules) != 0 {
		t.Error("rule should be deleted")
	}
}

func TestDeleteRuleOutOfRange(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodDelete, "/admin/api/rules/99", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestListProfiles(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s3", URL: "http://localhost"})
	if _, err := store.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/admin/api/profiles", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("got status %d, want 200", w.Code)
	}
	var resp struct {
		Profiles        []domain.RuleProfile `json:"profiles"`
		ActiveProfileID string               `json:"active_profile_id"`
	}
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(resp.Profiles) != 2 {
		t.Errorf("got %d profiles, want 2", len(resp.Profiles))
	}
	if resp.ActiveProfileID != "default" {
		t.Errorf("active_profile_id = %q, want default", resp.ActiveProfileID)
	}
}

func TestAddProfile(t *testing.T) {
	h, store, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/profiles", strings.NewReader(`{"name":"prod","copy_from_active":false}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusCreated {
		t.Fatalf("got status %d, want 201", w.Code)
	}
	if len(store.GetProfiles()) != 2 {
		t.Errorf("got %d profiles, want 2", len(store.GetProfiles()))
	}

	req2 := httptest.NewRequest(http.MethodPost, "/admin/api/profiles", strings.NewReader(`{"name":"prod"}`))
	req2.Header.Set("Content-Type", "application/json")
	w2 := httptest.NewRecorder()
	h.ServeHTTP(w2, req2)
	if w2.Code != http.StatusBadRequest {
		t.Errorf("duplicate profile got status %d, want 400", w2.Code)
	}
}

func TestRenameProfile(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s3", URL: "http://localhost"})
	if _, err := store.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}

	req := httptest.NewRequest(http.MethodPut, "/admin/api/profiles/prod", strings.NewReader(`{"name":"production"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("got status %d, want 200", w.Code)
	}

	req2 := httptest.NewRequest(http.MethodPut, "/admin/api/profiles/nope", strings.NewReader(`{"name":"x"}`))
	req2.Header.Set("Content-Type", "application/json")
	w2 := httptest.NewRecorder()
	h.ServeHTTP(w2, req2)
	if w2.Code != http.StatusNotFound {
		t.Errorf("unknown profile got status %d, want 404", w2.Code)
	}
}

func TestDeleteProfile(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s3", URL: "http://localhost"})
	if _, err := store.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}

	req := httptest.NewRequest(http.MethodDelete, "/admin/api/profiles/prod", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("got status %d, want 200", w.Code)
	}
	if len(store.GetProfiles()) != 1 {
		t.Errorf("got %d profiles, want 1", len(store.GetProfiles()))
	}

	req2 := httptest.NewRequest(http.MethodDelete, "/admin/api/profiles/default", nil)
	w2 := httptest.NewRecorder()
	h.ServeHTTP(w2, req2)
	if w2.Code != http.StatusBadRequest {
		t.Errorf("deleting last profile got status %d, want 400", w2.Code)
	}
}

func TestActivateProfile(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s3", URL: "http://localhost"})
	if _, err := store.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/admin/api/profiles/prod/activate", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("got status %d, want 200", w.Code)
	}
	if store.GetActiveProfileID() != "prod" {
		t.Errorf("active = %q, want prod", store.GetActiveProfileID())
	}

	req2 := httptest.NewRequest(http.MethodPost, "/admin/api/profiles/nope/activate", nil)
	w2 := httptest.NewRecorder()
	h.ServeHTTP(w2, req2)
	if w2.Code != http.StatusNotFound {
		t.Errorf("unknown profile got status %d, want 404", w2.Code)
	}
}

func TestRulesWithProfileID(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s3", URL: "http://localhost"})
	if _, err := store.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}
	_ = store.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})

	// POST /rules?profile_id=prod adds to prod, not the active profile.
	body := strings.NewReader(`{"incoming_models":["m2"],"server_id":"s2","enabled":true}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/rules?profile_id=prod", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Fatalf("got status %d, want 201", w.Code)
	}
	if got := len(store.GetActiveRules()); got != 1 {
		t.Errorf("active profile should have 1 rule, got %d", got)
	}

	// GET /rules?profile_id=prod lists prod's rules.
	req = httptest.NewRequest(http.MethodGet, "/admin/api/rules?profile_id=prod", nil)
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	var rules []domain.RoutingRule
	if err := json.NewDecoder(w.Body).Decode(&rules); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(rules) != 1 || rules[0].ServerID != "s2" {
		t.Fatalf("prod rules = %+v, want 1 rule on s2", rules)
	}

	// PUT /rules/0?profile_id=prod updates prod's rule.
	body = strings.NewReader(`{"incoming_models":["m2"],"server_id":"s3","enabled":false}`)
	req = httptest.NewRequest(http.MethodPut, "/admin/api/rules/0?profile_id=prod", body)
	req.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("PUT got status %d, want 200", w.Code)
	}
	prodRules, _ := store.GetRules("prod")
	if prodRules[0].ServerID != "s3" || prodRules[0].Enabled {
		t.Errorf("prod rule not updated: %+v", prodRules[0])
	}

	// DELETE /rules/0?profile_id=prod removes prod's rule.
	req = httptest.NewRequest(http.MethodDelete, "/admin/api/rules/0?profile_id=prod", nil)
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("DELETE got status %d, want 200", w.Code)
	}
	if prodRules, _ = store.GetRules("prod"); len(prodRules) != 0 {
		t.Errorf("prod should be empty, got %d rules", len(prodRules))
	}
	if got := len(store.GetActiveRules()); got != 1 {
		t.Errorf("active profile should be untouched, got %d rules", got)
	}

	// Unknown profile: 404 on GET and POST.
	req = httptest.NewRequest(http.MethodGet, "/admin/api/rules?profile_id=nope", nil)
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusNotFound {
		t.Errorf("GET unknown profile got status %d, want 404", w.Code)
	}
	req = httptest.NewRequest(http.MethodPost, "/admin/api/rules?profile_id=nope", strings.NewReader(`{"server_id":"s1"}`))
	req.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusNotFound {
		t.Errorf("POST unknown profile got status %d, want 404", w.Code)
	}
}

func TestGetConfig(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://test.com", APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"gpt-4"},
		TargetModel:    "gpt-4",
		ServerID:       "s1",
		Enabled:        true,
	})

	req := httptest.NewRequest(http.MethodGet, "/admin/api/config", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	var cfg domain.Config
	if err := json.NewDecoder(w.Body).Decode(&cfg); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(cfg.Servers) != 1 {
		t.Errorf("got %d servers, want 1", len(cfg.Servers))
	}
	if len(cfg.Profiles[0].Rules) != 1 {
		t.Errorf("got %d rules, want 1", len(cfg.Profiles[0].Rules))
	}
}

func TestReloadConfig(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/config/reload", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	var result map[string]string
	if err := json.NewDecoder(w.Body).Decode(&result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if result["status"] != "reloaded" {
		t.Errorf("got status %q, want %q", result["status"], "reloaded")
	}
}

func TestGetMetrics(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/metrics", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}
}

func TestGetRecentRequests(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/metrics/recent", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}
}

func TestResetMetrics(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/metrics/reset", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want 200", w.Code)
	}

	var result map[string]string
	if err := json.NewDecoder(w.Body).Decode(&result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if result["status"] != "reset" {
		t.Errorf("got status %q, want %q", result["status"], "reset")
	}
}

func TestNotFound(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/nonexistent", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestMethodNotAllowed(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers/s1", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestGetServerModelsNoServer(t *testing.T) {
	h, _, _ := newTestHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers/nonexistent/models", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusNotFound {
		t.Errorf("got status %d, want 404", w.Code)
	}
}

func TestTestServerInvalidJSON(t *testing.T) {
	h, _, _ := newTestHandler(t)
	body := strings.NewReader(`not json`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers/test", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestGetServerModelsInvalidURL(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{
		ID:   "s1",
		URL:  string([]byte{0x7f}),
		Name: "Bad",
	})

	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers/s1/models", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400", w.Code)
	}
}

func TestGetServerModelsRejectsOversizedBackendBody(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}` + strings.Repeat(" ", maxBackendModelsBytes)))
	}))
	defer backend.Close()

	h, store, _ := newTestHandler(t)
	if err := store.AddServer(&domain.Server{ID: "s1", URL: backend.URL}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers/s1/models", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadGateway {
		t.Errorf("got status %d, want 502 for an oversized backend response (%s)", w.Code, w.Body.String())
	}
}

func TestGetServerModelsAcceptsLargeBackendListing(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"chat"}]}` + strings.Repeat(" ", 2<<20)))
	}))
	defer backend.Close()

	h, store, _ := newTestHandler(t)
	if err := store.AddServer(&domain.Server{ID: "s1", URL: backend.URL}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers/s1/models", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 for a 2MB backend listing (%s)", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"id":"chat"`) {
		t.Errorf("body = %s, want the backend's listing", w.Body.String())
	}
}

func TestProbeClientDoesNotFollowCrossOriginRedirectWithCredentials(t *testing.T) {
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

	client, err := probeClient(&domain.Server{URL: backend.URL})
	if err != nil {
		t.Fatalf("probeClient: %v", err)
	}
	req, err := http.NewRequest(http.MethodGet, backend.URL+"/v1/models", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("x-api-key", "secret")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusFound {
		t.Errorf("status = %d, want the backend's 302", resp.StatusCode)
	}
	select {
	case h := <-redirected:
		t.Errorf("cross-origin redirect followed; x-api-key=%q", h.Get("x-api-key"))
	default:
	}
}

func TestTraceStartAndStop(t *testing.T) {
	h, _, ts := newTestHandler(t)

	req := httptest.NewRequest(http.MethodPost, "/admin/api/trace",
		strings.NewReader(`{"enabled":true,"seconds":0,"models":["gpt"],"servers":["s1"]}`))
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("start = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if !ts.Armed("gpt", "s1") {
		t.Fatal("the window must be armed after POST")
	}

	req = httptest.NewRequest(http.MethodGet, "/admin/api/trace", nil)
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	var state struct {
		Enabled   bool       `json:"enabled"`
		ExpiresAt *time.Time `json:"expires_at"`
		Models    []string   `json:"models"`
	}
	if err := json.NewDecoder(w.Body).Decode(&state); err != nil {
		t.Fatalf("decode state: %v", err)
	}
	if !state.Enabled || state.ExpiresAt != nil {
		t.Errorf("state = %+v, want enabled with no expiry (seconds=0)", state)
	}
	if len(state.Models) != 1 || state.Models[0] != "gpt" {
		t.Errorf("models = %v, want [gpt]", state.Models)
	}

	req = httptest.NewRequest(http.MethodPost, "/admin/api/trace", strings.NewReader(`{"enabled":false}`))
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if ts.Armed("gpt", "s1") {
		t.Error("enabled=false must disarm the window")
	}
}

func TestTraceListIsCompactAndGetByIDIsFull(t *testing.T) {
	h, _, ts := newTestHandler(t)
	ts.Add(trace.Entry{ID: "abc123", Model: "gpt", Class: "chat",
		Request: `{"model":"gpt"}`, Response: "data: {}\n\n",
		Digest: trace.Digest{Text: "hello", Events: map[string]int{"data": 1}}})

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/admin/api/trace", nil))
	var list struct {
		Entries []trace.Entry `json:"entries"`
	}
	if err := json.NewDecoder(w.Body).Decode(&list); err != nil {
		t.Fatalf("decode list: %v", err)
	}
	if len(list.Entries) != 1 {
		t.Fatalf("entries = %d, want 1", len(list.Entries))
	}
	if list.Entries[0].Request != "" || list.Entries[0].Response != "" || list.Entries[0].Digest.Text != "" {
		t.Error("the list must stay compact: bodies and the digest text are fetched by id")
	}
	if list.Entries[0].Digest.Events["data"] != 1 {
		t.Error("the event histogram is cheap and must stay in the list")
	}

	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/admin/api/trace?id=abc123", nil))
	var full trace.Entry
	if err := json.NewDecoder(w.Body).Decode(&full); err != nil {
		t.Fatalf("decode entry: %v", err)
	}
	if full.Request == "" || full.Response == "" || full.Digest.Text != "hello" {
		t.Errorf("full entry = %+v, want the bodies and the digest", full)
	}

	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/admin/api/trace?id=nope", nil))
	if w.Code != http.StatusNotFound {
		t.Errorf("unknown id = %d, want 404", w.Code)
	}
}

func TestTraceResetKeepsWindow(t *testing.T) {
	h, _, ts := newTestHandler(t)
	ts.Start(0, nil, nil)
	ts.Add(trace.Entry{ID: "a"})

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/admin/api/trace/reset", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("reset = %d, want 200", w.Code)
	}
	if ts.Len() != 0 {
		t.Error("reset must clear the ring")
	}
	if !ts.Armed("m", "s") {
		t.Error("clearing the ring must not switch collection off")
	}
}

// A server sitting in its cooldown is invisible in the GUI: the router skips it,
// the operator sees "healthy" and finds nothing. The listing carries the cooldown
// with the reason that triggered it, so a bad api_key reads as a key problem.
func TestListServersReportsCooldown(t *testing.T) {
	h, store, _ := newTestHandler(t)
	if err := store.AddServer(&domain.Server{ID: "s1", Name: "n", URL: "http://x"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	rl := config.NewRateLimiter(5, 60*time.Second, 5*time.Minute)
	h.SetRateLimiter(rl)
	rl.RecordFailure("s1", http.StatusTooManyRequests, 30*time.Second)

	req := httptest.NewRequest(http.MethodGet, "/admin/api/servers", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	var servers []map[string]any
	if err := json.NewDecoder(w.Body).Decode(&servers); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(servers) != 1 {
		t.Fatalf("got %d servers, want 1", len(servers))
	}
	if got := servers[0]["cooldown_seconds"]; got != float64(30) {
		t.Errorf("cooldown_seconds = %v, want 30", got)
	}
	if got, _ := servers[0]["cooldown_reason"].(string); got != "status Too Many Requests" {
		t.Errorf("cooldown_reason = %q, want the triggering status", got)
	}
}

// A rule naming a server that does not exist answers 500 for every request on
// its models, so the admin API refuses it the way it refuses a bad body.
func TestAddRuleRejectsUnknownServer(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})

	body := strings.NewReader(`{"incoming_models":["gpt-4"],"target_model":"gpt-4","server_id":"s1","fallbacks":[{"server_id":"ghost"}],"enabled":true}`)
	req := httptest.NewRequest(http.MethodPost, "/admin/api/rules", body)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Fatalf("got status %d, want 400: %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), "ghost") {
		t.Errorf("body = %s, want it to name the missing server", w.Body.String())
	}
}

// A rule the router can not serve is a per-request 500 on its models, far from
// the click that created it, so the write path refuses the shapes the router
// has no answer for: no incoming model, no primary, a jev rule whose router,
// decision server, or candidate pool is missing.
func TestAddRuleRejectsUnroutableShape(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddServer(&domain.Server{ID: "s2", URL: "http://localhost"})

	cases := []struct {
		name string
		body string
		want string
	}{
		{"no models", `{"incoming_models":[],"server_id":"s1","enabled":true}`, "incoming model"},
		{"no primary", `{"incoming_models":["gpt-4"],"server_id":"","enabled":true}`, "primary server"},
		{"jev without its router", `{"incoming_models":["gpt-4"],"router":"jev","enabled":true}`, "jev"},
		{"jev without a decision server",
			`{"incoming_models":["gpt-4"],"router":"jev","jev":{"candidates":[{"server_id":"s1"}]},"enabled":true}`,
			"decision server"},
		{"jev with an empty pool",
			`{"incoming_models":["gpt-4"],"router":"jev","jev":{"server_id":"s2","candidates":[]},"enabled":true}`,
			"candidate"},
		{"jev with every candidate disabled",
			`{"incoming_models":["gpt-4"],"router":"jev","jev":{"server_id":"s2","candidates":[{"server_id":"s1","enabled":false}]},"enabled":true}`,
			"candidate"},
		// A balance value the router does not know is otherwise invisible: the
		// rule loads, the field is read by nobody, and the pool silently routes as
		// a failover chain.
		{"unknown balance mode",
			`{"incoming_models":["gpt-4"],"server_id":"s1","balance":"round_robin","enabled":true}`,
			"balance"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/admin/api/rules", strings.NewReader(tc.body))
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			h.ServeHTTP(w, req)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("got status %d, want 400: %s", w.Code, w.Body.String())
			}
			if !strings.Contains(w.Body.String(), tc.want) {
				t.Errorf("body = %s, want it to name the %s", w.Body.String(), tc.want)
			}
		})
	}

	// The shape a jev rule is supposed to have still saves.
	ok := httptest.NewRequest(http.MethodPost, "/admin/api/rules", strings.NewReader(
		`{"incoming_models":["gpt-4"],"router":"jev","jev":{"server_id":"s2","candidates":[{"server_id":"s1"}]},"enabled":true}`))
	ok.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, ok)
	if w.Code != http.StatusOK && w.Code != http.StatusCreated {
		t.Fatalf("a well-formed jev rule was refused: %d %s", w.Code, w.Body.String())
	}
}

// Deleting a server a rule depends on is the same breakage, one click away.
func TestDeleteServerReportsReferencedServer(t *testing.T) {
	h, store, _ := newTestHandler(t)
	_ = store.AddServer(&domain.Server{ID: "s1", URL: "http://localhost"})
	_ = store.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"},
		TargetModel: "gpt-4", ServerID: "s1", Enabled: true})

	req := httptest.NewRequest(http.MethodDelete, "/admin/api/servers/s1", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusConflict {
		t.Fatalf("got status %d, want 409: %s", w.Code, w.Body.String())
	}
	if _, ok := store.GetServer("s1"); !ok {
		t.Error("the server was deleted despite the refusal")
	}
}

// The client-facing rate limit lives outside the routed path, so a request it
// turns away appears in no per-model table. The metrics view has to say so, or
// "the router is idle and my traffic vanishes" reads as a sick backend.
func TestMetricsReportsInboundDenials(t *testing.T) {
	h, _, _ := newTestHandler(t)
	limiter := config.NewInboundLimiter(domain.InboundSettings{RPS: 1, Burst: 1})
	for range 3 {
		limiter.Allow("1.2.3.4") // one fits, two are shed
	}
	h.SetInboundLimiter(limiter.Denied)

	req := httptest.NewRequest(http.MethodGet, "/admin/api/metrics", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	var payload map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode metrics: %v — %s", err, w.Body.String())
	}
	if got, ok := payload["inbound_denied"]; !ok {
		t.Fatalf("payload has no inbound_denied: %s", w.Body.String())
	} else if n, _ := got.(float64); n == 0 {
		t.Errorf("inbound_denied = %v, want the denials the limiter counted", got)
	}
}

// The config file holds every backend's api_key and the whole routing table, the
// GUI edits it live, and the store keeps one generation of `.bak`. Without a log
// line, "what changed routing at 03:14" is unrecoverable after a reload, and a
// shared box has no answer for who did it.
func TestAdminWritesAreLogged(t *testing.T) {
	h, _, _ := newTestHandler(t)
	var buf bytes.Buffer
	prev := log.Default()
	log.SetDefault(log.New(&buf, log.LevelInfo))
	t.Cleanup(func() { log.SetDefault(prev) })

	if err := h.store.AddServer(&domain.Server{ID: "s1", URL: "http://x"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	body := `{"incoming_models":["gpt-4"],"target_model":"gpt-4","server_id":"s1","enabled":true}`
	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/admin/api/rules", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.RemoteAddr = "203.0.113.9:5555"
	h.ServeHTTP(w, req)
	if w.Code != http.StatusCreated && w.Code != http.StatusOK {
		t.Fatalf("add rule: %d %s", w.Code, w.Body.String())
	}
	// A read must not spam the log.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/admin/api/rules", nil))

	out := buf.String()
	if !strings.Contains(out, "[admin]") || !strings.Contains(out, "203.0.113.9") {
		t.Errorf("the write left no audit line naming the actor:\n%s", out)
	}
	if !strings.Contains(out, "rule") {
		t.Errorf("the audit line does not say what changed:\n%s", out)
	}
	if strings.Count(out, "[admin]") != 1 {
		t.Errorf("reads must not be audited, got:\n%s", out)
	}
}

func TestAdminAddServerAuditOmitsServerURL(t *testing.T) {
	h, _, _ := newTestHandler(t)
	var buf bytes.Buffer
	prev := log.Default()
	log.SetDefault(log.New(&buf, log.LevelInfo))
	t.Cleanup(func() { log.SetDefault(prev) })

	body := `{"id":"s1","name":"private","url":"http://user:supersecret@private.example/v1?token=alsosecret"}`
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Fatalf("add server: %d %s", w.Code, w.Body.String())
	}
	out := buf.String()
	for _, secret := range []string{"supersecret", "alsosecret", "private.example"} {
		if strings.Contains(out, secret) {
			t.Errorf("audit log contains server URL material %q: %s", secret, out)
		}
	}
}

func TestAdminProbeErrorsRedactURLCredentials(t *testing.T) {
	const rawURL = "http://usersecret:passwordsecret@backend.example/%zz?token=querysecret"
	assertSafe := func(t *testing.T, body string) {
		t.Helper()
		for _, secret := range []string{"usersecret", "passwordsecret", "querysecret"} {
			if strings.Contains(body, secret) {
				t.Errorf("admin probe response exposes URL credential %q: %s", secret, body)
			}
		}
	}

	t.Run("models", func(t *testing.T) {
		h, store, _ := newTestHandler(t)
		if err := store.AddServer(&domain.Server{ID: "s1", URL: rawURL}); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/admin/api/servers/s1/models", nil))
		assertSafe(t, w.Body.String())
	})

	t.Run("test", func(t *testing.T) {
		h, _, _ := newTestHandler(t)
		body := `{"id":"s2","url":"` + rawURL + `"}`
		req := httptest.NewRequest(http.MethodPost, "/admin/api/servers/test", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		assertSafe(t, w.Body.String())
	})
}

func TestAdminBodyOverCapIsRejected(t *testing.T) {
	h, _, _ := newTestHandler(t)
	// Valid JSON, but the body is over the 1MB admin cap: a server entry is a
	// few KB of config, so this is a runaway client, not a big server.
	body := `{"id":"s1","name":"` + strings.Repeat("x", 1<<20) + `","url":"http://localhost:8080","api_types":["openai"]}`
	req := httptest.NewRequest(http.MethodPost, "/admin/api/servers", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusBadRequest {
		t.Errorf("got status %d, want 400 for a body over the admin cap", w.Code)
	}
}
