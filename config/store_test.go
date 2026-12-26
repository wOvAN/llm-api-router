package config

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	"llm-api-router/domain"
)

func TestNewStore(t *testing.T) {
	t.Run("creates empty store when file missing", func(t *testing.T) {
		s, err := NewStore("/nonexistent/path.json")
		if err != nil {
			t.Fatalf("NewStore on missing file: %v", err)
		}
		cfg := s.GetConfig()
		if cfg.Servers == nil {
			t.Error("Servers map should not be nil")
		}
		if len(cfg.Profiles) != 1 {
			t.Errorf("expected 1 profile, got %d", len(cfg.Profiles))
		} else if cfg.Profiles[0].Rules == nil {
			t.Error("profile Rules slice should not be nil")
		}
	})

	t.Run("loads existing file", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "config.json")
		if err := os.WriteFile(path, []byte(`{"servers":{"s1":{"id":"s1","name":"test","url":"http://example.com","api_key":"key","api_types":["openai"]}},"rules":[{"incoming_models":["gpt-4"],"target_model":"gpt-4","server_id":"s1","enabled":true}]}`), 0644); err != nil {
			t.Fatal(err)
		}

		s, err := NewStore(path)
		if err != nil {
			t.Fatalf("NewStore: %v", err)
		}

		cfg := s.GetConfig()
		if len(cfg.Servers) != 1 {
			t.Errorf("expected 1 server, got %d", len(cfg.Servers))
		}
		if len(cfg.Profiles) != 1 {
			t.Errorf("expected 1 profile, got %d", len(cfg.Profiles))
		} else if len(cfg.Profiles[0].Rules) != 1 {
			t.Errorf("expected 1 rule, got %d", len(cfg.Profiles[0].Rules))
		}
	})
}

// A null server or rule entry in config.json is malformed config, not a panic:
// Load must report it and leave the store untouched.
func TestStoreLoadRejectsNullEntries(t *testing.T) {
	cases := map[string]string{
		"server": `{"servers":{"s1":null},"profiles":[{"id":"default","name":"default","rules":[]}],"active_profile_id":"default"}`,
		"rule":   `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[null]}],"active_profile_id":"default"}`,
	}
	for name, body := range cases {
		path := filepath.Join(t.TempDir(), "config.json")
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatalf("write config: %v", err)
		}
		if _, err := NewStore(path); err == nil {
			t.Errorf("%s: NewStore accepted a null entry, want an error", name)
		}
	}
}

func TestStore_AddGetServer(t *testing.T) {
	s := newEmptyStore(t)

	srv := &domain.Server{ID: "test-srv", Name: "Test", URL: "http://localhost:8080", APIKey: "abc", APITypes: []domain.APIType{domain.APITypeOpenAI}}
	if err := s.AddServer(srv); err != nil {
		t.Fatalf("AddServer: %v", err)
	}

	got, ok := s.GetServer("test-srv")
	if !ok {
		t.Fatal("GetServer: not found")
	}
	if got.Name != "Test" {
		t.Errorf("got name %q, want %q", got.Name, "Test")
	}
	if len(got.APITypes) != 1 || got.APITypes[0] != domain.APITypeOpenAI {
		t.Errorf("got api_types %v, want [openai]", got.APITypes)
	}
}

func TestStore_AddServerDuplicate(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddServer(&domain.Server{ID: "s1", URL: "http://a.com"})
	err := s.AddServer(&domain.Server{ID: "s1", URL: "http://b.com"})
	if err == nil {
		t.Fatal("expected error for duplicate server ID")
	}
}

func TestStore_UpdateServer(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddServer(&domain.Server{ID: "s1", URL: "http://old.com", Name: "Old"})

	if err := s.UpdateServer("s1", &domain.Server{URL: "http://new.com", Name: "New", APITypes: []domain.APIType{domain.APITypeAnthropic}}); err != nil {
		t.Fatalf("UpdateServer: %v", err)
	}

	got, _ := s.GetServer("s1")
	if got.URL != "http://new.com" {
		t.Errorf("got URL %q, want %q", got.URL, "http://new.com")
	}
	if got.Name != "New" {
		t.Errorf("got Name %q, want %q", got.Name, "New")
	}
}

func TestStore_UpdateServerNotFound(t *testing.T) {
	s := newEmptyStore(t)
	err := s.UpdateServer("nonexistent", &domain.Server{URL: "http://x.com"})
	if err == nil {
		t.Fatal("expected error for nonexistent server")
	}
}

func TestStore_DeleteServer(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddServer(&domain.Server{ID: "s1", URL: "http://a.com"})
	if err := s.DeleteServer("s1"); err != nil {
		t.Fatalf("DeleteServer: %v", err)
	}
	if _, ok := s.GetServer("s1"); ok {
		t.Fatal("server should be deleted")
	}
}

func TestStore_DeleteServerNotFound(t *testing.T) {
	s := newEmptyStore(t)
	err := s.DeleteServer("nonexistent")
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestStore_AddGetRule(t *testing.T) {
	s := newEmptyStore(t)
	rule := &domain.RoutingRule{
		IncomingModels: []string{"gpt-4", "gpt-4-turbo"},
		TargetModel:    "gpt-4",
		ServerID:       "s1",
		Enabled:        true,
	}
	if err := s.AddRule(rule); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	got, ok := s.GetRuleByModel("gpt-4")
	if !ok {
		t.Fatal("GetRuleByModel: not found")
	}
	if got.TargetModel != "gpt-4" {
		t.Errorf("got target_model %q, want %q", got.TargetModel, "gpt-4")
	}
}

func TestStore_GetRuleByModel_Disabled(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"gpt-4"},
		TargetModel:    "gpt-4",
		ServerID:       "s1",
		Enabled:        false,
	})
	if _, ok := s.GetRuleByModel("gpt-4"); ok {
		t.Fatal("disabled rule should not match")
	}
}

func TestStore_GetRuleByModel_NotFound(t *testing.T) {
	s := newEmptyStore(t)
	if _, ok := s.GetRuleByModel("nonexistent"); ok {
		t.Fatal("should not find nonexistent model")
	}
}

func TestStore_UpdateRule(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"old"}, ServerID: "s1", Enabled: true})

	if err := s.UpdateRule(0, &domain.RoutingRule{IncomingModels: []string{"new"}, ServerID: "s2", Enabled: true}); err != nil {
		t.Fatalf("UpdateRule: %v", err)
	}

	got, ok := s.GetRuleByModel("new")
	if !ok {
		t.Fatal("updated rule not found")
	}
	if got.ServerID != "s2" {
		t.Errorf("got server_id %q, want %q", got.ServerID, "s2")
	}
}

func TestStore_UpdateRuleOutOfRange(t *testing.T) {
	s := newEmptyStore(t)
	err := s.UpdateRule(5, &domain.RoutingRule{ServerID: "s1"})
	if err == nil {
		t.Fatal("expected error for out-of-range index")
	}
}

func TestStore_DeleteRule(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m2"}, ServerID: "s2", Enabled: true})

	if err := s.DeleteRule(0); err != nil {
		t.Fatalf("DeleteRule: %v", err)
	}

	if _, ok := s.GetRuleByModel("m1"); ok {
		t.Fatal("deleted rule should not be found")
	}
	if _, ok := s.GetRuleByModel("m2"); !ok {
		t.Fatal("remaining rule should be found")
	}
}

func TestStore_DeleteRuleOutOfRange(t *testing.T) {
	s := newEmptyStore(t)
	err := s.DeleteRule(0)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestStore_SaveAndLoad(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")

	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	_ = s.AddServer(&domain.Server{ID: "s1", Name: "Server 1", URL: "http://s1.com", APIKey: "key1", APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"gpt-4"}, TargetModel: "gpt-4", ServerID: "s1", Enabled: true})

	if err := s.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}

	s2, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore reload: %v", err)
	}

	cfg := s2.GetConfig()
	if len(cfg.Servers) != 1 {
		t.Errorf("got %d servers, want 1", len(cfg.Servers))
	}
	if len(cfg.Profiles) != 1 {
		t.Errorf("got %d profiles, want 1", len(cfg.Profiles))
	} else if len(cfg.Profiles[0].Rules) != 1 {
		t.Errorf("got %d rules, want 1", len(cfg.Profiles[0].Rules))
	}
}

func TestStore_ConcurrentAccess(t *testing.T) {
	s := newEmptyStore(t)
	var wg sync.WaitGroup

	for i := range 100 {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			id := string(rune('a' + n%26))
			_ = s.AddServer(&domain.Server{ID: id, URL: "http://test.com"})
			s.GetServer(id)
			_ = s.GetConfig()
		}(i)
	}
	wg.Wait()
}

func TestMigrateOldAPIType(t *testing.T) {
	input := []byte(`{"servers":{"s1":{"api_type":"openai","url":"http://x.com"}}}`)
	output := migrateLegacy(input)

	var raw map[string]any
	if err := json.Unmarshal(output, &raw); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	servers := raw["servers"].(map[string]any)
	s1 := servers["s1"].(map[string]any)

	if _, has := s1["api_type"]; has {
		t.Error("api_type should be removed")
	}

	apiTypes, ok := s1["api_types"].([]any)
	if !ok {
		t.Fatal("api_types should be an array")
	}
	if len(apiTypes) != 1 || apiTypes[0].(string) != "openai" {
		t.Errorf("got api_types %v, want [openai]", apiTypes)
	}
}

func TestMigrateOldAPIType_NoChange(t *testing.T) {
	input := []byte(`{"servers":{"s1":{"api_types":["openai"],"url":"http://x.com"}}}`)
	output := migrateLegacy(input)
	if string(output) != string(input) {
		t.Error("output should match input when no migration needed")
	}
}

func TestMigrateOldAPIType_NotJSON(t *testing.T) {
	input := []byte(`not json`)
	output := migrateLegacy(input)
	if string(output) != string(input) {
		t.Error("should return original data for invalid JSON")
	}
}

func TestLegacyFallbackServerIDs(t *testing.T) {
	data := []byte(`{"servers":{"s1":{"id":"s1","url":"http://x.com","api_key":"k","api_types":["openai"]}},"rules":[{"incoming_models":["m1"],"target_model":"m1","server_id":"s1","enabled":true,"fallback_server_ids":["s2","s3"]}]}`)

	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}

	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	rule, ok := s.GetRuleByModel("m1")
	if !ok {
		t.Fatal("rule not found")
	}

	if len(rule.FallbackServerIDs) != 0 {
		t.Error("FallbackServerIDs should be cleared after migration")
	}

	if len(rule.Fallbacks) != 2 {
		t.Fatalf("expected 2 fallbacks, got %d", len(rule.Fallbacks))
	}
	if rule.Fallbacks[0].ServerID != "s2" || rule.Fallbacks[1].ServerID != "s3" {
		t.Errorf("got fallbacks %v, want [{s2 } {s3 }]", rule.Fallbacks)
	}
}

func TestMigrateRulesToProfiles(t *testing.T) {
	input := []byte(`{"servers":{"s1":{"id":"s1","url":"http://x.com"}},"rules":[{"incoming_models":["m1"],"target_model":"m1","server_id":"s1","enabled":true}]}`)
	output := migrateLegacy(input)

	var raw map[string]any
	if err := json.Unmarshal(output, &raw); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if _, has := raw["rules"]; has {
		t.Error("rules key should be removed")
	}
	if raw["active_profile_id"] != "default" {
		t.Errorf("active_profile_id = %v, want default", raw["active_profile_id"])
	}
	profiles, ok := raw["profiles"].([]any)
	if !ok || len(profiles) != 1 {
		t.Fatalf("expected 1 profile, got %v", raw["profiles"])
	}
	p := profiles[0].(map[string]any)
	if p["id"] != "default" || p["name"] != "default" {
		t.Errorf("profile id/name = %v/%v, want default/default", p["id"], p["name"])
	}
	if rules, _ := p["rules"].([]any); len(rules) != 1 {
		t.Fatalf("expected 1 rule in profile, got %v", p["rules"])
	}
}

func TestMigrateRulesToProfiles_NoChange(t *testing.T) {
	input := []byte(`{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],"active_profile_id":"default"}`)
	output := migrateLegacy(input)
	if string(output) != string(input) {
		t.Error("output should match input when profiles already present")
	}
}

func TestMigrateRulesToProfiles_NoRulesKey(t *testing.T) {
	input := []byte(`{"servers":{"s1":{"id":"s1","url":"http://x.com"}}}`)
	output := migrateLegacy(input)
	if string(output) != string(input) {
		t.Error("output should match input when no rules key")
	}
}

func TestLoadLegacyRulesFile(t *testing.T) {
	data := []byte(`{"servers":{"s1":{"id":"s1","url":"http://x.com","api_key":"k","api_types":["openai"]}},"rules":[{"incoming_models":["m1"],"target_model":"m1","server_id":"s1","enabled":true}]}`)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := s.GetConfig()
	if len(cfg.Profiles) != 1 {
		t.Fatalf("expected 1 profile, got %d", len(cfg.Profiles))
	}
	if cfg.Profiles[0].ID != "default" || cfg.Profiles[0].Name != "default" {
		t.Errorf("profile = %q/%q, want default/default", cfg.Profiles[0].ID, cfg.Profiles[0].Name)
	}
	if cfg.ActiveProfileID != "default" {
		t.Errorf("active_profile_id = %q, want default", cfg.ActiveProfileID)
	}
	if len(cfg.Profiles[0].Rules) != 1 {
		t.Errorf("expected 1 rule, got %d", len(cfg.Profiles[0].Rules))
	}
}

func TestLoadNoRulesNoProfiles(t *testing.T) {
	data := []byte(`{"servers":{"s1":{"id":"s1","url":"http://x.com","api_types":["openai"]}}}`)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := s.GetConfig()
	if len(cfg.Profiles) != 1 {
		t.Fatalf("expected 1 profile, got %d", len(cfg.Profiles))
	}
	if cfg.ActiveProfileID != cfg.Profiles[0].ID {
		t.Errorf("active_profile_id = %q, want %q", cfg.ActiveProfileID, cfg.Profiles[0].ID)
	}
}

func TestLoadBadActiveProfileID(t *testing.T) {
	data := []byte(`{"servers":{},"profiles":[{"id":"a","name":"A","rules":[{"incoming_models":["m1"],"target_model":"m1","server_id":"s1","enabled":true}]},{"id":"b","name":"B","rules":[]}],"active_profile_id":"ghost"}`)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	// Unknown active id falls back to Profiles[0] (id "a"), which holds the rule.
	if _, ok := s.GetRuleByModel("m1"); !ok {
		t.Error("GetRuleByModel should fall back to Profiles[0] for an unknown active id")
	}
}

func TestProfileCRUD(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})

	if id, err := s.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	} else if id != "prod" {
		t.Errorf("id = %q, want prod", id)
	}
	if got := s.GetProfiles()[1].Rules; len(got) != 0 {
		t.Errorf("non-copy profile should have no rules, got %d", len(got))
	}

	if _, err := s.AddProfile("prod-copy", true); err != nil {
		t.Fatalf("AddProfile copy: %v", err)
	}
	if got := s.GetProfiles()[2].Rules; len(got) != 1 {
		t.Errorf("copy profile should have 1 rule, got %d", len(got))
	}

	if _, err := s.AddProfile("prod", false); err == nil {
		t.Error("duplicate profile name should error")
	}

	if err := s.RenameProfile("prod", "production"); err != nil {
		t.Fatalf("RenameProfile: %v", err)
	}
	renamed := false
	for _, p := range s.GetProfiles() {
		if p.ID == "prod" && p.Name == "production" {
			renamed = true
		}
	}
	if !renamed {
		t.Error("rename should change Name and keep ID")
	}

	if err := s.SetActiveProfile("prod"); err != nil {
		t.Fatalf("SetActiveProfile: %v", err)
	}
	if s.GetActiveProfileID() != "prod" {
		t.Errorf("active = %q, want prod", s.GetActiveProfileID())
	}

	if err := s.SetActiveProfile("nope"); err == nil {
		t.Error("SetActiveProfile unknown should error")
	}
	if err := s.RenameProfile("nope", "x"); err == nil {
		t.Error("RenameProfile unknown should error")
	}
	if err := s.DeleteProfile("nope"); err == nil {
		t.Error("DeleteProfile unknown should error")
	}

	// Deleting the active profile auto-switches to the first remaining one.
	if err := s.DeleteProfile("prod"); err != nil {
		t.Fatalf("DeleteProfile: %v", err)
	}
	if s.GetActiveProfileID() != s.GetProfiles()[0].ID {
		t.Errorf("after deleting active, active = %q, want first profile %q", s.GetActiveProfileID(), s.GetProfiles()[0].ID)
	}

	// Delete down to one profile, then deleting it must error.
	for len(s.GetProfiles()) > 1 {
		_ = s.DeleteProfile(s.GetProfiles()[0].ID)
	}
	if err := s.DeleteProfile(s.GetProfiles()[0].ID); err == nil {
		t.Error("deleting the only profile should error")
	}
}

func TestRulesScopedToActiveProfile(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})

	if _, err := s.AddProfile("empty", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}
	if err := s.SetActiveProfile("empty"); err != nil {
		t.Fatalf("SetActiveProfile: %v", err)
	}

	// m1 lives in the other profile, so it is no longer routable.
	if _, ok := s.GetRuleByModel("m1"); ok {
		t.Error("m1 should not be routable from the empty active profile")
	}

	// New rules land in the active profile.
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m2"}, ServerID: "s1", Enabled: true})
	if _, ok := s.GetRuleByModel("m2"); !ok {
		t.Error("m2 should be routable from the active profile")
	}

	// The original profile still holds m1.
	for _, p := range s.GetProfiles() {
		if p.ID == "default" && len(p.Rules) != 1 {
			t.Errorf("default profile should still have 1 rule, got %d", len(p.Rules))
		}
	}
}

func TestProfileScopedRuleCRUD(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})
	if _, err := s.AddProfile("prod", false); err != nil {
		t.Fatalf("AddProfile: %v", err)
	}

	// Rules can be added to a non-active profile without activating it.
	err := s.AddRuleToProfile("prod", &domain.RoutingRule{IncomingModels: []string{"m2"}, ServerID: "s2", Enabled: true})
	if err != nil {
		t.Fatalf("AddRuleToProfile: %v", err)
	}
	if got := len(s.GetActiveRules()); got != 1 {
		t.Fatalf("active profile should still have 1 rule, got %d", got)
	}
	rules, err := s.GetRules("prod")
	if err != nil {
		t.Fatalf("GetRules: %v", err)
	}
	if len(rules) != 1 || rules[0].ServerID != "s2" {
		t.Fatalf("prod rules = %+v, want 1 rule on s2", rules)
	}

	// Update and delete by index in the target profile.
	if err := s.UpdateRuleInProfile("prod", 0, &domain.RoutingRule{IncomingModels: []string{"m2"}, ServerID: "s3", Enabled: false}); err != nil {
		t.Fatalf("UpdateRuleInProfile: %v", err)
	}
	rules, _ = s.GetRules("prod")
	if rules[0].ServerID != "s3" || rules[0].Enabled {
		t.Errorf("update not applied: %+v", rules[0])
	}
	if err := s.DeleteRuleFromProfile("prod", 0); err != nil {
		t.Fatalf("DeleteRuleFromProfile: %v", err)
	}
	if rules, _ = s.GetRules("prod"); len(rules) != 0 {
		t.Errorf("prod should be empty after delete, got %d", len(rules))
	}
	if got := len(s.GetActiveRules()); got != 1 {
		t.Errorf("active profile should be untouched, got %d rules", got)
	}

	// Unknown profile errors on every operation.
	if _, err := s.GetRules("nope"); err == nil {
		t.Error("GetRules unknown profile should error")
	}
	if err := s.AddRuleToProfile("nope", &domain.RoutingRule{}); err == nil {
		t.Error("AddRuleToProfile unknown profile should error")
	}
	if err := s.UpdateRuleInProfile("nope", 0, &domain.RoutingRule{}); err == nil {
		t.Error("UpdateRuleInProfile unknown profile should error")
	}
	if err := s.DeleteRuleFromProfile("nope", 0); err == nil {
		t.Error("DeleteRuleFromProfile unknown profile should error")
	}

	// Out-of-range index errors.
	if err := s.UpdateRuleInProfile("prod", 0, &domain.RoutingRule{}); err == nil {
		t.Error("UpdateRuleInProfile out of range should error")
	}
	if err := s.DeleteRuleFromProfile("prod", 5); err == nil {
		t.Error("DeleteRuleFromProfile out of range should error")
	}
}

func TestServerGetURLForAPIType(t *testing.T) {
	tests := []struct {
		name    string
		server  domain.Server
		apiType domain.APIType
		want    string
	}{
		{
			name:    "no override returns base",
			server:  domain.Server{URL: "http://base.com"},
			apiType: domain.APITypeOpenAI,
			want:    "http://base.com",
		},
		{
			name:    "openai override",
			server:  domain.Server{URL: "http://base.com", OpenAIURL: "http://openai.com"},
			apiType: domain.APITypeOpenAI,
			want:    "http://openai.com",
		},
		{
			name:    "anthropic override",
			server:  domain.Server{URL: "http://base.com", AnthropicURL: "http://anthropic.com"},
			apiType: domain.APITypeAnthropic,
			want:    "http://anthropic.com",
		},
		{
			name:    "unrelated override falls back",
			server:  domain.Server{URL: "http://base.com", OpenAIURL: "http://openai.com"},
			apiType: domain.APITypeAnthropic,
			want:    "http://base.com",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.server.GetURLForAPIType(tt.apiType)
			if got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func TestServerSupportsAPIType(t *testing.T) {
	s := domain.Server{APITypes: []domain.APIType{domain.APITypeOpenAI}}
	if !s.SupportsAPIType(domain.APITypeOpenAI) {
		t.Error("should support openai")
	}
	if s.SupportsAPIType(domain.APITypeAnthropic) {
		t.Error("should not support anthropic")
	}
}

func TestGetConfigDeepCopy(t *testing.T) {
	s := newEmptyStore(t)
	_ = s.AddServer(&domain.Server{ID: "s1", URL: "http://test.com", APITypes: []domain.APIType{domain.APITypeOpenAI}})
	_ = s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m1"}, ServerID: "s1", Enabled: true})

	cfg := s.GetConfig()
	cfg.Servers["s1"].URL = "http://hacked.com"
	cfg.Profiles[0].Name = "hacked"
	cfg.Profiles[0].Rules[0].ServerID = "hacked"

	original, _ := s.GetServer("s1")
	if original.URL == "http://hacked.com" {
		t.Error("GetConfig should return a deep copy")
	}

	if s.GetProfiles()[0].Name == "hacked" {
		t.Error("GetConfig should return a deep copy of profile names")
	}

	rule, _ := s.GetRuleByModel("m1")
	if rule.ServerID == "hacked" {
		t.Error("GetConfig should return a deep copy of rules")
	}
}

func TestGetConfigDeepCopiesReferenceFields(t *testing.T) {
	s := newEmptyStore(t)
	enabled := true
	_ = s.AddServer(&domain.Server{
		ID: "s1", URL: "http://test.com", APITypes: []domain.APIType{domain.APITypeOpenAI},
		ProxyEnabled: &enabled, Headers: map[string]string{"X-Tenant": "acme"},
	})
	s.config.Settings.CORS.Origins = []string{"https://a.example"}
	s.config.Settings.Trace.Models = []string{"m1"}

	cfg := s.GetConfig()
	cfg.Servers["s1"].Headers["X-Tenant"] = "hacked"
	*cfg.Servers["s1"].ProxyEnabled = false
	cfg.Settings.CORS.Origins[0] = "https://hacked.example"
	cfg.Settings.Trace.Models[0] = "hacked"

	original, _ := s.GetServer("s1")
	if original.Headers["X-Tenant"] != "acme" {
		t.Error("GetConfig shares the Headers map with the live config")
	}
	if *original.ProxyEnabled != true {
		t.Error("GetConfig shares the ProxyEnabled pointer with the live config")
	}
	if got := s.GetSettings().CORS.Origins[0]; got != "https://a.example" {
		t.Error("GetConfig/GetSettings share the CORS.Origins slice with the live config")
	}
	if got := s.GetSettings().Trace.Models[0]; got != "m1" {
		t.Error("GetConfig/GetSettings share the Trace.Models slice with the live config")
	}
}

func TestServerWriteDoesNotAliasProxyEnabled(t *testing.T) {
	for _, tc := range []struct {
		name  string
		write func(*Store, *domain.Server) error
	}{
		{name: "add", write: func(s *Store, srv *domain.Server) error { return s.AddServer(srv) }},
		{name: "update", write: func(s *Store, srv *domain.Server) error {
			if err := s.AddServer(&domain.Server{ID: "s1", URL: "http://old"}); err != nil {
				return err
			}
			return s.UpdateServer("s1", srv)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newEmptyStore(t)
			enabled := true
			srv := &domain.Server{ID: "s1", URL: "http://a", ProxyEnabled: &enabled}
			if err := tc.write(s, srv); err != nil {
				t.Fatalf("write: %v", err)
			}
			enabled = false
			stored, ok := s.GetServer("s1")
			if !ok || stored.ProxyEnabled == nil || !*stored.ProxyEnabled {
				t.Fatal("stored server shares ProxyEnabled with the caller")
			}
		})
	}
}

func TestCloneRuleDoesNotAliasBooleanPointers(t *testing.T) {
	fallbackEnabled := false
	candidateEnabled := false
	vision := true
	rule := &domain.RoutingRule{
		Fallbacks: []domain.FallbackEntry{{Enabled: &fallbackEnabled}},
		Jev: &domain.JevRouter{Candidates: []domain.JevCandidate{{
			Enabled: &candidateEnabled, Vision: &vision,
		}}},
	}
	got := cloneRule(rule)
	*got.Fallbacks[0].Enabled = true
	*got.Jev.Candidates[0].Enabled = true
	*got.Jev.Candidates[0].Vision = false
	if fallbackEnabled || candidateEnabled || !vision {
		t.Fatal("cloneRule shares boolean pointers with the source rule")
	}
}

func TestFailedSaveRestoresLiveConfig(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Store) error
	}{
		{
			name: "server",
			mutate: func(s *Store) error {
				return s.AddServer(&domain.Server{ID: "new", URL: "http://new"})
			},
		},
		{
			name: "rule",
			mutate: func(s *Store) error {
				return s.AddRule(&domain.RoutingRule{IncomingModels: []string{"new"}, Enabled: true})
			},
		},
		{
			name: "profile",
			mutate: func(s *Store) error {
				return s.RenameProfile("default", "renamed")
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newEmptyStore(t)
			before := s.GetConfig()
			s.filepath = filepath.Join(t.TempDir(), "missing", "config.json")

			if err := tt.mutate(s); err == nil {
				t.Fatal("mutation succeeded despite an unwritable config path")
			}
			if after := s.GetConfig(); !reflect.DeepEqual(after, before) {
				t.Fatalf("failed save changed live config:\nbefore: %+v\nafter:  %+v", before, after)
			}
		})
	}
}

func newEmptyStore(t *testing.T) *Store {
	t.Helper()
	dir := t.TempDir()
	s, err := NewStore(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	return s
}

func TestServerProxyURL(t *testing.T) {
	tests := []struct {
		name   string
		server domain.Server
		want   string
	}{
		{name: "no proxy means direct", server: domain.Server{}, want: ""},
		{name: "proxy without flag means direct", server: domain.Server{Proxy: "http://base:3128"}, want: ""},
		{name: "disabled proxy means direct", server: domain.Server{Proxy: "http://base:3128", ProxyEnabled: boolPtr(false)}, want: ""},
		{name: "explicitly enabled proxy works", server: domain.Server{Proxy: "http://base:3128", ProxyEnabled: boolPtr(true)}, want: "http://base:3128"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.server.ProxyURL(); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func boolPtr(b bool) *bool { return &b }

func TestSettingsTraceRoundTrips(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	src := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],"settings":{"trace":{"enabled":true,"seconds":120,"models":["gpt"],"servers":["s1"]}}}`
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}

	store, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	tr := store.GetSettings().Trace
	if !tr.Enabled || tr.Seconds != 120 || len(tr.Models) != 1 || tr.Models[0] != "gpt" || len(tr.Servers) != 1 {
		t.Fatalf("trace settings = %+v, want the file's values", tr)
	}

	if err := store.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}
	reloaded, err := NewStore(path)
	if err != nil {
		t.Fatalf("re-NewStore: %v", err)
	}
	if got := reloaded.GetSettings().Trace; !got.Enabled || got.Seconds != 120 {
		t.Errorf("after Save trace settings = %+v, want them persisted", got)
	}
}

func TestServerProtocolsAndRuleConvertSurviveClone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	s, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := s.AddServer(&domain.Server{ID: "s1", Name: "n", URL: "http://h:8080/v1",
		Protocols: []domain.ServerProtocol{{Path: "/v1/chat/completions"}}}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	got, ok := s.GetServer("s1")
	if !ok || len(got.Protocols) != 1 || got.Protocols[0].Path != "/v1/chat/completions" {
		t.Fatalf("AddServer dropped Protocols: %+v", got)
	}
	// The stored slice must be a copy: AddServer/UpdateServer take the caller's
	// pointer, so mutating the caller's slice must not reach the store.
	src := []domain.ServerProtocol{{Path: "/v1/messages", State: true}}
	if err := s.UpdateServer("s1", &domain.Server{ID: "s1", Name: "n", URL: "http://h:8080/v1",
		Protocols: src}); err != nil {
		t.Fatalf("UpdateServer: %v", err)
	}
	src[0].Path = "/tampered"
	got, _ = s.GetServer("s1")
	if got.Protocols[0].Path != "/v1/messages" {
		t.Fatalf("UpdateServer aliased the caller's slice: %+v", got.Protocols)
	}

	if err := s.AddRule(&domain.RoutingRule{IncomingModels: []string{"m"}, ServerID: "s1",
		Convert: "messages>chat", Enabled: true,
		Fallbacks: []domain.FallbackEntry{{ServerID: "s2", Convert: "off"}}}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}
	r, ok := s.GetRuleByModel("m")
	if !ok || r.Convert != "messages>chat" {
		t.Fatalf("cloneRule dropped rule Convert: %+v", r)
	}
	if len(r.Fallbacks) != 1 || r.Fallbacks[0].Convert != "off" {
		t.Fatalf("cloneRule dropped fallback Convert: %+v", r.Fallbacks)
	}
	// The new fields must survive the round trip through the config file.
	if err := s.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	var persisted domain.Config
	if err := json.Unmarshal(raw, &persisted); err != nil {
		t.Fatalf("config is not valid JSON: %v", err)
	}
	if p := persisted.Servers["s1"]; p == nil || len(p.Protocols) != 1 {
		t.Fatalf("Protocols not persisted: %s", raw)
	}
}

func TestConvertSettingsDefaults(t *testing.T) {
	var c domain.ConvertSettings
	if c.MaxTokens() != 4096 {
		t.Fatalf("MaxTokens() = %d, want the 4096 default", c.MaxTokens())
	}
	c = domain.ConvertSettings{MaxTokensDefault: 1024}
	if c.MaxTokens() != 1024 {
		t.Fatalf("explicit values must win: %+v", c)
	}
	// The operator-facing sentinel: a negative default means "the client must bring
	// its own budget", so it maps to 0 = none, and a converted request that omits
	// max_tokens is REFUSED naming the field. Turning this back into `<= 0` would
	// silently turn every such refusal into a 4096-token output cap.
	if got := (domain.ConvertSettings{MaxTokensDefault: -1}).MaxTokens(); got != 0 {
		t.Fatalf("MaxTokens() with a negative default = %d, want 0 (refuse, name max_tokens)", got)
	}
}

// Every admin write rewrites config.json in place, and that file carries every
// backend's API key. A process killed mid-write leaves a truncated file, and the
// next boot starts with an empty router. So the previous content is kept beside
// it: one generation back is enough to recover a botched write.
func TestSaveKeepsBackup(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	store, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "s1", Name: "one", URL: "http://a", APIKey: "k1"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	bak := path + ".bak"
	if _, err := os.Stat(bak); err == nil {
		t.Fatal("the first save has no previous content to back up")
	}
	if err := store.AddServer(&domain.Server{ID: "s2", Name: "two", URL: "http://b"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}

	prev, err := os.ReadFile(bak)
	if err != nil {
		t.Fatalf("read backup: %v", err)
	}
	if !strings.Contains(string(prev), `"s1"`) || strings.Contains(string(prev), `"s2"`) {
		t.Fatalf("backup holds the current config, not the previous one: %s", prev)
	}
}

func TestSaveUsesPrivateFilePermissions(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	store, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "s1", Name: "one", URL: "http://a", APIKey: "k1"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "s2", Name: "two", URL: "http://b"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	for _, file := range []string{path, path + ".bak"} {
		info, err := os.Stat(file)
		if err != nil {
			t.Fatalf("stat %s: %v", file, err)
		}
		if got := info.Mode().Perm(); got != 0600 {
			t.Errorf("%s mode = %04o, want 0600", file, got)
		}
	}
}

// An incoming-model entry may be a wildcard pattern (`gpt-*`), so one rule can
// own a whole model family. Specificity rules: an exact name always beats a
// pattern that also matches it (whatever the declaration order), and among
// patterns the first declaration wins — so narrowing a family rule with a
// specific one means putting that rule above it.
func TestGetRuleByModelMatchesPatterns(t *testing.T) {
	s, err := NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	rules := []*domain.RoutingRule{
		{IncomingModels: []string{"gpt-*"}, ServerID: "family", Enabled: true},
		{IncomingModels: []string{"gpt-4"}, ServerID: "exact", Enabled: true},
		{IncomingModels: []string{"gpt-4o-*"}, ServerID: "narrow", Enabled: true},
		{IncomingModels: []string{"off-*"}, ServerID: "disabled", Enabled: false},
	}
	for _, r := range rules {
		if err := s.AddRule(r); err != nil {
			t.Fatalf("AddRule: %v", err)
		}
	}

	for _, tc := range []struct{ model, server string }{
		{"gpt-4", "exact"},        // the exact rule beats the family rule
		{"gpt-4o-mini", "narrow"}, // the narrower pattern is declared first
		{"gpt-3.5", "family"},
		{"off-1", ""}, // a disabled rule matches nothing
		{"claude-3", ""},
	} {
		rule, ok := s.GetRuleByModel(tc.model)
		if tc.server == "" {
			if ok {
				t.Errorf("GetRuleByModel(%q) matched %q, want no match", tc.model, rule.ServerID)
			}
			continue
		}
		if !ok {
			t.Errorf("GetRuleByModel(%q): no match, want %q", tc.model, tc.server)
			continue
		}
		if rule.ServerID != tc.server {
			t.Errorf("GetRuleByModel(%q) = %q, want %q", tc.model, rule.ServerID, tc.server)
		}
	}
}

// The names a client may send, for the "no routing rule for model" answer:
// literal names only. A pattern is a matching rule, not a model a client can
// ask for, so listing `gpt-*` next to real names only teaches a client nothing.
func TestModelNamesListLiterals(t *testing.T) {
	s, err := NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	for _, r := range []*domain.RoutingRule{
		{IncomingModels: []string{"gpt-*", "zeta"}, ServerID: "s1", Enabled: true},
		{IncomingModels: []string{"alpha"}, ServerID: "s1", Enabled: true},
		{IncomingModels: []string{"gone"}, ServerID: "s1", Enabled: false},
	} {
		if err := s.AddRule(r); err != nil {
			t.Fatalf("AddRule: %v", err)
		}
	}

	got := s.ModelNames()
	want := strings.Join([]string{"alpha", "zeta"}, ",")
	if strings.Join(got, ",") != want {
		t.Errorf("ModelNames() = %v, want [%s]", got, want)
	}
}

// A rule that names a server which no longer exists routes every request on it
// to a 500 "server not found" — at request time, far from the delete that
// caused it. So the delete is the place to refuse: the operator gets the
// answer while the cause is still on screen.
func TestDeleteServerRefusesReferencedServer(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	store, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	for _, s := range []*domain.Server{{ID: "s1", URL: "http://a"}, {ID: "s2", URL: "http://b"}} {
		if err := store.AddServer(s); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"gpt-4"}, TargetModel: "gpt-4", ServerID: "s1",
		Fallbacks: []domain.FallbackEntry{{ServerID: "s2"}}, Enabled: true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	// The refusal is typed, not a sentence: the admin API answers 409 for a
	// referenced server and 404 for a missing one, and a reworded message must
	// not silently flip the status code.
	if err := store.DeleteServer("s2"); !errors.Is(err, ErrServerReferenced) {
		t.Fatalf("DeleteServer(s2) err = %v, want it to wrap ErrServerReferenced", err)
	}
	if _, ok := store.GetServer("s2"); !ok {
		t.Error("the refused delete removed the server anyway")
	}
	if refs := store.ServerReferences("s2"); len(refs) != 1 || !strings.Contains(refs[0], "gpt-4") {
		t.Errorf("ServerReferences(s2) = %v, want one reference naming the rule's models", refs)
	}
	if err := store.DeleteServer("s1"); !errors.Is(err, ErrServerReferenced) {
		t.Errorf("DeleteServer(s1) err = %v, want it to wrap ErrServerReferenced", err)
	}
	if err := store.DeleteServer("ghost"); errors.Is(err, ErrServerReferenced) {
		t.Errorf("DeleteServer(ghost) err = %v, want a plain not-found", err)
	}
}

// A hand-edited config.json (the other way a dangling reference arrives) gets
// the same report, at startup, as a warning: booting a router that answers 500
// for one model is not a reason to refuse to boot.
func TestAuditServerRefsNamesDanglingReferences(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	store, err := NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := store.AddServer(&domain.Server{ID: "s1", URL: "http://a"}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	if err := store.AddRule(&domain.RoutingRule{
		IncomingModels: []string{"gpt-4", "o3"}, TargetModel: "gpt-4", ServerID: "s1",
		Fallbacks: []domain.FallbackEntry{{ServerID: "ghost"}}, Enabled: true,
	}); err != nil {
		t.Fatalf("AddRule: %v", err)
	}

	got := store.AuditServerRefs()
	if len(got) != 1 || !strings.Contains(got[0], "ghost") || !strings.Contains(got[0], "o3") {
		t.Fatalf("AuditServerRefs() = %v, want one line naming the ghost server and the rule", got)
	}
}

// A typo in a key is otherwise invisible: the field is dropped on the floor and
// the operator spends the afternoon wondering why cooldown_time "does nothing".
func TestUnknownFieldsReportsTypos(t *testing.T) {
	data := []byte(`{
	  "servers": {"s1": {"id":"s1","url":"http://a","colddown_time":120}},
	  "profiles": [{"id":"default","name":"default","rules":[
	    {"incoming_models":["gpt-4"],"server_id":"s1","target_model":"gpt-4","context_windw":128000,"enabled":true}]}],
	  "active_profile_id": "default",
	  "settings": {"convert": {"max_tokens_defalt": 4096}}
	}`)
	got := UnknownFields(data)
	want := map[string]bool{"colddown_time": true, "context_windw": true, "max_tokens_defalt": true}
	if len(got) != len(want) {
		t.Fatalf("UnknownFields() = %v, want the three typos %v", got, want)
	}
	for _, k := range got {
		if !want[k] {
			t.Errorf("UnknownFields() reported %q, which is not a typo in this config", k)
		}
	}

	if extra := UnknownFields(mustReadExample(t)); len(extra) != 0 {
		t.Errorf("the reference config carries unknown keys %v", extra)
	}
}

func mustReadExample(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "example.config.json"))
	if err != nil {
		t.Fatalf("read example.config.json: %v", err)
	}
	return data
}

// A server's static header map is deep-copied on every write: the admin handler
// decodes a *domain.Server per request and hands it straight here, so a shared
// map would let a caller mutate the live config after the fact.
func TestServerHeadersAreDeepCopied(t *testing.T) {
	store, err := NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	headers := map[string]string{"X-Scope-Id": "tenant-7"}
	if err := store.AddServer(&domain.Server{ID: "s1", URL: "http://a", Headers: headers}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}
	headers["X-Scope-Id"] = "mutated"
	stored, ok := store.GetServer("s1")
	if !ok {
		t.Fatal("server gone")
	}
	if got := stored.Headers["X-Scope-Id"]; got != "tenant-7" {
		t.Errorf("stored headers = %q, want the value at write time", got)
	}
}
