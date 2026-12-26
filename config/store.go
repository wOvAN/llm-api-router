package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"slices"
	"strings"
	"sync"

	"llm-api-router/domain"
	"llm-api-router/pkg/log"
)

// Store provides thread-safe access to the configuration with file persistence.
type Store struct {
	mu        sync.RWMutex
	config    *domain.Config
	persisted *domain.Config
	filepath  string
}

// NewStore creates a new config store, loading from file if it exists.
func NewStore(filepath string) (*Store, error) {
	s := &Store{
		config: &domain.Config{
			Servers:         make(map[string]*domain.Server),
			Profiles:        []domain.RuleProfile{{ID: "default", Name: "default", Rules: make([]*domain.RoutingRule, 0)}},
			ActiveProfileID: "default",
		},
		filepath: filepath,
	}

	s.persisted = cloneConfig(s.config)
	if err := s.Load(); err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	return s, nil
}

// Load reads the config from the JSON file. Creates an empty config if the file doesn't exist.
func (s *Store) Load() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	data, err := os.ReadFile(s.filepath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}

	migrated := migrateLegacy(data)

	var cfg domain.Config
	if err := json.Unmarshal(migrated, &cfg); err != nil {
		return fmt.Errorf("unmarshal: %w", err)
	}

	if cfg.Servers == nil {
		cfg.Servers = make(map[string]*domain.Server)
	}
	for id, srv := range cfg.Servers {
		if srv == nil {
			return fmt.Errorf("config: server %q is null", id)
		}
	}
	if len(cfg.Profiles) == 0 {
		cfg.Profiles = []domain.RuleProfile{{ID: "default", Name: "default", Rules: make([]*domain.RoutingRule, 0)}}
	}
	if cfg.ActiveProfileID == "" {
		cfg.ActiveProfileID = cfg.Profiles[0].ID
	}

	for i := range cfg.Profiles {
		p := &cfg.Profiles[i]
		if p.Rules == nil {
			p.Rules = make([]*domain.RoutingRule, 0)
		}
		for idx, rule := range p.Rules {
			if rule == nil {
				return fmt.Errorf("config: rule %d in profile %q is null", idx, p.ID)
			}
			if len(rule.FallbackServerIDs) > 0 && len(rule.Fallbacks) == 0 {
				for _, id := range rule.FallbackServerIDs {
					rule.Fallbacks = append(rule.Fallbacks, domain.FallbackEntry{ServerID: id})
				}
				rule.FallbackServerIDs = nil
			}
		}
	}

	s.config = &cfg
	s.persisted = cloneConfig(s.config)
	return nil
}

// save writes the current config to the JSON file. A failed write restores the
// last persisted config, so an admin error does not leave live routing changed.
// Caller must hold s.mu write lock.
func (s *Store) save() error {
	if err := s.write(s.config); err != nil {
		s.config = cloneConfig(s.persisted)
		return err
	}
	s.persisted = cloneConfig(s.config)
	return nil
}

// write marshals and writes cfg without changing the in-memory config.
// Direct write instead of rename-tmp: rename fails on Docker bind mounts
// with "device or resource busy". The mutex provides write safety.
func (s *Store) write(cfg *domain.Config) error {
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}

	// Guard against Docker volume mount creating a directory instead of file
	if info, statErr := os.Stat(s.filepath); statErr == nil && info.IsDir() {
		return fmt.Errorf("config path %q is a directory (Docker volume mount issue — remove directory and create file)", s.filepath)
	}

	// Keep one generation back before overwriting: this file is rewritten on
	// every admin write and carries every backend's API key, so a process killed
	// mid-write would otherwise boot an empty router with no way back.
	if prev, readErr := os.ReadFile(s.filepath); readErr == nil && len(prev) > 0 {
		if err := os.WriteFile(s.filepath+".bak", prev, 0600); err != nil {
			log.Warnf("failed to back up %s: %v", s.filepath, err)
		}
	}

	return os.WriteFile(s.filepath, data, 0600)
}

// Save writes the current config to the JSON file atomically.
func (s *Store) Save() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.save()
}

// GetConfig returns a copy of the full config.
func (s *Store) GetConfig() *domain.Config {
	s.mu.RLock()
	defer s.mu.RUnlock()

	return cloneConfig(s.config)
}

// cloneConfig returns a deep copy of a config, including the slices and maps
// that a struct assignment would share with the live configuration.
func cloneConfig(in *domain.Config) *domain.Config {
	cfg := &domain.Config{
		Servers:         make(map[string]*domain.Server, len(in.Servers)),
		Profiles:        make([]domain.RuleProfile, len(in.Profiles)),
		ActiveProfileID: in.ActiveProfileID,
		Settings:        cloneSettings(in.Settings),
	}

	for id, srv := range in.Servers {
		srvCopy := *srv
		srvCopy.APITypes = make([]domain.APIType, len(srv.APITypes))
		copy(srvCopy.APITypes, srv.APITypes)
		srvCopy.Protocols = make([]domain.ServerProtocol, len(srv.Protocols))
		copy(srvCopy.Protocols, srv.Protocols)
		if srv.Headers != nil {
			srvCopy.Headers = make(map[string]string, len(srv.Headers))
			for k, v := range srv.Headers {
				srvCopy.Headers[k] = v
			}
		}
		if srv.ProxyEnabled != nil {
			v := *srv.ProxyEnabled
			srvCopy.ProxyEnabled = &v
		}
		cfg.Servers[id] = &srvCopy
	}

	for i, p := range in.Profiles {
		cfg.Profiles[i] = domain.RuleProfile{
			ID:    p.ID,
			Name:  p.Name,
			Rules: make([]*domain.RoutingRule, 0, len(p.Rules)),
		}
		for _, rule := range p.Rules {
			cfg.Profiles[i].Rules = append(cfg.Profiles[i].Rules, cloneRule(rule))
		}
	}

	return cfg
}

// GetSettings returns a copy of the global router settings.
func (s *Store) GetSettings() domain.Settings {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneSettings(s.config.Settings)
}

// cloneSettings copies a Settings value, including the slices a struct
// assignment would share with the live config.
func cloneSettings(in domain.Settings) domain.Settings {
	out := in
	out.CORS.Origins = slices.Clone(in.CORS.Origins)
	out.Trace.Models = slices.Clone(in.Trace.Models)
	out.Trace.Servers = slices.Clone(in.Trace.Servers)
	return out
}

// GetServer returns a server by ID.
// Returns a pointer to the internal server — callers must not modify it.
// The config store is the sole writer; server fields are immutable between writes.
func (s *Store) GetServer(id string) (*domain.Server, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	srv, ok := s.config.Servers[id]
	if !ok {
		return nil, false
	}
	return srv, true
}

// GetRuleByModel returns the routing rule that owns the given incoming model
// name, from the active profile. An entry may be a wildcard pattern (`gpt-*`),
// so one rule can own a whole model family; specificity decides: an exact name
// beats any pattern that also matches it, and among patterns the most specific
// (longest) one wins — LiteLLM's wildcard router orders patterns by length for
// the same reason.
func (s *Store) GetRuleByModel(model string) (*domain.RoutingRule, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	p := s.activeProfile()
	if p == nil {
		return nil, false
	}
	var patternRule *domain.RoutingRule
	patternLen := 0
	for _, rule := range p.Rules {
		if !rule.Enabled {
			continue
		}
		for _, name := range rule.IncomingModels {
			switch {
			case name == model:
				return cloneRule(rule), true
			case len(name) > patternLen && matchModelPattern(name, model):
				patternRule, patternLen = rule, len(name)
			}
		}
	}
	if patternRule != nil {
		return cloneRule(patternRule), true
	}
	return nil, false
}

// matchModelPattern reports whether an incoming-model pattern (`gpt-*`,
// `claude-?`) names the given model. A malformed pattern matches nothing.
func matchModelPattern(pattern, model string) bool {
	if !domain.IsModelPattern(pattern) {
		return false
	}
	ok, err := path.Match(pattern, model)
	return err == nil && ok
}

// ModelNames lists the literal incoming model names the active profile routes,
// sorted and deduplicated; wildcard patterns are matching rules, not names a
// client can send, so they are left out. This feeds the client-facing
// "no routing rule for model X" answer.
func (s *Store) ModelNames() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	p := s.activeProfile()
	if p == nil {
		return nil
	}
	var out []string
	for _, rule := range p.Rules {
		if !rule.Enabled {
			continue
		}
		for _, name := range rule.IncomingModels {
			if !domain.IsModelPattern(name) && !slices.Contains(out, name) {
				out = append(out, name)
			}
		}
	}
	slices.Sort(out)
	return out
}

// AddServer adds a new server.
// cloneHeaders deep-copies a server's static header map, so a caller that keeps
// its own *domain.Server (the admin handler decodes one per request) can not
// mutate the stored config through the shared map.
func cloneHeaders(h map[string]string) map[string]string {
	if h == nil {
		return nil
	}
	out := make(map[string]string, len(h))
	for k, v := range h {
		out[k] = v
	}
	return out
}

func cloneBool(v *bool) *bool {
	if v == nil {
		return nil
	}
	out := *v
	return &out
}

func (s *Store) AddServer(srv *domain.Server) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.config.Servers[srv.ID]; exists {
		return fmt.Errorf("server %q already exists", srv.ID)
	}
	apis := make([]domain.APIType, len(srv.APITypes))
	copy(apis, srv.APITypes)
	protos := make([]domain.ServerProtocol, len(srv.Protocols))
	copy(protos, srv.Protocols)
	added := *srv
	added.APITypes = apis
	added.Protocols = protos
	added.Headers = cloneHeaders(srv.Headers)
	added.ProxyEnabled = cloneBool(srv.ProxyEnabled)
	s.config.Servers[srv.ID] = &added
	return s.save()
}

// UpdateServer updates an existing server.
func (s *Store) UpdateServer(id string, srv *domain.Server) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.config.Servers[id]; !exists {
		return fmt.Errorf("server %q not found", id)
	}
	apis := make([]domain.APIType, len(srv.APITypes))
	copy(apis, srv.APITypes)
	protos := make([]domain.ServerProtocol, len(srv.Protocols))
	copy(protos, srv.Protocols)
	updated := *srv
	updated.ID = id
	updated.APITypes = apis
	updated.Protocols = protos
	updated.Headers = cloneHeaders(srv.Headers)
	updated.ProxyEnabled = cloneBool(srv.ProxyEnabled)
	s.config.Servers[id] = &updated
	return s.save()
}

// DeleteServer removes a server.
// ErrServerReferenced marks a DeleteServer refusal: the server exists, and a
// rule names it. The admin API answers that with 409 (the operator has rules to
// fix) and a missing server with 404, so the two have to be distinguishable
// without reading a message.
var ErrServerReferenced = errors.New("server is referenced by rules")

func (s *Store) DeleteServer(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.config.Servers[id]; !exists {
		return fmt.Errorf("server %q not found", id)
	}
	// A rule left naming a deleted server answers 500 for every request on its
	// models, at request time, far from the delete that caused it.
	if refs := s.references(id); len(refs) > 0 {
		return fmt.Errorf("%w: server %q is used by %s", ErrServerReferenced, id, strings.Join(refs, "; "))
	}
	delete(s.config.Servers, id)
	return s.save()
}

// references lists the rules (in every profile, active or not) that name a
// server. Caller must hold s.mu.
func (s *Store) references(id string) []string {
	var out []string
	for _, p := range s.config.Profiles {
		for _, rule := range p.Rules {
			for _, ref := range rule.ServerRefs() {
				if ref.ID == id {
					out = append(out, fmt.Sprintf("rule %q in profile %q (%s)",
						strings.Join(rule.IncomingModels, ", "), p.Name, ref.Role))
				}
			}
		}
	}
	return out
}

// ServerReferences lists the rules that name a server, across every profile.
func (s *Store) ServerReferences(id string) []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.references(id)
}

// AuditServerRefs reports every rule that names a server the config does not
// define — the shape a hand-edited config.json takes after a server is renamed.
// Routing answers 500 for such a rule, so the operator hears about it at
// startup instead of from a client.
func (s *Store) AuditServerRefs() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var out []string
	for _, p := range s.config.Profiles {
		for _, rule := range p.Rules {
			for _, ref := range rule.ServerRefs() {
				if _, ok := s.config.Servers[ref.ID]; !ok {
					out = append(out, fmt.Sprintf("rule %q in profile %q names missing %s %q",
						strings.Join(rule.IncomingModels, ", "), p.Name, ref.Role, ref.ID))
				}
			}
		}
	}
	return out
}

// RuleCount reports how many rules a profile holds (empty id = active profile) —
// the admin API's bounds check before it refuses a rule on its contents.
func (s *Store) RuleCount(profileID string) int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	p := s.resolveProfile(profileID)
	if p == nil {
		return 0
	}
	return len(p.Rules)
}

// ProfileExists reports whether the profile with the given ID ("" = the active
// one) is defined. The admin API checks it before validating a rule body, so a
// write against a profile that does not exist answers 404 about the profile
// instead of 400 about the rule.
func (s *Store) ProfileExists(id string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.resolveProfile(id) != nil
}

// MissingServers reports the server ids a rule names that the config does not
// define — the admin API's answer to a rule written against a server that is not
// there yet.
func (s *Store) MissingServers(rule *domain.RoutingRule) []string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var out []string
	for _, ref := range rule.ServerRefs() {
		if ref.ID == "" {
			continue
		}
		if _, ok := s.config.Servers[ref.ID]; !ok {
			out = append(out, fmt.Sprintf("%s %q", ref.Role, ref.ID))
		}
	}
	return out
}

// AddRule appends a new routing rule to the active profile.
func (s *Store) AddRule(rule *domain.RoutingRule) error {
	return s.AddRuleToProfile("", rule)
}

// UpdateRule updates a rule by index in the active profile.
func (s *Store) UpdateRule(idx int, rule *domain.RoutingRule) error {
	return s.UpdateRuleInProfile("", idx, rule)
}

// DeleteRule removes a rule by index from the active profile.
func (s *Store) DeleteRule(idx int) error {
	return s.DeleteRuleFromProfile("", idx)
}

// profileByID returns the profile with the given ID, or nil if not found.
// Caller must hold s.mu (read or write).
func (s *Store) profileByID(id string) *domain.RuleProfile {
	for i := range s.config.Profiles {
		if s.config.Profiles[i].ID == id {
			return &s.config.Profiles[i]
		}
	}
	return nil
}

// resolveProfile returns the profile to operate on: the active profile when
// id is empty, otherwise the profile with that ID (nil if not found).
// Caller must hold s.mu (read or write).
func (s *Store) resolveProfile(id string) *domain.RuleProfile {
	if id == "" {
		return s.activeProfile()
	}
	return s.profileByID(id)
}

// activeProfile returns the profile pointed to by ActiveProfileID, falling
// back to Profiles[0] when the ID is unknown or empty. Caller must hold s.mu
// (read or write). Returns nil only if Profiles is empty, which the
// len(Profiles) >= 1 invariant prevents.
func (s *Store) activeProfile() *domain.RuleProfile {
	if p := s.profileByID(s.config.ActiveProfileID); p != nil {
		return p
	}
	if len(s.config.Profiles) == 0 {
		return nil
	}
	return &s.config.Profiles[0]
}

// GetActiveProfileID returns the ID of the active profile.
func (s *Store) GetActiveProfileID() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.config.ActiveProfileID
}

// GetActiveRules returns a deep copy of the active profile's rules.
func (s *Store) GetActiveRules() []*domain.RoutingRule {
	rules, _ := s.GetRules("")
	return rules
}

// GetRules returns a deep copy of the rules of the profile with the given ID.
// An empty ID selects the active profile.
func (s *Store) GetRules(id string) ([]*domain.RoutingRule, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	p := s.resolveProfile(id)
	if p == nil {
		return nil, fmt.Errorf("profile %q not found", id)
	}
	out := make([]*domain.RoutingRule, 0, len(p.Rules))
	for _, rule := range p.Rules {
		out = append(out, cloneRule(rule))
	}
	return out, nil
}

// AddRuleToProfile appends a rule to the profile with the given ID
// (empty = active profile).
func (s *Store) AddRuleToProfile(id string, rule *domain.RoutingRule) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	p := s.resolveProfile(id)
	if p == nil {
		return fmt.Errorf("profile %q not found", id)
	}
	p.Rules = append(p.Rules, cloneRule(rule))
	return s.save()
}

// UpdateRuleInProfile updates a rule by index in the profile with the given
// ID (empty = active profile).
func (s *Store) UpdateRuleInProfile(id string, idx int, rule *domain.RoutingRule) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	p := s.resolveProfile(id)
	if p == nil {
		return fmt.Errorf("profile %q not found", id)
	}
	if idx < 0 || idx >= len(p.Rules) {
		return fmt.Errorf("rule index %d out of range", idx)
	}
	p.Rules[idx] = cloneRule(rule)
	return s.save()
}

// DeleteRuleFromProfile removes a rule by index from the profile with the
// given ID (empty = active profile).
func (s *Store) DeleteRuleFromProfile(id string, idx int) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	p := s.resolveProfile(id)
	if p == nil {
		return fmt.Errorf("profile %q not found", id)
	}
	if idx < 0 || idx >= len(p.Rules) {
		return fmt.Errorf("rule index %d out of range", idx)
	}
	p.Rules = append(p.Rules[:idx], p.Rules[idx+1:]...)
	return s.save()
}

// GetProfiles returns a deep copy of all profiles.
func (s *Store) GetProfiles() []domain.RuleProfile {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make([]domain.RuleProfile, len(s.config.Profiles))
	for i, p := range s.config.Profiles {
		out[i] = domain.RuleProfile{
			ID:    p.ID,
			Name:  p.Name,
			Rules: make([]*domain.RoutingRule, 0, len(p.Rules)),
		}
		for _, rule := range p.Rules {
			out[i].Rules = append(out[i].Rules, cloneRule(rule))
		}
	}
	return out
}

// AddProfile creates a new profile. Its ID is set to name. copyFromActive
// clones the active profile's rules into the new profile. The new profile is
// not activated. Returns the new profile's ID.
func (s *Store) AddProfile(name string, copyFromActive bool) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if name == "" {
		return "", fmt.Errorf("profile name is required")
	}
	for _, p := range s.config.Profiles {
		if p.Name == name || p.ID == name {
			return "", fmt.Errorf("profile %q already exists", name)
		}
	}

	p := domain.RuleProfile{ID: name, Name: name, Rules: make([]*domain.RoutingRule, 0)}
	if copyFromActive {
		if active := s.activeProfile(); active != nil {
			for _, rule := range active.Rules {
				p.Rules = append(p.Rules, cloneRule(rule))
			}
		}
	}
	s.config.Profiles = append(s.config.Profiles, p)
	return p.ID, s.save()
}

// RenameProfile changes a profile's display name. The ID is unchanged.
func (s *Store) RenameProfile(id, name string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if name == "" {
		return fmt.Errorf("profile name is required")
	}
	for i := range s.config.Profiles {
		if s.config.Profiles[i].ID != id {
			continue
		}
		for _, p := range s.config.Profiles {
			if p.ID != id && (p.Name == name || p.ID == name) {
				return fmt.Errorf("profile %q already exists", name)
			}
		}
		s.config.Profiles[i].Name = name
		return s.save()
	}
	return fmt.Errorf("profile %q not found", id)
}

// DeleteProfile removes a profile. The last remaining profile cannot be
// deleted. If the active profile is deleted, the first remaining profile
// becomes active.
func (s *Store) DeleteProfile(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	idx := -1
	for i := range s.config.Profiles {
		if s.config.Profiles[i].ID == id {
			idx = i
			break
		}
	}
	if idx == -1 {
		return fmt.Errorf("profile %q not found", id)
	}
	if len(s.config.Profiles) == 1 {
		return fmt.Errorf("cannot delete the only profile")
	}

	s.config.Profiles = append(s.config.Profiles[:idx], s.config.Profiles[idx+1:]...)
	if s.config.ActiveProfileID == id {
		s.config.ActiveProfileID = s.config.Profiles[0].ID
	}
	return s.save()
}

// SetActiveProfile sets the active profile by ID.
func (s *Store) SetActiveProfile(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for i := range s.config.Profiles {
		if s.config.Profiles[i].ID == id {
			s.config.ActiveProfileID = id
			return s.save()
		}
	}
	return fmt.Errorf("profile %q not found", id)
}

// cloneRule returns a deep copy of a RoutingRule with fresh slices.
func cloneRule(rule *domain.RoutingRule) *domain.RoutingRule {
	cpy := &domain.RoutingRule{
		TargetModel:   rule.TargetModel,
		ServerID:      rule.ServerID,
		NumRetries:    rule.NumRetries,
		Enabled:       rule.Enabled,
		ContextWindow: rule.ContextWindow,
		Router:        rule.Router,
		Convert:       rule.Convert,
		Balance:       rule.Balance,
	}
	if rule.Jev != nil {
		jev := *rule.Jev
		if rule.Jev.Candidates != nil {
			jev.Candidates = make([]domain.JevCandidate, len(rule.Jev.Candidates))
			copy(jev.Candidates, rule.Jev.Candidates)
			for i := range jev.Candidates {
				jev.Candidates[i].Vision = cloneBool(rule.Jev.Candidates[i].Vision)
				jev.Candidates[i].Enabled = cloneBool(rule.Jev.Candidates[i].Enabled)
			}
		}
		cpy.Jev = &jev
	}
	if rule.IncomingModels != nil {
		cpy.IncomingModels = make([]string, len(rule.IncomingModels))
		copy(cpy.IncomingModels, rule.IncomingModels)
	}
	if rule.Fallbacks != nil {
		cpy.Fallbacks = make([]domain.FallbackEntry, len(rule.Fallbacks))
		copy(cpy.Fallbacks, rule.Fallbacks)
		for i := range cpy.Fallbacks {
			cpy.Fallbacks[i].Enabled = cloneBool(rule.Fallbacks[i].Enabled)
		}
	}
	if rule.FallbackServerIDs != nil {
		cpy.FallbackServerIDs = make([]string, len(rule.FallbackServerIDs))
		copy(cpy.FallbackServerIDs, rule.FallbackServerIDs)
	}
	return cpy
}

// migrateLegacy upgrades pre-profile configs before unmarshal: converts old
// "api_type": "openai" server fields to "api_types": ["openai"], and a legacy
// top-level "rules" array into a "profiles" array holding a single "default"
// profile (the new struct has no "rules" field, so without this the rules
// would silently drop). No-op when the input isn't a JSON object or nothing
// legacy is present.
func migrateLegacy(data []byte) []byte {
	var raw map[string]any
	if json.Unmarshal(data, &raw) != nil {
		return data
	}

	changed := false

	if servers, ok := raw["servers"].(map[string]any); ok {
		for _, srvVal := range servers {
			srv, ok := srvVal.(map[string]any)
			if !ok {
				continue
			}
			if oldType, has := srv["api_type"]; has {
				if str, ok := oldType.(string); ok {
					srv["api_types"] = []string{str}
					delete(srv, "api_type")
					changed = true
				}
			}
		}
	}

	if _, has := raw["profiles"]; !has {
		if rules, has := raw["rules"]; has {
			raw["profiles"] = []any{
				map[string]any{
					"id":    "default",
					"name":  "default",
					"rules": rules,
				},
			}
			raw["active_profile_id"] = "default"
			delete(raw, "rules")
			changed = true
		}
	}

	if !changed {
		return data
	}

	out, _ := json.MarshalIndent(raw, "", "  ")
	return out
}
