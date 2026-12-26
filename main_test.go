package main

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"llm-api-router/config"
	"llm-api-router/domain"
)

// The admin GUI is one embedded file, so a GUI test is a text assertion on that
// source. These three pin the protocol-conversion surface: an operator must be
// able to declare which endpoints a backend natively serves (an empty declaration
// is exactly what keeps a server byte-for-byte passthrough, so the control, its
// reset on add and its restore on edit are the feature), a form save must not
// erase the fields it does not render, and a converted request must show its edge
// and its notes in Recent Requests.

func guiSource(t *testing.T) string {
	t.Helper()
	b, err := staticFS.ReadFile("admin/static/index.html")
	if err != nil {
		t.Fatalf("read embedded GUI: %v", err)
	}
	return string(b)
}

// funcBody returns the text of a top-level function, from its signature to the
// closing brace at column 0 — enough to assert on what a function does without
// pinning its whole formatting.
func funcBody(t *testing.T, src, signature string) string {
	t.Helper()
	i := strings.Index(src, signature)
	if i < 0 {
		t.Fatalf("%s not in the GUI source", signature)
	}
	end := strings.Index(src[i:], "\n}")
	if end < 0 {
		t.Fatalf("%s has no closing brace", signature)
	}
	return src[i : i+end]
}

func TestGUIServerFormEditsProtocols(t *testing.T) {
	src := guiSource(t)

	for _, id := range []string{"server-proto-chat", "server-proto-messages",
		"server-proto-responses", "server-proto-completions"} {
		if !strings.Contains(src, `id="`+id+`"`) {
			t.Errorf("the server form has no %s input — an operator can not declare the endpoints a backend serves", id)
		}
	}
	// Empty means "undeclared = passthrough"; a control whose empty state is a
	// behavior change has to say so, or an operator clears it by accident.
	if i := strings.Index(src, "server-proto-chat"); i < 0 ||
		!strings.Contains(src[max(0, i-400):i], "pass through") {
		t.Error("the endpoints control does not state that an empty declaration means passthrough")
	}

	save := funcBody(t, src, "function getServerProtocols()")
	for _, want := range []string{"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"} {
		if !strings.Contains(save, want) {
			t.Errorf("getServerProtocols does not offer %s", want)
		}
	}
	// `state` has no control (nothing reads it at runtime yet), so a save must
	// carry the config-declared flag over per path — a rebuild from the checkboxes
	// alone would silently erase it.
	if !strings.Contains(save, "state:") || !strings.Contains(save, "editingServer") {
		t.Error("getServerProtocols rebuilds protocols from the checkboxes and drops the `state` flag")
	}

	if !strings.Contains(funcBody(t, src, "async function saveServer()"), "protocols: getServerProtocols()") {
		t.Error("saveServer never sends protocols, so a declaration can not be created from the GUI")
	}
	for _, fn := range []string{"function openServerModal(", "function editServer("} {
		body := funcBody(t, src, fn)
		if !strings.Contains(body, "setServerProtocols(") {
			t.Errorf("%s does not set the endpoint checkboxes (add keeps the previous server's marks, edit shows none)", fn)
		}
	}
}

func TestGUIServerFormPreservesUnmanagedFields(t *testing.T) {
	body := funcBody(t, guiSource(t), "async function saveServer()")
	if !strings.Contains(body, "Object.assign({}, editingServer,") {
		t.Error("saveServer rebuilds the server from its inputs, erasing every field the form does not render")
	}
}

// `insecure_tls` is a per-server decision about that server's own certificate, so
// the form has to offer it per server — and a checkbox that saveServer never
// sends is a control that lies: the save would report the flag as off.
func TestGUIServerFormEditsTLSControls(t *testing.T) {
	src := guiSource(t)
	for _, id := range []string{"server-insecure-tls", "server-tls-ca"} {
		if !strings.Contains(src, `id="`+id+`"`) {
			t.Errorf("the server form has no %s control", id)
		}
	}
	for _, fn := range []string{"async function saveServer()", "async function editServer(id)"} {
		body := funcBody(t, src, fn)
		for _, field := range []string{"insecure_tls", "tls_ca_cert"} {
			if !strings.Contains(body, field) {
				t.Errorf("%s does not carry %s", fn, field)
			}
		}
	}
}

// The rule dialog is the same machine with more unmanaged fields: a rule's
// num_retries and convert, a fallback's convert and context_window, and a jev
// candidate's convert have no control in the form, so a GUI save of a rule
// edited in config.json must carry them over — and a rule row's identity is its
// server id, so reordering the pool does not shift conversion settings onto the
// neighbour that moved into the slot.
func TestGUIRuleFormPreservesUnmanagedFields(t *testing.T) {
	src := guiSource(t)
	save := funcBody(t, src, "async function saveRule()")
	if !strings.Contains(save, "mergeRule(editingRule, data)") {
		t.Error("saveRule PUTs the fields its inputs set and nothing else, erasing num_retries/convert")
	}
	if !strings.Contains(src, "async function editRule(idx)") ||
		!strings.Contains(funcBody(t, src, "async function editRule(idx)"), "editingRule = r") {
		t.Error("editRule never records the rule it opened, so a merge has nothing to merge into")
	}
	merge := funcBody(t, src, "function mergeRule(existing, data)")
	if !strings.Contains(merge, "Object.assign({}, existing, data)") {
		t.Error("mergeRule does not let the form's values override the stored rule")
	}
	rows := funcBody(t, src, "function mergeRows(rows, previous)")
	if !strings.Contains(rows, "p.server_id === row.server_id") {
		t.Error("mergeRows aligns rows by position, so reordering a pool shifts convert/context_window")
	}
}

func TestGUIMergeRowsConsumesDuplicateMatchesOnce(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node is not available for the GUI behavior test")
	}
	merge := funcBody(t, guiSource(t), "function mergeRows(rows, previous)") + "\n}"
	script := merge + `
const previous = [
  {server_id: 'a', convert: 'first-a'},
  {server_id: 'b', convert: 'b'},
  {server_id: 'a', convert: 'second-a'}
];
const rows = [
  {server_id: 'a', target_model: 'new-a-first'},
  {server_id: 'a', target_model: 'new-a-second'},
  {server_id: 'b', target_model: 'new-b'}
];
process.stdout.write(JSON.stringify(mergeRows(rows, previous)));
`
	output, err := exec.Command(node, "-e", script).CombinedOutput()
	if err != nil {
		t.Fatalf("run mergeRows: %v\n%s", err, output)
	}
	var got []struct {
		Convert string `json:"convert"`
	}
	if err := json.Unmarshal(output, &got); err != nil {
		t.Fatalf("decode mergeRows output: %v\n%s", err, output)
	}
	want := []string{"first-a", "second-a", "b"}
	if len(got) != len(want) {
		t.Fatalf("merged rows = %d, want %d: %s", len(got), len(want), output)
	}
	for i := range want {
		if got[i].Convert != want[i] {
			t.Errorf("row %d convert = %q, want %q; duplicate ids must consume distinct stored rows: %s", i, got[i].Convert, want[i], output)
		}
	}
}

func TestGUIStaticRuleClearsJev(t *testing.T) {
	save := funcBody(t, guiSource(t), "async function saveRule()")
	if !strings.Contains(save, "data.router = ''") || !strings.Contains(save, "data.jev = null") {
		t.Error("saveRule's static branch leaves the previous jev config merged back into the rule")
	}
}

// A disabled fallback could not be re-enabled from the rule dialog: getFallbacks
// only wrote `enabled` when the checkbox was OFF, so a checked box emitted no key
// at all - and mergeRows merges the form row INTO the stored one
// (Object.assign({}, stored, form)), where a missing key keeps the stored value.
// The saved `enabled: false` therefore survived every re-save and the toggle
// appeared to do nothing. The form must emit the checkbox state explicitly; the
// same hole existed for jev candidates.
func TestGUIEnableTogglesAreExplicit(t *testing.T) {
	src := guiSource(t)
	fb := funcBody(t, src, "function getFallbacks()")
	if !strings.Contains(fb, "fb.enabled = enabledChk.checked") {
		t.Error("getFallbacks does not emit the fallback checkbox state explicitly; a re-checked box keeps the stored enabled:false through mergeRows")
	}
	jev := funcBody(t, src, "function getJevCandidates()")
	if !strings.Contains(jev, "c.enabled = row.querySelector('.jev-enabled').checked") {
		t.Error("getJevCandidates does not emit the candidate checkbox state explicitly")
	}
}

// A client-supplied X-Request-ID is stored in the metrics ring and rendered
// into a title attribute: esc() does not escape quotes, so a crafted id
// breaks out of the attribute into stored XSS. Attribute interpolations use
// escAttr; inline handlers embed data in JS string literals, where
// HTML-escaping is not JS-escaping (&#39; decodes back to a quote before the
// script runs), so they use escJS.
func TestGUIEscapesUntrustedAttributeAndJSContexts(t *testing.T) {
	src := guiSource(t)
	if !strings.Contains(src, `title="request id: ${escAttr(r.request_id`) {
		t.Error("request id is rendered into a title attribute with esc() - a client-supplied id can break out of it")
	}
	if !strings.Contains(src, "function escJS(") {
		t.Fatal("no escJS helper for inline-handler string literals")
	}
	for _, want := range []string{
		`onclick="editServer('${escJS(s.id)}')"`,
		`onclick="deleteServer('${escJS(s.id)}')"`,
		`onclick="toggleTraceEntry(this,'${escJS(e.id)}')"`,
	} {
		if !strings.Contains(src, want) {
			t.Errorf("inline handler embeds data with HTML-only escaping: missing %s", want)
		}
	}
}

// A config-declared protocol path outside the four checkbox controls (a root
// /messages, say) must survive a GUI save, or the declaration silently
// changes conversion behavior.
func TestGUIServerProtocolsKeepUnmanagedPaths(t *testing.T) {
	save := funcBody(t, guiSource(t), "function getServerProtocols()")
	if !strings.Contains(save, "if (!known.has(p.path))") {
		t.Error("getServerProtocols drops config-declared paths outside the checkbox list")
	}
}

func TestGUITokenKeyIsPlain(t *testing.T) {
	if !strings.Contains(guiSource(t), "const TOKEN_KEY = 'llm-admin-token'") {
		t.Error("TOKEN_KEY is not the plain storage key")
	}
}

func TestGUIShowsConversion(t *testing.T) {
	src := guiSource(t)
	i := strings.Index(src, "r.convert_notes")
	if i < 0 {
		t.Fatal("a converted request reports nothing in Recent Requests")
	}
	window := src[max(0, i-600) : i+300]
	for _, want := range []string{"r.convert", "convert_notes"} {
		if !strings.Contains(window, want) {
			t.Errorf("the conversion pill shows neither %q", want)
		}
	}
	if !strings.Contains(window, "escAttr(") {
		t.Error("the conversion notes go into a title attribute unescaped")
	}
}

// The Metrics tab stacked four 17-column summary tables on top of each other, so
// answering "which replica is dying" meant scrolling past three tables nobody
// asked about. One selector shows one group (and all four stay one click away),
// and the choice is persisted like the language choice, because an operator who
// lives on one group should not re-pick it every reload.
func TestGUISummaryViewSwitcher(t *testing.T) {
	src := guiSource(t)
	if !strings.Contains(src, `id="summary-select"`) {
		t.Error("the Metrics tab has no summary view selector")
	}
	// Every group's heading AND its table must be taggable: hiding the heading
	// alone leaves a title over an empty box, hiding the table alone leaves a
	// bare heading.
	for _, group := range []string{"server", "model", "target", "class"} {
		if n := strings.Count(src, `data-summary="`+group+`"`); n != 2 {
			t.Errorf("summary group %q is tagged on %d elements, want 2 (heading and table)", group, n)
		}
	}
	if !strings.Contains(src, "localStorage.setItem(SUMMARY_KEY") ||
		!strings.Contains(src, "localStorage.getItem(SUMMARY_KEY") {
		t.Error("the chosen summary view is not persisted")
	}
	// The poll re-renders every 3s; a view that is not re-applied after a render
	// flickers the hidden groups back in.
	i := strings.Index(src, "function setSummaryView")
	if i < 0 {
		t.Fatal("the GUI has no setSummaryView")
	}
	if !strings.Contains(src[i:i+700], "data-summary") {
		t.Error("setSummaryView does not toggle the tagged elements")
	}
}

// Recent Requests rows are correlated with the client's own logs by request id,
// and the row is built by concatenation — an unescaped value lands in a title
// attribute verbatim.
func TestGUIShowsRequestID(t *testing.T) {
	src := guiSource(t)
	i := strings.Index(src, "request id:")
	if i < 0 {
		t.Fatal("a recent request carries no request id, so a client cannot quote one")
	}
	if !strings.Contains(src[i:i+120], "escAttr(r.request_id") {
		t.Errorf("the request id is not rendered/escaped: %s", src[i:i+120])
	}
}

// A server in its rate-limit cooldown is skipped by the router while the health
// probe still calls it healthy — without a third state the GUI shows a healthy
// server that answers nothing, and the reason (a 401 key problem, a 429 hint)
// never reaches the operator.
func TestGUIShowsCooldown(t *testing.T) {
	src := guiSource(t)
	i := strings.Index(src, "cooldown_seconds")
	if i < 0 {
		t.Fatal("the servers table never reports a rate-limit cooldown")
	}
	window := src[i-400 : min(i+400, len(src))]
	for _, want := range []string{"cooldown_reason", "esc("} {
		if !strings.Contains(window, want) {
			t.Errorf("the cooldown tag lacks %s", want)
		}
	}
}

// The admin API serves every backend's api_key and rewrites the routing config,
// and /metrics quotes the traffic it saw. Both are gated behind a bearer token:
// ADMIN_TOKEN unset = open (an existing deployment keeps working untouched),
// ADMIN_TOKEN set = every data-bearing route needs it. The GUI shell stays open
// so it can ask for the token.
func TestTokenGuardRequiresBearer(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })

	guarded := tokenGuard("s3cret", ok)
	for _, tc := range []struct {
		name   string
		header string
		want   int
	}{
		{"absent", "", http.StatusUnauthorized},
		{"wrong scheme", "Basic s3cret", http.StatusUnauthorized},
		{"wrong token", "Bearer nope", http.StatusUnauthorized},
		{"right token", "Bearer s3cret", http.StatusOK},
	} {
		req := httptest.NewRequest(http.MethodGet, "/admin/api/servers", nil)
		if tc.header != "" {
			req.Header.Set("Authorization", tc.header)
		}
		w := httptest.NewRecorder()
		guarded.ServeHTTP(w, req)
		if got := w.Result().StatusCode; got != tc.want {
			t.Errorf("%s: status %d, want %d", tc.name, got, tc.want)
		}
	}

	// Unset token = feature off, and off must mean off: no header, no 401.
	w := httptest.NewRecorder()
	tokenGuard("", ok).ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("empty ADMIN_TOKEN must leave the API open, got %d", got)
	}
}

// A replica under a load balancer must be pulled out of the pool the moment it
// starts draining, so the balancer stops feeding it new generations while the
// drain finishes the ones it accepted.
func TestReadinessReportsDrain(t *testing.T) {
	var rs readyState
	w := httptest.NewRecorder()
	rs.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if got := w.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("ready: status %d, want 200", got)
	}

	rs.SetDraining(true)
	w = httptest.NewRecorder()
	rs.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if got := w.Result().StatusCode; got != http.StatusServiceUnavailable {
		t.Fatalf("draining: status %d, want 503 (the balancer must pull the replica)", got)
	}
}

// `/health` is the path the rest of this ecosystem answers and probes: llama.cpp
// (public, no api_key), vLLM, SGLang, audio.cpp and llama-swap all serve it,
// LiteLLM names it its health path, and opencode's vLLM provider plugin asks it
// before it will read /v1/models. /readyz already gives the honest answer, so
// /health is a second name on the same handler — and the pin is on the wiring,
// because a unit test of readyState cannot see which paths the server routes.
func TestHealthIsTheReadinessAlias(t *testing.T) {
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatalf("read main.go: %v", err)
	}
	routed := false
	for _, line := range strings.Split(string(src), "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, `mux.Handle("/health"`) {
			continue
		}
		routed = true
		if !strings.Contains(trimmed, "&ready)") {
			t.Errorf("/health is not wired to the readiness handler: %s", trimmed)
		}
	}
	if !routed {
		t.Fatal(`main.go routes nothing at /health — the conventional liveness path answers 404`)
	}

	var rs readyState
	mux := http.NewServeMux()
	mux.Handle("/readyz", &rs)
	mux.Handle("/health", &rs)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	status := func(path string) int {
		t.Helper()
		resp, err := srv.Client().Get(srv.URL + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		defer func() { _ = resp.Body.Close() }()
		return resp.StatusCode
	}
	for _, path := range []string{"/health", "/readyz"} {
		if got := status(path); got != http.StatusOK {
			t.Errorf("GET %s before the signal: status %d, want 200", path, got)
		}
	}
	rs.SetDraining(true)
	for _, path := range []string{"/health", "/readyz"} {
		if got := status(path); got != http.StatusServiceUnavailable {
			t.Errorf("GET %s while draining: status %d, want 503", path, got)
		}
	}
}

// The router's own view of its backends — who is healthy, who is cooling down
// and for how long — lives in memory and is visible in the GUI. A Prometheus
// scrape has to see it too, or the alerting layer is blind to exactly the state
// that decides where traffic goes.
// The metrics view has to show what the client-facing rate limit shed: those
// requests reach no backend, so they appear in no per-model table, and an
// operator with a stalled agent loop sees an idle router.
func TestGUIShowsInboundDenials(t *testing.T) {
	src := guiSource(t)
	for _, want := range []string{
		`id="inbound-denied"`,
		`data.inbound_denied`,
	} {
		if !strings.Contains(src, want) {
			t.Errorf("the metrics tab is missing %s", want)
		}
	}
}

func TestServerStateMetricsEscapesServerID(t *testing.T) {
	health := config.NewHealthTracker(nil, time.Hour, nil)
	rl := config.NewRateLimiter(5, time.Minute, 5*time.Minute)
	servers := map[string]*domain.Server{
		`bad"id`:      {ID: `bad"id`},
		"line\nbreak": {ID: "line\nbreak"},
	}
	out := serverStateMetrics(health, rl, servers, 0)
	if strings.Contains(out, `server="bad"id"`) {
		t.Errorf("unescaped quote breaks the label: %s", out)
	}
	if !strings.Contains(out, `server="bad\"id"`) {
		t.Errorf("quote must be escaped: %s", out)
	}
	if strings.Contains(out, "line\nbreak") {
		t.Errorf("raw newline in a label value: %s", out)
	}
}

func TestServerStateMetricsRendersHealth(t *testing.T) {
	store, err := config.NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	for _, id := range []string{"s1", "s2"} {
		if err := store.AddServer(&domain.Server{ID: id, Name: id, URL: "http://x"}); err != nil {
			t.Fatalf("AddServer: %v", err)
		}
	}
	health := config.NewHealthTracker(store, time.Hour, nil)
	health.Start()
	defer health.Stop()
	health.MarkUnhealthy("s2")

	rl := config.NewRateLimiter(5, time.Minute, 5*time.Minute)
	rl.RecordFailure("s1", http.StatusTooManyRequests, 30*time.Second)

	limiter := config.NewInboundLimiter(domain.InboundSettings{RPS: 1, Burst: 1})
	for range 3 {
		limiter.Allow("1.2.3.4") // one fits, two are shed
	}

	out := serverStateMetrics(health, rl, store.GetConfig().Servers, limiter.Denied())
	for _, want := range []string{
		`llm_router_server_healthy{server="s1"} 1`,
		`llm_router_server_healthy{server="s2"} 0`,
		`llm_router_inbound_denied_total 2`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if !strings.Contains(out, `llm_router_server_cooldown_seconds{server="s1"} 30`) {
		t.Errorf("cooldown not reported (want ~30s for s1):\n%s", out)
	}
	if strings.Contains(out, `llm_router_server_cooldown_seconds{server="s2"}`) {
		t.Errorf("a server that is not cooling down must not report a cooldown:\n%s", out)
	}
}

// A rule can balance across a pool of interchangeable backends, and the GUI is
// the only place an operator can express it: the dialog needs the mode select,
// the per-member weight it renumbers, and the table a place to show the pool —
// a rule that balances is a rule whose "fallbacks" are traffic targets, not a
// rescue chain, and nothing in the row says that unless the tag does.
func TestGUIEditsBalanceAndWeight(t *testing.T) {
	src := guiSource(t)
	for _, want := range []string{
		`id="rule-balance"`,
		`value="round-robin"`,
		`value="least-connections"`,
		`className = 'fb-weight'`,
		`fb.weight`,
		`r.balance === 'least-connections'`,
		`data.balance`,
	} {
		if !strings.Contains(src, want) {
			t.Errorf("the rule dialog is missing %s", want)
		}
	}
	// Weight is a capacity number in both pool modes, so the dialog must not dim
	// it for least-connections and the tag must say what it buys there.
	if !strings.Contains(src, `w.style.opacity = pool ? '1' : '0.35'`) {
		t.Error("the weight input is still dimmed for least-connections")
	}
	if !strings.Contains(src, "load per slot (weight = capacity)") {
		t.Error("the least-connections tag does not state that weight counts there")
	}
}

// `/admin/api/version` matches the mux as its own (exact) pattern, so its guard
// is a separate call site from the /admin/api/ prefix — one mux.Handle line that
// forgets tokenGuard turns the version endpoint into a hole in an ADMIN_TOKEN
// deployment. The pin is on the wiring itself, because a unit test of
// tokenGuard's behavior cannot see which routes the server actually guards.
func TestAllAdminRoutesAreGuarded(t *testing.T) {
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatalf("read main.go: %v", err)
	}
	routed := 0
	for _, line := range strings.Split(string(src), "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, `mux.Handle("/admin/api`) {
			continue
		}
		routed++
		if !strings.Contains(line, "tokenGuard(adminToken,") {
			t.Errorf("admin route without a token guard: %s", trimmed)
		}
	}
	if routed < 2 {
		t.Fatalf("found %d admin routes in main.go — the file no longer wires them the way this test reads it", routed)
	}
}

// The drain bound has to fit the traffic: 10s is right for an API that answers
// in milliseconds and cuts a five-minute generation in half. /readyz already
// pulls the replica out of the pool the moment the signal lands, so the drain is
// free to be generous — it just has to be the operator's call.
func TestDrainTimeoutConfigurable(t *testing.T) {
	for _, tc := range []struct {
		env  string
		want time.Duration
	}{
		{"", 10 * time.Second},
		{"5m", 5 * time.Minute},
		{"0s", 0},
		{"nonsense", 10 * time.Second},
	} {
		t.Setenv("DRAIN_TIMEOUT", tc.env)
		if got := drainTimeout(); got != tc.want {
			t.Errorf("DRAIN_TIMEOUT=%q → %v, want %v", tc.env, got, tc.want)
		}
	}
}

// A `-port` flag next to the `PORT` env var: a container sets the env, a person
// running the binary once types the flag. The flag wins, because it is the more
// specific statement about this run.
func TestListenPortFlagBeatsEnv(t *testing.T) {
	for _, tc := range []struct {
		flag string
		env  string
		want string
	}{
		{"", "", "8080"},
		{"", "9090", "9090"},
		{"7070", "9090", "7070"},
		{"7070", "", "7070"},
	} {
		t.Setenv("PORT", tc.env)
		if got := listenPort(tc.flag); got != tc.want {
			t.Errorf("-port=%q PORT=%q → %q, want %q", tc.flag, tc.env, got, tc.want)
		}
	}
}

// `-host` is the listen address's other half: every interface by default, and a
// loopback-only bind one flag away for a box that should not be reachable.
func TestListenHostDefaultsToEveryInterface(t *testing.T) {
	for _, tc := range []struct{ flag, want string }{
		{"", "0.0.0.0"},
		{"127.0.0.1", "127.0.0.1"},
		{"::", "::"},
	} {
		if got := listenHost(tc.flag); got != tc.want {
			t.Errorf("-host=%q → %q, want %q", tc.flag, got, tc.want)
		}
	}
	// An IPv6 host has to be bracketed for the address to parse, which is what
	// net.JoinHostPort does and what the string join would get wrong.
	if got := net.JoinHostPort(listenHost("::"), "8080"); got != "[::]:8080" {
		t.Errorf("IPv6 address %q, want [::]:8080", got)
	}
}

// TLS is the router terminating it itself, so a half-set pair is a typo with a
// certificate in it: refuse at startup with the flag's name in the message,
// rather than bind and fail the first handshake.
func TestTLSPair(t *testing.T) {
	dir := t.TempDir()
	cert := filepath.Join(dir, "cert.pem")
	key := filepath.Join(dir, "key.pem")
	for _, p := range []string{cert, key} {
		if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	if c, k, err := tlsPair("", ""); err != nil || c != "" || k != "" {
		t.Errorf("both empty → (%q, %q, %v), want TLS off", c, k, err)
	}
	_, _, err := tlsPair(cert, "")
	if err == nil || !strings.Contains(err.Error(), "-tls-key") {
		t.Errorf("cert without key → %v, want an error naming -tls-key", err)
	}
	_, _, err = tlsPair("", key)
	if err == nil || !strings.Contains(err.Error(), "-tls-cert") {
		t.Errorf("key without cert → %v, want an error naming -tls-cert", err)
	}
	_, _, err = tlsPair(filepath.Join(dir, "nope.pem"), key)
	if err == nil || !strings.Contains(err.Error(), "nope.pem") {
		t.Errorf("missing cert → %v, want an error naming the path", err)
	}
	c, k, err := tlsPair(cert, key)
	if err != nil || c != cert || k != key {
		t.Errorf("both set → (%q, %q, %v), want the paths back", c, k, err)
	}
}

// The client-facing edge is where a browser client gets permission to read the
// routing headers and where a runaway agent loop gets a 429 — so both middlewares
// have to be on the path a request actually takes, and off the path the admin
// console takes (a limiter there is how an operator locks themselves out of the
// console during the incident they are logging into it to fix).
func TestRoutedEndpointsCarryClientMiddlewares(t *testing.T) {
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatalf("read main.go: %v", err)
	}
	source := string(src)
	for _, route := range []string{`mux.Handle("/v1/", apiHandler)`, `mux.Handle("/v2/", apiHandler)`,
		`mux.Handle("/tts", apiHandler)`, `mux.Handle("/audio/", apiHandler)`} {
		if !strings.Contains(source, route) {
			t.Errorf("main.go no longer routes %s through the wrapped handler", route)
		}
	}
	for _, mw := range []string{"limiter := config.NewInboundLimiter(s.Inbound)",
		"h = limiter.Middleware(h)", "e.limiter.Store(limiter)", "h = config.NewCORS(s.CORS).Middleware(h)"} {
		if !strings.Contains(source, mw) {
			t.Errorf("main.go lost a client-edge middleware: %s", mw)
		}
	}
	if strings.Contains(source, `tokenGuard(adminToken, apiHandler)`) {
		t.Error("the admin console must not pass through the client rate limiter")
	}
}

// Averages hide the tail, and the tail is what pages. The summary buckets the
// Prometheus scrape already uses are what the GUI's percentile column reads.
func TestGUIShowsLatencyPercentiles(t *testing.T) {
	src, err := fs.ReadFile(staticFS, "admin/static/index.html")
	if err != nil {
		t.Fatalf("read embedded GUI: %v", err)
	}
	source := string(src)
	for _, want := range []string{
		"function percentile(buckets, q)",
		"latency_ms_buckets",
		"data-col=\"p95\"",
		"${pcell}",
	} {
		if !strings.Contains(source, want) {
			t.Errorf("the GUI lost %q", want)
		}
	}
	// The bounds are a Go list; the GUI copy has to say where it came from.
	if !strings.Contains(source, "domain.LatencyBucketsMs") {
		t.Error("the GUI's bucket bounds lost their pointer to the Go list they mirror")
	}
}

// The client edge is assembled from settings once, so a config reload has to
// rebuild it: an operator who raises settings.inbound.rps in config.json and hits
// POST /admin/api/config/reload (the GUI's natural apply) must not be editing a
// file that nothing reads any more.
func TestClientEdgeFollowsConfigReload(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	write := func(rps float64) {
		body := fmt.Sprintf(`{"servers":{},"profiles":[{"id":"default","name":"default",`+
			`"rules":[]}],"active_profile_id":"default",`+
			`"settings":{"inbound":{"rps":%g,"burst":1,"per_ip":true}}}`, rps)
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatalf("write config: %v", err)
		}
	}
	write(0)
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	inner := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	edge := newClientEdge(store, inner)

	denied := func() bool {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		req.RemoteAddr = "203.0.113.7:4444"
		w := httptest.NewRecorder()
		edge.ServeHTTP(w, req)
		return w.Result().StatusCode == http.StatusTooManyRequests
	}
	if denied() {
		t.Fatal("rps 0 must be unlimited (no limiter built)")
	}

	write(1)
	if err := store.Load(); err != nil {
		t.Fatalf("reload: %v", err)
	}
	edge.Rebuild()
	if first, second := denied(), denied(); first || !second {
		t.Errorf("after a reload the limiter is not in force: first allowed=%v second allowed=%v, "+
			"want the bucket's one token spent on the first request and the second denied", !first, !second)
	}
}

func TestClientEdgeDeniedConcurrentWithRebuild(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	body := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],` +
		`"active_profile_id":"default","settings":{"inbound":{"rps":1,"burst":1}}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	edge := newClientEdge(store, http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))

	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < 1000; i++ {
			edge.Rebuild()
		}
	}()
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < 1000; i++ {
			_ = edge.Denied()
		}
	}()
	close(start)
	wg.Wait()
}

// The denial counter is process-lifetime: a reload rebuilds the limiter with a
// fresh bucket, but shed traffic before the reload and on an old chain's in-flight
// request must stay visible to the operator.
func TestClientEdgeDeniedIsCumulativeAcrossRebuild(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	body := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],` +
		`"active_profile_id":"default","settings":{"inbound":{"rps":1,"burst":1}}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	edge := newClientEdge(store, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	denied := func(h http.Handler) bool {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		return w.Result().StatusCode == http.StatusTooManyRequests
	}

	if denied(edge) || !denied(edge) {
		t.Fatal("first request allowed, second denied expected")
	}
	if got := edge.Denied(); got != 1 {
		t.Fatalf("Denied() = %d, want 1 before the reload", got)
	}

	old := *edge.next.Load()
	edge.Rebuild()
	if got := edge.Denied(); got != 1 {
		t.Fatalf("Denied() = %d, want the pre-reload denial to survive the rebuild", got)
	}

	if !denied(old) {
		t.Fatal("the old chain's limiter kept its spent bucket, so its request must deny")
	}
	if got := edge.Denied(); got != 2 {
		t.Fatalf("Denied() = %d, want an old-chain denial to stay visible after rebuild", got)
	}

	if denied(edge) || !denied(edge) {
		t.Fatal("new chain: first request allowed, second denied expected")
	}
	if got := edge.Denied(); got != 3 {
		t.Fatalf("Denied() = %d, want 3 after the new-chain denial", got)
	}
}

// The probe and the failure tracker read their knobs from the config, at startup
// and on every reload: a backend that does not serve /v1/models reads as an outage
// until the path is fixed, and a flaky-but-recovering GPU is benched for the
// router's default five minutes until the threshold is raised.
func TestRuntimeSettingsApplyFromConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	body := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],` +
		`"active_profile_id":"default","settings":{"health":{"interval_seconds":7,"timeout_seconds":3,` +
		`"path":"/ready"},"limiter":{"allowed_fails":1,"cooldown_seconds":2}}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	health := config.NewHealthTracker(store, 30*time.Second, nil)
	limiter := config.NewRateLimiter(5, time.Minute, 5*time.Minute)

	applyRuntimeSettings(store, health, limiter)

	limiter.RecordFailure("s1", 500)
	if _, _, ok := limiter.Cooldown("s1"); !ok {
		t.Error("limiter.allowed_fails did not reach the tracker (1 failure must cool the server down)")
	}
	// The probe knobs are not observable without a backend, so assert on the one
	// the tracker exposes: the interval moved off the 30s constructor value.
	if !health.ProbeConfigured("/ready", 3*time.Second, 7*time.Second) {
		t.Error("settings.health did not reach the tracker (path /ready, 3s probe, 7s interval)")
	}
}

func TestRuntimeSettingsReloadRestoresDefaults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	writeSettings := func(settings string) {
		t.Helper()
		body := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],` +
			`"active_profile_id":"default","settings":` + settings + `}`
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatalf("write config: %v", err)
		}
	}
	writeSettings(`{"health":{"interval_seconds":7,"timeout_seconds":3,"path":"/ready"},` +
		`"limiter":{"allowed_fails":1,"cooldown_seconds":2}}`)

	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	health := config.NewHealthTracker(store, 30*time.Second, nil)
	limiter := config.NewRateLimiter(5, time.Minute, 5*time.Minute)
	applyRuntimeSettings(store, health, limiter)

	writeSettings(`{"health":{},"limiter":{}}`)
	if err := store.Load(); err != nil {
		t.Fatalf("reload config: %v", err)
	}
	applyRuntimeSettings(store, health, limiter)

	if !health.ProbeConfigured("/v1/models", 5*time.Second, 30*time.Second) {
		t.Error("zero health settings did not restore the probe defaults")
	}

	limiter.RecordFailure("reset", 500)
	if _, _, ok := limiter.Cooldown("reset"); ok {
		t.Error("zero limiter settings kept the custom threshold instead of restoring 5 failures")
	}
	for i := 1; i < 5; i++ {
		limiter.RecordFailure("reset", 500)
	}
	remaining := limiter.CooldownRemaining("reset")
	if remaining <= 4*time.Minute || remaining > 5*time.Minute {
		t.Errorf("zero limiter settings did not restore the 5m cooldown: remaining %v", remaining)
	}
}

// settings.alerts.webhook has to reach both hook sites — a backend the health
// probe lost, and a backend the failure tracker cooled down — and the wiring lives
// in the same reload path as the other runtime knobs, so a reload can move it.
func TestAlertsWebhookReachesBothTrackers(t *testing.T) {
	var hits atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
	}))
	defer backend.Close()

	path := filepath.Join(t.TempDir(), "config.json")
	body := `{"servers":{},"profiles":[{"id":"default","name":"default","rules":[]}],` +
		`"active_profile_id":"default","settings":{"alerts":{"webhook":"` + backend.URL + `"}}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	store, err := config.NewStore(path)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	health := config.NewHealthTracker(store, 30*time.Second, nil)
	limiter := config.NewRateLimiter(5, time.Minute, 5*time.Minute)

	applyRuntimeSettings(store, health, limiter)
	health.MarkUnhealthy("s1") // no status entry yet: the down edge needs a known-healthy server
	health.MarkHealthy("s1")
	health.MarkUnhealthy("s1")
	limiter.RecordFailure("s1", 429)

	for range 20 {
		if hits.Load() >= 2 {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Errorf("webhook got %d POSTs, want the down event and the cooldown event", hits.Load())
}

// A deploy-time validator has to answer with an exit code, not a warning line
// scrolled past in a container log: a rule naming a server that does not exist
// boots fine and fails every request on it, which is the worst time to learn it.
// An unread key is a warning (the router boots with it), a dangling reference is
// the refusal.
func TestCheckConfigSeparatesWarningsFromRefusals(t *testing.T) {
	write := func(t *testing.T, body string) (string, *config.Store) {
		t.Helper()
		path := filepath.Join(t.TempDir(), "config.json")
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatalf("write: %v", err)
		}
		store, err := config.NewStore(path)
		if err != nil {
			t.Fatalf("NewStore: %v", err)
		}
		return path, store
	}

	broken := `{
	  "servers": {"s1": {"id":"s1","url":"http://a","colddown_time":120}},
	  "profiles": [{"id":"default","name":"default","rules":[
	    {"incoming_models":["gpt-4"],"server_id":"ghost","target_model":"gpt-4","enabled":true}]}],
	  "active_profile_id": "default"
	}`
	unknown, dangling := auditConfig(write(t, broken))
	if len(unknown) == 0 || !strings.Contains(unknown[0], "colddown_time") {
		t.Errorf("a typo'd key is not reported: %v", unknown)
	}
	if len(dangling) == 0 || !strings.Contains(dangling[0], "ghost") {
		t.Errorf("a dangling server reference is not reported: %v", dangling)
	}

	ok := `{"servers":{"s1":{"id":"s1","url":"http://a"}},
	  "profiles":[{"id":"default","name":"default","rules":[
	    {"incoming_models":["gpt-4"],"server_id":"s1","target_model":"gpt-4","enabled":true}]}],
	  "active_profile_id":"default"}`
	unknown, dangling = auditConfig(write(t, ok))
	if len(unknown) != 0 || len(dangling) != 0 {
		t.Errorf("a clean config is not clean: unknown=%v dangling=%v", unknown, dangling)
	}
}

// The parallel cap is a knob an operator reads off the backend's own launch
// command (`-np 4`), so the form that carries tpm/rpm has to carry it too.
func TestGUIServerFormEditsParallelCap(t *testing.T) {
	src := guiSource(t)
	if !strings.Contains(src, `id="server-parallel"`) {
		t.Error("the server form has no parallel-cap input")
	}
	if save := funcBody(t, src, "function saveServer()"); !strings.Contains(save, "max_parallel_requests") {
		t.Error("saveServer does not send max_parallel_requests — a save would clear the declared cap")
	}
	if fill := funcBody(t, src, "function editServer("); !strings.Contains(fill, "server-parallel") {
		t.Error("editServer does not restore the declared cap into the form")
	}
}

// TestGUILanguageSwitcher pins the i18n surface: a dropdown offering both
// languages, a persistence key that defaults to English, and a Russian entry for
// every literal of the static shell. The overlay design makes the last one the
// failure mode worth a test: a literal missing from the dictionary is a
// half-translated page, invisible in English and invisible in a code review.
func TestGUILanguageSwitcher(t *testing.T) {
	src := guiSource(t)

	for _, id := range []string{`id="lang-select"`, `value="en"`, `value="ru"`} {
		if !strings.Contains(src, id) {
			t.Errorf("the GUI has no %s", id)
		}
	}
	for _, want := range []string{"const LANG_KEY = 'llm-admin-lang';", "localStorage.getItem(LANG_KEY) || 'en'"} {
		if !strings.Contains(src, want) {
			t.Errorf("the language setting is missing %s", want)
		}
	}

	start, end := strings.Index(src, "<body>"), strings.Index(src, "<script>")
	dictStart := strings.Index(src, "const RU = {")
	if start < 0 || end < 0 || dictStart < 0 {
		t.Fatal("the GUI has no body/script/RU dictionary")
	}
	shell := src[start:end]

	dict := src[dictStart:]
	dict = dict[:strings.Index(dict, "\n};")]
	ru := map[string]string{}
	for _, m := range regexp.MustCompile(`"([^"]+)"\s*:\s*"([^"]*)"`).FindAllStringSubmatch(dict, -1) {
		ru[m[1]] = m[2]
	}
	if len(ru) < 100 {
		t.Fatalf("the RU dictionary has %d entries; the GUI has more literals than that", len(ru))
	}

	literals := append(textNodes(shell), attrValues(shell)...)
	for _, lit := range literals {
		if noTranslation[lit] {
			continue
		}
		if v, ok := ru[lit]; !ok {
			t.Errorf("no Russian for %q", lit)
		} else if !strings.ContainsAny(v, "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ") {
			t.Errorf("the Russian entry for %q is %q: no Cyrillic", lit, v)
		}
	}
}

// noTranslation lists the shell literals that stay as they are: symbols, the
// endpoint paths a declaration is named by, product and protocol names, unit
// abbreviations, and the example values of placeholders (a placeholder naming
// a value to type is that value's spelling, not prose).
var noTranslation = map[string]bool{
	"#": true, ")": true, "*": true, "↻": true, "OK": true,
	"/v1/chat/completions": true, "/v1/completions": true, "/v1/messages": true, "/v1/responses": true,
	"qwen3-*": true, "sk-...": true, "LLM API Router": true,
	"OpenAI": true, "Anthropic": true, "Jev": true, "ID": true, "URL": true, "API": true,
	"P50/P95/P99": true, "P Tok": true, "C Tok": true, "P tok": true, "D tok": true,
	"P tok/s": true, "D tok/s": true, "TTFB": true,
	"English": true, "Русский": true,
	"e.g. primary-openai": true, "e.g. Primary OpenAI": true, "e.g. api.openai.com/v1": true,
	"e.g. opus,sonnet,claude-opus,qwen3-*": true,
}

func textNodes(shell string) []string {
	stripped := regexp.MustCompile(`(?s)<(script|style).*?</(script|style)>`).ReplaceAllString(shell, "")
	out := []string{}
	for _, n := range regexp.MustCompile(`>[^<]+<`).FindAllString(stripped, -1) {
		if v := strings.Join(strings.Fields(n[1:len(n)-1]), " "); v != "" {
			out = append(out, v)
		}
	}
	return out
}

func attrValues(shell string) []string {
	out := []string{}
	for _, m := range regexp.MustCompile(`(?:title|placeholder)="([^"]*)"`).FindAllStringSubmatch(shell, -1) {
		if v := strings.Join(strings.Fields(m[1]), " "); v != "" {
			out = append(out, v)
		}
	}
	return out
}

// The servers table renders api_types and the tail of api_key into innerHTML:
// both come from the admin write path, and an unescaped value is stored XSS
// in the operator's own console.
func TestGUIServerTableEscapesAPIKeyAndTypes(t *testing.T) {
	src := guiSource(t)
	if !strings.Contains(src, `<span class="tag ${cls}">${esc(t)}</span>`) {
		t.Error("api_types tag is rendered without esc()")
	}
	if !strings.Contains(src, "esc('••••' + s.api_key.slice(-4))") {
		t.Error("api_key suffix is interpolated into innerHTML without esc()")
	}
}
