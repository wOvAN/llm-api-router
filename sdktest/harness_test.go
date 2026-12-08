// Package sdktest validates the wire-protocol compliance of the llm-api-router
// proxy by using the official OpenAI (openai-go) and Anthropic
// (anthropic-sdk-go) SDKs as the consumers of proxied responses.
//
// It is a separate Go module (own go.mod) so the main router module keeps its
// zero-dependency promise: the SDK imports live only here. The SDK sources are
// pulled from the .info/ reference clones via replace directives, so this
// module only builds where .info/ is populated (it is gitignored reference
// material, not part of the main build). `go build ./...` / `go test ./...`
// from the repo root never enter this directory.
package sdktest

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go/v2"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/v2/option"
	"github.com/openai/openai-go/v4"
	openaioption "github.com/openai/openai-go/v4/option"

	"llm-api-router/config"
	"llm-api-router/domain"
	"llm-api-router/metrics"
	"llm-api-router/router"
)

const (
	// incomingModel is what the OpenAI SDK client requests.
	incomingModel = "gpt-test"
	// anthropicModel is what the Anthropic SDK client requests on /v1/messages.
	anthropicModel = "claude-test"
	// targetModel is the model name the proxy rewrites the request to before
	// sending it upstream, and that fake backends echo back in responses.
	targetModel = "backend-model-xyz"
)

// stack wires the real router in front of a fake backend and exposes official
// SDK clients pointed at the proxy.
type stack struct {
	t         *testing.T
	backend   *httptest.Server
	proxy     *httptest.Server
	ms        *metrics.Store
	store     *config.Store
	openai    openai.Client
	anthropic anthropic.Client

	mu         sync.Mutex
	lastReq    *http.Request
	lastBody   []byte
	clientBody bytes.Buffer
}

// teeWriter records what the proxy wrote to the client, so a test can tell a
// frame the emitter forwarded from one the SDK dropped on the floor (see
// clientBytes). It is the outermost client-side writer: the proxy's own writer
// chain wraps it and only ever needs Write/WriteHeader/Flush.
type teeWriter struct {
	http.ResponseWriter
	mu   *sync.Mutex
	body *bytes.Buffer
}

func (t *teeWriter) Write(b []byte) (int, error) {
	n, err := t.ResponseWriter.Write(b)
	if n > 0 {
		t.mu.Lock()
		t.body.Write(b[:n])
		t.mu.Unlock()
	}
	return n, err
}

func (t *teeWriter) Flush() {
	if f, ok := t.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func newStack(t *testing.T, backend http.Handler) *stack {
	t.Helper()

	st := &stack{t: t, ms: metrics.New(100)}

	st.backend = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("fake backend: read request body: %v", err)
		}
		st.mu.Lock()
		st.lastReq = r.Clone(context.Background())
		st.lastBody = body
		st.mu.Unlock()
		r.Body = io.NopCloser(bytes.NewReader(body))
		backend.ServeHTTP(w, r)
	}))
	t.Cleanup(st.backend.Close)

	var err error
	st.store, err = config.NewStore(filepath.Join(t.TempDir(), "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if err := st.store.AddServer(&domain.Server{
		ID:       "srv1",
		Name:     "fake",
		URL:      st.backend.URL,
		APIKey:   "upstream-key",
		APITypes: []domain.APIType{domain.APITypeOpenAI, domain.APITypeAnthropic},
	}); err != nil {
		t.Fatalf("AddServer: %v", err)
	}

	rt := router.New(st.store, st.ms, nil, nil, nil, nil, nil)
	st.proxy = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rt.Handle(&teeWriter{ResponseWriter: w, mu: &st.mu, body: &st.clientBody}, r)
	}))
	t.Cleanup(st.proxy.Close)

	// SDK v4 refuses to attach a credential to a plaintext http:// URL, and the
	// router under test is an httptest server on loopback. The option is scoped
	// to loopback by the SDK itself, so it cannot hide a real deployment served
	// over http.
	st.openai = openai.NewClient(
		openaioption.WithBaseURL(st.proxy.URL+"/v1"),
		openaioption.WithUnsafeAllowHTTP(),
		openaioption.WithAPIKey("client-key"),
	)
	st.anthropic = anthropic.NewClient(
		anthropicoption.WithBaseURL(st.proxy.URL),
		anthropicoption.WithAPIKey("client-key"),
	)
	return st
}

// addRule routes the given incoming model names to target on srv1.
func (st *stack) addRule(incoming []string, target string) {
	st.t.Helper()
	if err := st.store.AddRule(&domain.RoutingRule{
		IncomingModels: incoming,
		TargetModel:    target,
		ServerID:       "srv1",
		Enabled:        true,
	}); err != nil {
		st.t.Fatalf("AddRule: %v", err)
	}
}

// declareProtocols declares the endpoints the fake backend serves, which is what
// decides whether the router converts the request (see convert.Decide). The
// default stack declares nothing, so every existing test stays a passthrough.
func (st *stack) declareProtocols(paths ...string) {
	st.t.Helper()
	srv, ok := st.store.GetServer("srv1")
	if !ok {
		st.t.Fatalf("server srv1 not found")
	}
	for _, p := range paths {
		srv.Protocols = append(srv.Protocols, domain.ServerProtocol{Path: p})
	}
	if err := st.store.UpdateServer("srv1", srv); err != nil {
		st.t.Fatalf("UpdateServer: %v", err)
	}
}

// lastRequest returns the most recent request the fake backend saw.
func (st *stack) lastRequest() (*http.Request, []byte) {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.lastReq, st.lastBody
}

// clientBytes returns a copy of everything the proxy has written to the client so
// far — for the tests that must distinguish a frame the emitter forwarded verbatim
// from one the SDK's decoder ignored. A copy, not the live buffer: the request
// goroutine keeps writing while the test reads.
func (st *stack) clientBytes() []byte {
	st.mu.Lock()
	defer st.mu.Unlock()
	return bytes.Clone(st.clientBody.Bytes())
}

// assertUpstream verifies the proxy rewrote the request model to wantModel and
// replaced the client's credentials with the server's key, in both header
// conventions the upstream may check (Authorization, x-api-key).
func (st *stack) assertUpstream(t *testing.T, wantModel string) {
	t.Helper()
	req, body := st.lastRequest()
	if req == nil {
		t.Fatal("fake backend saw no request")
	}
	var m struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatalf("upstream request body is not valid JSON: %v\nbody: %s", err, body)
	}
	if m.Model != wantModel {
		t.Errorf("upstream model = %q, want %q (request rewrite)", m.Model, wantModel)
	}
	if got := req.Header.Get("Authorization"); got != "Bearer upstream-key" {
		t.Errorf("upstream Authorization = %q, want %q", got, "Bearer upstream-key")
	}
	if got := req.Header.Get("x-api-key"); got != "upstream-key" {
		t.Errorf("upstream x-api-key = %q, want %q", got, "upstream-key")
	}
}

// lastMetric returns the most recently recorded request metric, waiting for
// the router to record it. The router records after the handler returns, but
// an OpenAI SDK client can already have finished its stream at `data: [DONE]`
// — reading the store immediately is racy.
func (st *stack) lastMetric() *domain.RequestMetric {
	st.t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		recent := st.ms.Recent()
		if len(recent) > 0 {
			return &recent[len(recent)-1]
		}
		if time.Now().After(deadline) {
			st.t.Fatal("no metrics recorded")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// jsonBackend serves a fixed JSON body.
func jsonBackend(status int, body string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		fmt.Fprint(w, body)
	})
}

// sseBackend serves complete SSE frames ("...\n\n" each) one write+flush at a
// time, like a real streaming backend.
func sseBackend(frames ...string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		fl, ok := w.(http.Flusher)
		if !ok {
			panic("no flusher")
		}
		for _, f := range frames {
			if _, err := fmt.Fprint(w, f); err != nil {
				return
			}
			fl.Flush()
		}
	})
}
