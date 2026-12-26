package config

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"llm-api-router/domain"
	"llm-api-router/pkg/log"
)

func TestCapabilitiesCacheVision(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "haiku", "architecture": {"input_modalities": ["text", "image"]}},
				{"id": "sonnet", "architecture": {"input_modalities": ["text"]}},
				{"id": "mystery"}
			]
		}`))
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if v, ok := c.Vision(context.Background(), server, "haiku"); !ok || !v {
		t.Errorf("haiku = %v/%v, want known vision", v, ok)
	}
	if v, ok := c.Vision(context.Background(), server, "sonnet"); !ok || v {
		t.Errorf("sonnet = %v/%v, want known blind", v, ok)
	}
	if v, ok := c.Vision(context.Background(), server, "mystery"); ok || v {
		t.Errorf("mystery = %v/%v, want unknown", v, ok)
	}
}

func TestCapabilitiesCacheVLLModalities(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "vision", "supported_modalities": ["text", "image"]},
				{"id": "text", "supported_modalities": ["text"]}
			]
		}`))
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if v, ok := c.Vision(context.Background(), server, "vision"); !ok || !v {
		t.Errorf("vision = %v/%v, want known vision", v, ok)
	}
	if v, ok := c.Vision(context.Background(), server, "text"); !ok || v {
		t.Errorf("text = %v/%v, want known blind", v, ok)
	}
}

func TestCapabilitiesProbeDoesNotFollowCrossOriginRedirectWithCredentials(t *testing.T) {
	redirected := make(chan http.Header, 1)
	destination := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirected <- r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	}))
	defer destination.Close()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", destination.URL)
		w.WriteHeader(http.StatusFound)
	}))
	defer backend.Close()

	srv := &domain.Server{ID: "s1", Name: "s1", URL: backend.URL, APIKey: "secret",
		APITypes: []domain.APIType{domain.APITypeOpenAI}}
	got := probeServerCapabilities(context.Background(), srv)
	if len(got.vision) != 0 {
		t.Errorf("capabilities = %v, want no response from the redirect target", got.vision)
	}
	select {
	case h := <-redirected:
		t.Errorf("cross-origin redirect followed; x-api-key=%q", h.Get("x-api-key"))
	default:
	}
}

func TestCapabilitiesCacheNegativeCachesFailure(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if v, ok := c.Vision(context.Background(), server, "model"); ok || v {
		t.Fatalf("first probe = %v/%v, want unknown", v, ok)
	}
	if v, ok := c.Vision(context.Background(), server, "model"); ok || v {
		t.Fatalf("second probe = %v/%v, want unknown from cache", v, ok)
	}
	if calls != 1 {
		t.Errorf("probe calls = %d, want 1 (negative cache)", calls)
	}
}

func TestCapabilitiesProbeErrorLogRedactsURLCredentials(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	rawURL := dead.URL
	dead.Close()
	rawURL = strings.Replace(rawURL, "http://", "http://usersecret:passwordsecret@", 1) + "/v1?token=querysecret"

	var logs lockedLogBuffer
	prev := log.Default()
	log.SetDefault(log.New(&logs, log.LevelDebug))
	t.Cleanup(func() { log.SetDefault(prev) })

	srv := &domain.Server{ID: "s1", Name: "s1", URL: rawURL, APITypes: []domain.APIType{domain.APITypeOpenAI}}
	probeServerCapabilities(context.Background(), srv)

	out := logs.String()
	if !strings.Contains(out, "probe failed") {
		t.Fatalf("the failed capability probe was not logged: %s", out)
	}
	for _, secret := range []string{"usersecret", "passwordsecret", "querysecret"} {
		if strings.Contains(out, secret) {
			t.Errorf("capability probe log exposes URL credential %q: %s", secret, out)
		}
	}
}

func TestCapabilitiesCacheAudio(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "qwen3-tts", "task": "tts"},
				{"id": "voxtral", "task": "asr"},
				{"id": "laya"}
			]
		}`))
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if a, ok := c.Audio(context.Background(), server, "qwen3-tts"); !ok || !a {
		t.Errorf("qwen3-tts = %v/%v, want known audio", a, ok)
	}
	if a, ok := c.Audio(context.Background(), server, "voxtral"); !ok || !a {
		t.Errorf("voxtral = %v/%v, want known audio", a, ok)
	}
	// A text engine sends no task field: unknown, so the caller keeps the model.
	if a, ok := c.Audio(context.Background(), server, "laya"); ok || a {
		t.Errorf("laya = %v/%v, want unknown", a, ok)
	}
	if a, ok := c.Audio(context.Background(), server, ""); ok || a {
		t.Errorf("empty model = %v/%v, want unknown", a, ok)
	}
}

// llama.cpp's listing has no `task` field: a TTS-only checkpoint is recognized by
// an output modality list without "text", and a model that can both chat and
// speak keeps its chat candidacy.
func TestCapabilitiesCacheAudioFromOutputModalities(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "laya", "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}},
				{"id": "kokoro-tts", "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]}},
				{"id": "omni", "architecture": {"input_modalities": ["text", "audio"], "output_modalities": ["text", "audio"]}}
			]
		}`))
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if a, ok := c.Audio(context.Background(), server, "kokoro-tts"); !ok || !a {
		t.Errorf("kokoro-tts = %v/%v, want known audio", a, ok)
	}
	if a, ok := c.Audio(context.Background(), server, "laya"); ok || a {
		t.Errorf("laya = %v/%v, want unknown", a, ok)
	}
	if a, ok := c.Audio(context.Background(), server, "omni"); ok || a {
		t.Errorf("omni = %v/%v, want kept (it can emit text too)", a, ok)
	}
}

// llama.cpp declares each model's context window in its /v1/models entry, which
// is what lets the router gate a request whose prompt cannot fit — for the
// deployments that never wrote a `context_window` into the config.
func TestCapabilitiesCacheContextWindow(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "small", "context_length": 4096, "architecture": {"input_modalities": ["text"]}},
				{"id": "no-modalities", "context_length": 131072},
				{"id": "mystery"}
			]
		}`))
	}))
	t.Cleanup(srv.Close)

	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: srv.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}

	if got := c.Context(context.Background(), server, "small"); got != 4096 {
		t.Errorf("small = %d, want 4096", got)
	}
	if got := c.Context(context.Background(), server, "no-modalities"); got != 131072 {
		t.Errorf("no-modalities = %d, want 131072 (a listing with no modality fields still declares the window)", got)
	}
	if got := c.Context(context.Background(), server, "mystery"); got != 0 {
		t.Errorf("mystery = %d, want 0 (the backend said nothing)", got)
	}
}

// The cache is keyed to the server it probed, not just to the ID: repointing a
// server ID at a different backend must not keep answering from the old backend's
// /v1/models listing for the rest of the TTL.
func TestCapabilitiesCacheRefreshesWhenServerURLChanges(t *testing.T) {
	visionBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	}))
	defer visionBackend.Close()
	textBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text"]}}]}`))
	}))
	defer textBackend.Close()

	c := NewCapabilitiesCache()
	old := &domain.Server{ID: "s1", Name: "s1", URL: visionBackend.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}
	if v, ok := c.Vision(context.Background(), old, "chat"); !ok || !v {
		t.Fatalf("old backend chat = %v/%v, want known vision", v, ok)
	}

	updated := &domain.Server{ID: "s1", Name: "s1", URL: textBackend.URL, APITypes: []domain.APIType{domain.APITypeOpenAI}}
	if v, ok := c.Vision(context.Background(), updated, "chat"); !ok || v {
		t.Errorf("updated backend chat = %v/%v, want known blind from the new backend", v, ok)
	}
}

// The health probe feeds the same cache from the listing it already fetched.
// The cache belongs to the backend whose listing said it: a body that is not a
// model listing (ready, a JSON error, null data) changes nothing.
func TestCapabilitiesObserveIgnoresNonModelBody(t *testing.T) {
	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: "http://127.0.0.1:1"}
	c.Observe(server, []byte(`{"data":[{"id":"chat","architecture":{"input_modalities":["text","image"]}}]}`))
	for _, body := range []string{"ready", `{"error":"not ready"}`, `{}`, `{"data":null}`} {
		c.Observe(server, []byte(body))
	}

	if vision, known := c.Vision(context.Background(), server, "chat"); !known || !vision {
		t.Errorf("Vision(chat) = %v,%v, want the valid listing to survive", vision, known)
	}
}

func TestCapabilitiesCacheContextWindowFromObserve(t *testing.T) {
	c := NewCapabilitiesCache()
	server := &domain.Server{ID: "s1", Name: "s1", URL: "http://127.0.0.1:1"}
	c.Observe(server, []byte(`{"data":[{"id":"chat","context_length":8192}]}`))

	if got := c.Context(context.Background(), server, "chat"); got != 8192 {
		t.Errorf("chat = %d, want 8192", got)
	}
}
