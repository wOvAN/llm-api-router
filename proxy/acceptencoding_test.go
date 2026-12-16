package proxy

import (
	"compress/gzip"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// Every writer in the chain (the model rewriter, the SSE frame buffer, the loop
// detector, the dialect translator) reads the response BYTES, and none of them can
// match anything inside a gzip member. The encoding of the upstream response is
// therefore the router's to decide, never the client's: Node's fetch advertises gzip
// by default, so a compressing backend would answer a Node or browser client with
// its own model name and un-framed events, silently - usage extraction is the one
// reader that decompresses, so even the metrics stay clean.
// (Asserting on the bytes is not enough to catch that: a short JSON payload rides a
// gzip member as a STORED block, so the rewritten name would appear in it by
// accident. What is checkable is the encoding itself.)
// LiteLLM forces the same thing for its streamed audio path, where a client's gzip
// broke its SSE parsing.
func TestStreamProxyAsksForUncompressedBytes(t *testing.T) {
	var asked string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = r.Header.Get("Accept-Encoding")
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(asked, "gzip") {
			w.Header().Set("Content-Encoding", "gzip")
			zw := gzip.NewWriter(w)
			defer func() { _ = zw.Close() }()
			_, _ = zw.Write([]byte(`{"model":"backend-model","choices":[]}`))
			return
		}
		_, _ = w.Write([]byte(`{"model":"backend-model","choices":[]}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"cheap"}`))
	req.Header.Set("Accept-Encoding", "gzip")
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL, "", req, w, "backend-model", "cheap", &RouterHeaders{}, false, nil); err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if asked != "identity" {
		t.Errorf("the backend was asked %q, want identity: the writers downstream of it read bytes", asked)
	}
	if enc := w.Header().Get("Content-Encoding"); enc != "" {
		t.Errorf("the client got Content-Encoding %q, want plain bytes it can be rewritten in", enc)
	}
	var body map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatalf("the client's body is not JSON it can read: %v (%q)", err, w.Body.String())
	}
	if body["model"] != "cheap" {
		t.Errorf("client got model %v, want the name it asked for", body["model"])
	}
}
