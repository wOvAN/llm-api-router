package proxy

import (
	"context"
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A backend on https with a self-signed certificate - what a local llama.cpp or
// vLLM box serves out of the box - fails the TLS handshake before a byte of the
// request leaves, so the request never reaches it. The per-server flag is the
// operator's word that this backend's certificate is not the problem, and it has
// to buy the request itself, not only a probe.
func TestStreamProxyReachesASelfSignedBackendWhenInsecure(t *testing.T) {
	backend := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"cmpl-1","model":"gpt-4"}`))
	}))
	defer backend.Close()

	newReq := func() *http.Request {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
		req.Header.Set("Content-Type", "application/json")
		return req
	}

	if _, err := StreamProxy(context.Background(), backend.URL, "", newReq(), httptest.NewRecorder(),
		"gpt-4", "gpt-4", &RouterHeaders{}, false, nil); err == nil {
		t.Error("a self-signed certificate must fail the handshake when the server does not declare insecure_tls")
	}

	rec := httptest.NewRecorder()
	if _, err := StreamProxy(context.Background(), backend.URL, "", newReq(), rec,
		"gpt-4", "gpt-4", &RouterHeaders{InsecureTLS: true}, false, nil); err != nil {
		t.Fatalf("StreamProxy with InsecureTLS: %v", err)
	}
	if rec.Code != http.StatusOK {
		t.Errorf("status = %d, want 200: %s", rec.Code, rec.Body.String())
	}
}

// The verifying transport is shared by every other server, so the insecure one is
// a clone, never a mutation of it - and both stay cached, so a fleet of
// self-signed backends does not rebuild a transport (and re-handshake) per call.
func TestTransportForInsecureIsItsOwnTransport(t *testing.T) {
	verified, err := TransportFor("", false, "")
	if err != nil {
		t.Fatalf("TransportFor: %v", err)
	}
	insecure, err := TransportFor("", true, "")
	if err != nil {
		t.Fatalf("TransportFor(insecure): %v", err)
	}
	if verified == insecure {
		t.Fatal("the insecure transport must not be the shared verified one")
	}
	tr, ok := insecure.(*http.Transport)
	if !ok {
		t.Fatalf("insecure transport is %T, want *http.Transport", insecure)
	}
	if tr.TLSClientConfig == nil || !tr.TLSClientConfig.InsecureSkipVerify {
		t.Error("the insecure transport must skip certificate verification")
	}
	if v, ok := verified.(*http.Transport); ok && v.TLSClientConfig != nil && v.TLSClientConfig.InsecureSkipVerify {
		t.Error("cloning an insecure transport leaked the flag onto the shared one")
	}
	if again, _ := TransportFor("", true, ""); again != insecure {
		t.Error("the insecure transport must be cached per proxy")
	}
	if again, _ := TransportFor("", false, ""); again != verified {
		t.Error("the verified transport must stay the shared one")
	}
}

// The alternative to skipping verification: the operator hands the router the
// certificate that signs the backend (a private CA, or a self-signed one) and the
// chain verifies as usual. The file is read per transport, so a missing or
// unreadable path is an error naming it - silently falling back to the system pool
// would leave the operator believing their CA is trusted.
// (insecureTLS, caCert) and (verified, caCert) must not share a cache entry:
// the transport is built from the first request's flags, so a shared key
// would silently disable verification for the verified server (or vice versa).
func TestTransportForInsecureAndCAFileAreDistinct(t *testing.T) {
	writeCA := func(t *testing.T) string {
		t.Helper()
		backend := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
		defer backend.Close()
		caPath := filepath.Join(t.TempDir(), "ca.pem")
		cert := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: backend.Certificate().Raw})
		if err := os.WriteFile(caPath, cert, 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		return caPath
	}

	for _, firstInsecure := range []bool{true, false} {
		caPath := writeCA(t)
		var insecure, verified *http.Transport
		for _, wantInsecure := range []bool{firstInsecure, !firstInsecure} {
			tr, err := TransportFor("", wantInsecure, caPath)
			if err != nil {
				t.Fatalf("TransportFor(insecure=%v): %v", wantInsecure, err)
			}
			ht, ok := tr.(*http.Transport)
			if !ok {
				t.Fatalf("transport is %T, want *http.Transport", tr)
			}
			if wantInsecure {
				insecure = ht
			} else {
				verified = ht
			}
		}
		if insecure == verified {
			t.Fatalf("firstInsecure=%v: insecure and CA-verified transports share one cache entry", firstInsecure)
		}
		if insecure.TLSClientConfig == nil || !insecure.TLSClientConfig.InsecureSkipVerify {
			t.Errorf("firstInsecure=%v: insecure transport must skip verification", firstInsecure)
		}
		if verified.TLSClientConfig == nil || verified.TLSClientConfig.InsecureSkipVerify || verified.TLSClientConfig.RootCAs == nil {
			t.Errorf("firstInsecure=%v: verified transport must use the CA pool without skipping", firstInsecure)
		}
	}
}

func TestTransportForTrustsACustomCAFile(t *testing.T) {
	backend := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"cmpl-1","model":"gpt-4"}`))
	}))
	defer backend.Close()

	dir := t.TempDir()
	caPath := filepath.Join(dir, "ca.pem")
	cert := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: backend.Certificate().Raw})
	if err := os.WriteFile(caPath, cert, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	if _, err := TransportFor("", false, caPath); err != nil {
		t.Fatalf("TransportFor with a CA file: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	rec := httptest.NewRecorder()
	if _, err := StreamProxy(context.Background(), backend.URL, "", req, rec,
		"gpt-4", "gpt-4", &RouterHeaders{TLSCACert: caPath}, false, nil); err != nil {
		t.Fatalf("StreamProxy trusting a CA file: %v", err)
	}
	if rec.Code != http.StatusOK {
		t.Errorf("status = %d, want 200: %s", rec.Code, rec.Body.String())
	}

	bad := filepath.Join(dir, "bad.pem")
	if err := os.WriteFile(bad, []byte("not a certificate"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if _, err := TransportFor("", false, bad); err == nil || !strings.Contains(err.Error(), "bad.pem") {
		t.Errorf("err = %v, want one naming the unusable CA file", err)
	}
	if _, err := TransportFor("", false, filepath.Join(dir, "gone.pem")); err == nil {
		t.Error("a CA file that does not exist must be an error, not a silent skip")
	}
}
