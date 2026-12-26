package proxy

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	xproxy "golang.org/x/net/proxy"

	"llm-api-router/pkg/log"
)

// ResponseHeaderTimeout bounds how long StreamProxy waits for the upstream to
// send response headers after the request is fully written. A backend that
// accepts the connection but never responds (wedged/zombie worker) otherwise
// hangs the request indefinitely — and because the upstream request is detached
// from client cancellation (see StreamProxy), a client with no deadline would
// hang forever, holding a goroutine and a pooled connection. 0 disables the
// bound (net/http default: wait forever). It only covers the header wait, not
// the streamed body, so long generations are unaffected.
var ResponseHeaderTimeout = 5 * time.Minute

// upstreamTransport is a shared HTTP transport with connection pooling.
// Reused across all proxied requests to enable TCP connection reuse,
// TLS session resumption, and keep-alive. Eliminates ~50-200ms per-request
// overhead from new TCP+TLS handshakes.
var upstreamTransport = &http.Transport{
	MaxIdleConns:          200,
	MaxIdleConnsPerHost:   50,
	IdleConnTimeout:       90 * time.Second,
	ResponseHeaderTimeout: ResponseHeaderTimeout,
	DialContext: (&net.Dialer{
		Timeout:   10 * time.Second,
		KeepAlive: 30 * time.Second,
	}).DialContext,
	TLSHandshakeTimeout: 10 * time.Second,
}

// A backend redirect is a response for the client, not an invitation to send
// this request's credentials to another host.
func NoRedirect(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

// upstreamClient is the shared HTTP client for all upstream requests.
var upstreamClient = &http.Client{Transport: upstreamTransport, CheckRedirect: NoRedirect}

// proxyTransports caches one transport per proxy URL ("" = direct), so
// connections to a proxy are pooled and reused across requests. Building a
// transport per request would reopen a TCP+TLS connection to the proxy every time.
var proxyTransports sync.Map // proxy URL -> *http.Transport

// transportFor is TransportFor with a per-server response-header bound: a
// server whose first request warms a cold checkpoint needs a longer bound than
// the one already warm. Transports are cached per (proxy, bound) so connection
// pooling survives the override, and 0 means the shared transport (the global
// proxy.ResponseHeaderTimeout).
func transportFor(proxyURL string, headerTimeout time.Duration, insecureTLS bool, caCert string) (http.RoundTripper, error) {
	base, err := TransportFor(proxyURL, insecureTLS, caCert)
	if err != nil || headerTimeout <= 0 {
		return base, err
	}
	tr, ok := base.(*http.Transport)
	if !ok {
		return base, nil
	}
	key := fmt.Sprintf("%s|%s|%t|%s", proxyURL, headerTimeout, insecureTLS, caCert)
	if cached, ok := headerTimeoutTransports.Load(key); ok {
		return cached.(*http.Transport), nil
	}
	// Clone, never mutate: the shared transport serves every other server.
	clone := tr.Clone()
	clone.ResponseHeaderTimeout = headerTimeout
	headerTimeoutTransports.Store(key, clone)
	return clone, nil
}

// headerTimeoutTransports caches one transport per (proxy URL, header bound).
var headerTimeoutTransports sync.Map

// proxyURLForLog keeps only the scheme and host: a proxy URL carries credentials
// as routinely as a webhook carries a token, and neither userinfo, query, nor
// path may reach a log line or an error text.
func proxyURLForLog(raw string) string {
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return "<unparseable>"
	}
	return (&url.URL{Scheme: u.Scheme, Host: u.Host}).String()
}

// sanitizedError keeps the useful error chain while presenting text that cannot
// repeat a URL's userinfo, query, or path. The cause is already sanitized when
// it is unwrapped, so errors.As does not hand a caller the original URL error.
type sanitizedError struct {
	cause error
	text  string
}

func (e *sanitizedError) Error() string { return e.text }
func (e *sanitizedError) Unwrap() error { return e.cause }

// SanitizeError removes URL credentials from HTTP and URL parsing errors. It
// retains the operation, host, and underlying error for diagnostics.
func SanitizeError(err error) error {
	safe, _ := sanitizeError(err)
	return safe
}

func sanitizeError(err error) (error, bool) {
	if err == nil {
		return nil, false
	}
	if urlErr, ok := err.(*url.Error); ok {
		safe := *urlErr
		safe.URL = proxyURLForLog(urlErr.URL)
		safeErr, _ := sanitizeError(urlErr.Err)
		safeErr = redactErrorText(safeErr, urlErr.URL, safe.URL)
		safe.Err = safeErr
		return &safe, true
	}
	cause := errors.Unwrap(err)
	if cause == nil {
		return err, false
	}
	safeCause, changed := sanitizeError(cause)
	if !changed {
		return err, false
	}
	text := strings.Replace(err.Error(), cause.Error(), safeCause.Error(), 1)
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.URL != "" {
		text = strings.ReplaceAll(text, urlErr.URL, proxyURLForLog(urlErr.URL))
	}
	return &sanitizedError{cause: safeCause, text: text}, true
}

func redactErrorText(err error, rawURL, safeURL string) error {
	if err == nil || rawURL == "" || !strings.Contains(err.Error(), rawURL) {
		return err
	}
	return &sanitizedError{cause: err, text: strings.ReplaceAll(err.Error(), rawURL, safeURL)}
}

// TransportFor returns the transport for requests that go through proxyURL
// ("" = direct connection). The proxy URL may omit the scheme (http assumed)
// and embed credentials (http://user:pass@host:port). Supported schemes:
// http, https, socks5, socks5h (golang.org/x/net/proxy has no SOCKS4).
// Transport is per proxy, not per server: servers sharing a proxy share its
// connection pool.
//
// insecureTLS buys a backend whose certificate can not be verified - a local
// llama.cpp/vLLM box with a self-signed one - by skipping verification for that
// server only; caCert names a PEM bundle that DOES sign it (a private CA), which
// is verified as usual on top of the system pool. Both are properties of the
// BACKEND's certificate. Go's http.Transport has no separate TLS config for an
// HTTPS proxy's own handshake, so the same config covers it too: with
// insecure_tls a verifying proxy connection is skipped as well, and a custom CA
// replaces the system roots there. The warning at construction says so; an
// operator who needs a verified HTTPS proxy must not set either flag for that
// server. insecureTLS wins when both are set.
func TransportFor(proxyURL string, insecureTLS bool, caCert string) (http.RoundTripper, error) {
	if proxyURL == "" && !insecureTLS && caCert == "" {
		return upstreamTransport, nil
	}
	var u *url.URL
	cacheKey := "direct"
	if proxyURL != "" {
		raw := proxyURL
		if !strings.Contains(raw, "://") {
			raw = "http://" + raw
		}
		parsed, err := url.Parse(raw)
		if err != nil || parsed.Host == "" {
			return nil, fmt.Errorf("invalid proxy URL %q", proxyURLForLog(proxyURL))
		}
		// Cached per normalized URL, so proxies differing only in spelling share
		// one connection pool.
		u, cacheKey = parsed, parsed.String()
	}
	// The verification policy is part of the key: (insecure, ca) and
	// (verified, ca) build different transports, and sharing an entry would
	// silently hand one policy's transport to the other.
	cacheKey += "|" + caCert + "|insecure=" + strconv.FormatBool(insecureTLS)
	if cached, ok := proxyTransports.Load(cacheKey); ok {
		return cached.(*http.Transport), nil
	}
	tr := upstreamTransport.Clone()
	if insecureTLS || caCert != "" {
		// Clone, never mutate: the shared transport serves every other server.
		tr.TLSClientConfig = &tls.Config{InsecureSkipVerify: insecureTLS}
		if caCert != "" && !insecureTLS {
			pool, err := tlsRoots(caCert)
			if err != nil {
				return nil, err
			}
			tr.TLSClientConfig.RootCAs = pool
		}
	}
	if u != nil {
		if u.Scheme == "https" && (insecureTLS || caCert != "") {
			// Go's http.Transport reuses TLSClientConfig for the proxy's own
			// handshake too; see the TransportFor comment.
			log.Warnf("[proxy] HTTPS proxy with a backend TLS policy (insecure_tls/tls_ca_cert): the policy also covers the proxy's own certificate handshake")
		}
		switch u.Scheme {
		case "http", "https":
			tr.Proxy = http.ProxyURL(u)
		default: // socks5, socks5h
			dialer, err := xproxy.FromURL(u, xproxy.Direct)
			if err != nil {
				return nil, fmt.Errorf("invalid proxy URL %q", proxyURLForLog(proxyURL))
			}
			// Route every dial (plain and TLS) through the SOCKS tunnel; the
			// transport performs the TLS handshake itself over the returned conn.
			tr.Proxy = nil
			tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
				if dc, ok := dialer.(interface {
					DialContext(context.Context, string, string) (net.Conn, error)
				}); ok {
					return dc.DialContext(ctx, network, addr)
				}
				return dialer.Dial(network, addr)
			}
		}
	}
	// Benign race: concurrent misses may build equivalent transports, last store wins.
	proxyTransports.Store(cacheKey, tr)
	return tr, nil
}

// tlsRoots loads a CA bundle into a pool on top of the system roots: a backend
// signed by a private CA verifies against both, and a bundle that is missing or
// holds no certificate is an error naming the file - silently trusting the system
// pool instead would leave the operator believing their CA is in use.
func tlsRoots(caCert string) (*x509.CertPool, error) {
	pemBytes, err := os.ReadFile(caCert)
	if err != nil {
		return nil, fmt.Errorf("tls CA cert %s: %w", caCert, err)
	}
	pool, err := x509.SystemCertPool()
	if err != nil || pool == nil {
		pool = x509.NewCertPool()
	}
	if !pool.AppendCertsFromPEM(pemBytes) {
		return nil, fmt.Errorf("tls CA cert %s: no certificate found in it", caCert)
	}
	return pool, nil
}

// KeepAliveIdle is the upstream-silence threshold after which StreamProxy
// injects a heartbeat frame into an SSE client stream. Long inference pauses
// (backend thinking between tokens, batched serving) otherwise trip client-side
// read timeouts ("waiting for api responses", "api timeout"). Exported so
// tests (and operators) can tune it.
var KeepAliveIdle = 15 * time.Second

// UpstreamDrainTimeout caps how long a handler keeps draining the upstream
// response body after its client has disconnected. Without the drain, the
// connection closes abruptly and a reverse-proxy backend (llama.cpp router
// mode) interprets it as client cancellation, aborting the generation that the
// client retries seconds later (wasted work, cold-start restart). 0 disables
// draining (legacy behavior: close upstream immediately).
var UpstreamDrainTimeout = 10 * time.Minute

// StreamIdleTimeout bounds how long a streamed (text/event-stream) response may
// stay silent *between reads* before the router cancels it. The other two bounds
// do not cover this: ResponseHeaderTimeout bounded a header wait that already
// succeeded, and UpstreamDrainTimeout applies only after the client is gone. A
// backend that sends headers, streams a piece, and then stops producing is a
// wedged worker, and the stream would otherwise stay open forever — our own
// heartbeats keep the client from noticing, so the router holds a connection and a
// goroutine for a generation nobody is making. The bound is an idle gap, not a
// total request timeout (LiteLLM's `stream_timeout`, olla's `ReadTimeout`): a JSON
// answer that takes minutes to compute is a normal slow generation, and the
// heartbeat path exists precisely for a backend that thinks for a long time.
// A negative value disables it.
var StreamIdleTimeout = 5 * time.Minute

// WaitSignalIdle is the silence threshold after which StreamProxy injects a
// "still waiting" SSE event into an SSE client stream. Long backend think
// times (slow models, large prompts) otherwise trip client-side read timeouts
// ("Request timed out", "api timeout") even though the proxy is working. The
// signal is a custom `event: router_wait` frame that Anthropic/OpenAI SDKs
// ignore (they only parse known event types), but it keeps the TCP read side
// of the client socket alive so the SDK does not give up. Exported so tests
// (and operators) can tune it.
var WaitSignalIdle = 30 * time.Second

// silenceWriter injects a signal frame into an SSE stream when the upstream
// stays silent for idle. Two instances sit in the writer chain with different
// jobs: the bottom-most one (directly on the client writer, so it can never be
// glued onto a partial frame) sends protocol heartbeats after KeepAliveIdle of
// silence; the one above the frame buffer sends "still waiting" signals after
// WaitSignalIdle. Both use the same protocol-appropriate frame — the standard
// Anthropic `event: ping` (recognized by SDKs to reset internal timeouts) or
// an OpenAI SSE comment line, which every SSE parser ignores but keeps TCP
// alive. Never send an event-bearing frame on an OpenAI stream — strict
// clients (opencode) validate every event as a chat chunk and reject unknown
// payloads. Both are only armed for text/event-stream responses (JSON bodies
// must not be polluted).
//
// Start/Stop/Write/Flush are mutex-guarded because the signal timer fires from
// its own goroutine while the relay loop writes from another. A fresh
// AfterFunc timer is created instead of Reset so re-arming from inside the
// callback (signalTick) can never deadlock on Reset's wait.
type silenceWriter struct {
	http.ResponseWriter
	mu        sync.Mutex
	idle      time.Duration
	signal    []byte
	timer     *time.Timer
	started   bool
	lastWrite time.Time
}

func newSilenceWriter(w http.ResponseWriter, idle time.Duration, signal []byte) *silenceWriter {
	return &silenceWriter{ResponseWriter: w, idle: idle, signal: signal}
}

// Start arms the signal timer. Must be called once the response is known to be
// an SSE stream; before Start no signals are sent.
func (s *silenceWriter) Start() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.started {
		return
	}
	s.started = true
	s.lastWrite = time.Now()
	s.armLocked()
}

// Stop disarms the timer; safe to call multiple times.
func (s *silenceWriter) Stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.started = false
	if s.timer != nil {
		s.timer.Stop()
	}
}

func (s *silenceWriter) Write(data []byte) (int, error) {
	s.mu.Lock()
	s.lastWrite = time.Now()
	if s.started {
		s.armLocked()
	}
	n, err := s.ResponseWriter.Write(data)
	s.mu.Unlock()
	return n, err
}

func (s *silenceWriter) Flush() {
	s.mu.Lock()
	if s.started {
		s.armLocked()
	}
	s.mu.Unlock()
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// armLocked (re)arms the timer to fire after idle of silence. Called with mu held.
func (s *silenceWriter) armLocked() {
	if s.timer != nil {
		s.timer.Stop()
	}
	s.timer = time.AfterFunc(s.idle, s.signalTick)
}

// signalTick runs on the timer goroutine: inject a signal, flush, and arm the
// next idle window. Skips when a real data write arrived just before the timer
// fired (re-arms instead of sending on top of fresh data).
func (s *silenceWriter) signalTick() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.started {
		return
	}
	if time.Since(s.lastWrite) < s.idle {
		s.armLocked()
		return
	}
	if _, err := s.ResponseWriter.Write(s.signal); err != nil {
		log.Warnf("silenceWriter: signal write failed: %v", err)
		s.started = false
		return
	}
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
	s.armLocked()
}

// bufPool reuses bytes.Buffer instances across requests to reduce GC pressure.
var bufPool = sync.Pool{
	New: func() any {
		return &bytes.Buffer{}
	},
}

// ProxyMetrics holds performance data for a proxied request.
type ProxyMetrics struct {
	StatusCode          int
	ErrorBody           string
	TTFBMs              int64
	ResponseSize        int64
	PromptTokens        int
	CompletionTokens    int
	TotalTokens         int
	CachedTokens        int
	ReasoningTokens     int
	CacheCreationTokens int
	DraftTokens         int // llama.cpp speculative decoding: draft_n
	DraftTokensAccepted int // llama.cpp speculative decoding: draft_n_accepted
	PromptMs            float64
	PredictedMs         float64
	PromptPerSec        float64
	TokensPerSec        float64
	QueueMs             float64 // vLLM metrics.queue_time_ms
	BackendModel        string  // model name returned by the backend (before rewriting)
	// Audio endpoints (TTS/STT) have no tokens: the backend's own metering is
	// the length of the audio and how fast it was produced.
	AudioDurationMs int64   // audio.cpp timing.audio_duration_ms
	AudioRTF        float64 // audio.cpp timing.rtf (wall ms per ms of audio)
	// RetryAfterMs is the backend's Retry-After hint (429 and friends), in
	// milliseconds; 0 = the backend said nothing. The router makes it the
	// cooldown length, so a busy backend is benched for exactly as long as it
	// asked for.
	RetryAfterMs int64
}

// RouterHeaders are custom response headers injected by the router
// to expose routing and performance metadata to the client.
// Set these before calling StreamProxy.
type RouterHeaders struct {
	ServerID   string // Sets X-Router-Server
	ServerName string // Sets X-Router-Server-Name
	// Attempts sets X-Router-Attempts (e.g. "2/3" — current attempt / total).
	Attempts string
	// RequestID mirrors the router's correlation id into the standard
	// `X-Request-Id` response header, the name clients actually read.
	RequestID string
	// Retries sets X-Router-Retries: how many retries on this server happened
	// before the request succeeded (0 = first try).
	Retries int
	// FallbackErrors sets X-Router-Fallback-Errors: JSON list of errors from
	// earlier failed attempts.
	FallbackErrors []string
	// KeepAliveIdle, when non-zero, is the server-configured SSE keep-alive
	// heartbeat interval. A per-request X-Router-KeepAlive header still
	// overrides it; zero falls back to the global proxy.KeepAliveIdle.
	KeepAliveIdle time.Duration
	// Headers are the server's configured headers, stamped on the upstream request
	// (overwriting the client's own value under the same name). Not a
	// client-visible header, like Proxy.
	Headers map[string]string
	// Proxy is the server's proxy URL ("" = direct connection). Not a client-visible header.
	// ResponseHeaderTimeout, when non-zero, is the server-configured bound on the
	// upstream response-header wait (0 = the global proxy.ResponseHeaderTimeout).
	// Not a client-visible header, like Proxy.
	ResponseHeaderTimeout time.Duration
	Proxy                 string
	// InsecureTLS skips certificate verification for this server's own
	// certificate (a self-signed local backend); TLSCACert names the bundle that
	// signs it instead. Not client-visible headers, like Proxy.
	InsecureTLS bool
	TLSCACert   string
	// UpstreamPath replaces the client's path when a conversion points the request
	// at a different endpoint ("" = the client's path). Not a client-visible header.
	UpstreamPath string
	// Convert names the conversion in flight (`messages>chat`) → X-Router-Convert.
	Convert string
	// ConvertNotes lists what a deliberate drop cost → X-Router-Convert-Notes.
	ConvertNotes []string
	// Trace is the per-request trace capture (nil = tracing off). Not a
	// client-visible header, like Proxy.
	Trace TraceTap
	// Translate is the per-attempt response translator (nil = passthrough). Not a
	// client-visible header, like Trace.
	Translate StreamTranslator
}

// staticHeaders reads the configured static headers, tolerating a nil
// RouterHeaders (the proxy accepts one).
func staticHeaders(rh *RouterHeaders) map[string]string {
	if rh == nil {
		return nil
	}
	return rh.Headers
}

// StreamTranslator converts the response from the backend's dialect into the
// client's: whole SSE frames in, whole SSE frames out, and a whole JSON body for
// a non-streamed answer. Declared here so proxy stays ignorant of convert (no
// import, no cycle), exactly as with TraceTap; a nil translator costs one branch
// on the relay path.
type StreamTranslator interface {
	WriteFrame(frame []byte) [][]byte
	FinishFrames() [][]byte
	TranslateJSON(body []byte) ([]byte, error)
	Notes() []string
}

// MaxTranslatedBody bounds how much of a non-streamed JSON response the
// translator may buffer to rewrite it. A larger body is relayed untranslated (with
// a log line): holding a multi-megabyte answer to restyle a dialect is worse than
// the client seeing the backend's shape.
const MaxTranslatedBody = 8 << 20

// TraceTap is the slice of a request trace capture StreamProxy writes into: the
// response content type at header time, every response chunk after. The proxy
// deliberately knows nothing about the trace package (no import, no cycle) —
// the router hands it the capture, and nil means tracing is off so the relay
// hot path stays a single nil check.
type TraceTap interface {
	WriteResponse(p []byte)
	ResponseContentType(ct string)
}

// SetRouterHeaders sets eager headers (server info) on the given ResponseWriter.
// These are safe to set before the proxy runs since they don't depend on response data.
func SetRouterHeaders(w http.ResponseWriter, h *RouterHeaders) {
	if h == nil {
		return
	}
	w.Header().Set("X-Router-Server", h.ServerID)
	w.Header().Set("X-Router-Server-Name", h.ServerName)
	w.Header().Del("X-Router-Attempts")
	if h.Attempts != "" {
		w.Header().Set("X-Router-Attempts", h.Attempts)
	}
	// Always write retries (even 0): the response writer's header map persists
	// across retry/fallback attempts, so a previous attempt's value must be
	// overwritten for the attempt that actually served the request.
	w.Header().Set("X-Router-Retries", strconv.Itoa(h.Retries))
	// Same persistence rule for fallback errors: an attempt with none must clear
	// what an earlier attempt wrote.
	w.Header().Del("X-Router-Fallback-Errors")
	if len(h.FallbackErrors) > 0 {
		if b, err := json.Marshal(h.FallbackErrors); err == nil {
			w.Header().Set("X-Router-Fallback-Errors", string(b))
		} else {
			log.Errorf("failed to marshal fallback errors: %v", err)
		}
	}
	// The response writer's header map persists across retry/fallback attempts, so
	// both convert headers are cleared before they are written: a conversion (or
	// a dropped field) reported by an earlier attempt must not ride on a
	// passthrough later one (same rule as X-Router-Retries above).
	w.Header().Del("X-Router-Convert")
	w.Header().Del("X-Router-Convert-Notes")
	if h.Convert != "" {
		w.Header().Set("X-Router-Convert", h.Convert)
	}
	if len(h.ConvertNotes) > 0 {
		w.Header().Set("X-Router-Convert-Notes", strings.Join(CapConvertNotes(h.ConvertNotes), ", "))
	}
}

// MaxConvertNotesBytes bounds the conversion notes list (the spec's ≤ 512B).
// Notes are one per dropped block, so a converted request with a chatty backend
// can produce hundreds, and neither the response header nor the metric is a place
// for that.
const MaxConvertNotesBytes = 512

// CapConvertNotes keeps whole notes (never half a note) within the bound, counting
// the ", " the header joins them with, and drops the tail. Exported because the
// metric side (router) applies the same bound to the same list: one rule, one
// implementation.
func CapConvertNotes(notes []string) []string {
	n := 0
	for i, s := range notes {
		if i > 0 {
			n += len(", ")
		}
		if n+len(s) > MaxConvertNotesBytes {
			return notes[:i]
		}
		n += len(s)
	}
	return notes
}

// ParseRetryAfter reads a Retry-After header, which RFC 9110 allows in two
// shapes: delta-seconds, or an HTTP-date to retry at. Absent, unparseable, or a
// date already past is 0 (no hint) — the caller falls back to its own default.
func ParseRetryAfter(v string) time.Duration {
	if v == "" {
		return 0
	}
	if secs, err := strconv.ParseInt(v, 10, 64); err == nil {
		if secs <= 0 {
			return 0
		}
		return time.Duration(secs) * time.Second
	}
	if when, err := http.ParseTime(v); err == nil {
		if d := time.Until(when); d > 0 {
			return d
		}
	}
	return 0
}

// RetryAfterHeader reads the throttle hint off a response's headers. The pair is
// one hint in two units and `Retry-After-Ms` wins: that is the order the official
// Anthropic Go SDK reads them in, and LiteLLM's, and the Anthropic family sends
// the ms spelling. Reading only the seconds header makes an ms-only answer read
// as no hint, which buys the caller's default (5min of cooldown for a backend
// that asked for 20 seconds).
func RetryAfterHeader(h http.Header) time.Duration {
	if ms := h.Get("Retry-After-Ms"); ms != "" {
		if n, err := strconv.ParseInt(ms, 10, 64); err == nil && n > 0 {
			return time.Duration(n) * time.Millisecond
		}
	}
	return ParseRetryAfter(h.Get("Retry-After"))
}

// ClientRetryAfterSeconds is a Retry-After hint the ROUTER authors, in the
// seconds the header carries, bounded to [1, 10]. A backend's own hint is its own
// business; a hint written by this process lands in front of clients whose retry
// ladder stops obeying it long before 50 minutes (pi refuses a retry outright
// when the server-requested delay outlasts its max-retry-delay, 60s by default,
// and deepseek-harness drops the retry past its 10s cap), so an honest big hint
// authored here is a client-silent kill switch on the client's own retries.
// Below the bound a client retrying at its own backoff beats the cadence by a
// hair, so the floor is 1.
func ClientRetryAfterSeconds(d time.Duration) int {
	s := int((d.Milliseconds() + 999) / 1000)
	if s < 1 {
		return 1
	}
	return min(s, 10)
}

// metricsWriter wraps an http.ResponseWriter to track TTFB and response size.
type metricsWriter struct {
	http.ResponseWriter
	statusCode      int
	firstWrite      time.Time
	startTime       time.Time
	responseSize    int64
	bodyBuffer      *bytes.Buffer
	errorBody       []byte // first 4096 bytes of an error response, before tail trimming
	contentType     string
	contentEncoding string
	retryAfter      time.Duration // backend's Retry-After hint (0 = none)
	trace           TraceTap      // per-request trace capture (nil = off)
	injectStatus    bool          // set X-Router-Status at WriteHeader (router mode)
	// requestID sets X-Request-Id at WriteHeader (router mode). It can not be
	// stamped eagerly with the other router headers: the reverse proxy ADDs the
	// upstream's own values to the header map, so an eager Set would end up
	// beside a backend's `x-request-id` instead of replacing it.
	requestID string
}

func newMetricsWriter(w http.ResponseWriter, start time.Time) *metricsWriter {
	buf := bufPool.Get().(*bytes.Buffer)
	buf.Reset()
	return &metricsWriter{
		ResponseWriter: w,
		startTime:      start,
		statusCode:     http.StatusOK,
		bodyBuffer:     buf,
	}
}

func (m *metricsWriter) WriteHeader(code int) {
	m.statusCode = code
	m.contentType = m.ResponseWriter.Header().Get("Content-Type")
	m.contentEncoding = m.ResponseWriter.Header().Get("Content-Encoding")
	m.retryAfter = RetryAfterHeader(m.Header())
	if m.trace != nil {
		// A compressed body is bytes: the relay forwards it as-is and only the
		// metrics extractor decompresses it, so the trace stubs it (with size +
		// hash) instead of storing a wall of gzip.
		if m.contentEncoding != "" && m.contentEncoding != "identity" {
			m.trace.ResponseContentType("application/" + m.contentEncoding)
		} else {
			m.trace.ResponseContentType(m.contentType)
		}
	}
	if m.injectStatus {
		m.Header().Set("X-Router-Status", strconv.Itoa(code))
	}
	if m.requestID != "" {
		// Both names, because they are two headers, not two spellings: an
		// Anthropic backend stamps `request-id` and its SDK reads that one first
		// (res.Header.Get("request-id")), so mirroring only `x-request-id` leaves
		// the client quoting the provider's number, which no operator can look
		// up in this router's logs.
		m.Header().Set("X-Request-Id", m.requestID)
		m.Header().Set("Request-Id", m.requestID)
	}
	m.ResponseWriter.WriteHeader(code)
}

func (m *metricsWriter) Flush() {
	if flusher, ok := m.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// maxBufferedBodyBytes bounds the tail of the response body kept for usage
// extraction and error-body capture.
const maxBufferedBodyBytes = 256 * 1024

func (m *metricsWriter) Write(data []byte) (int, error) {
	if m.firstWrite.IsZero() {
		m.firstWrite = time.Now()
	}
	if m.statusCode >= 400 && len(m.errorBody) < 4096 {
		take := min(4096-len(m.errorBody), len(data))
		m.errorBody = append(m.errorBody, data[:take]...)
	}
	buffered := data
	if m.bodyBuffer.Len()+len(data) > maxBufferedBodyBytes {
		// Keep the LAST maxBufferedBodyBytes: usage and native timings sit at the
		// end of the body. The trim is total-minus-cap, not cap-minus-chunk.
		excess := m.bodyBuffer.Len() + len(data) - maxBufferedBodyBytes
		if excess >= m.bodyBuffer.Len() {
			// The single chunk alone exceeds the cap: keep its tail only in the
			// metrics window, never in the bytes forwarded to the client.
			m.bodyBuffer.Reset()
			buffered = data[len(data)-maxBufferedBodyBytes:]
		} else {
			m.bodyBuffer.Next(excess)
		}
	}
	m.bodyBuffer.Write(buffered)
	if m.trace != nil {
		m.trace.WriteResponse(data)
	}
	n, err := m.ResponseWriter.Write(data)
	m.responseSize += int64(n)
	return n, err
}

func (m *metricsWriter) metrics() ProxyMetrics {
	var ttfb int64
	if !m.firstWrite.IsZero() {
		ttfb = m.firstWrite.Sub(m.startTime).Milliseconds()
	}

	isStream := strings.Contains(m.contentType, "text/event-stream")
	pm := extractUsageFromResponse(m.bodyBuffer.Bytes(), m.contentEncoding, isStream)
	pm.StatusCode = m.statusCode
	if m.statusCode >= 400 {
		pm.ErrorBody = string(m.errorBody)
	}
	pm.TTFBMs = ttfb
	pm.ResponseSize = m.responseSize
	pm.RetryAfterMs = m.retryAfter.Milliseconds()

	// A binary audio response (audio.cpp TTS with the default WAV output) has no
	// body to parse, so the backend reports its timing in headers instead.
	if pm.AudioDurationMs == 0 {
		if v, err := strconv.ParseInt(m.ResponseWriter.Header().Get("X-AudioCPP-Audio-Duration-Ms"), 10, 64); err == nil {
			pm.AudioDurationMs = v
		}
	}
	if pm.AudioRTF == 0 {
		if v, err := strconv.ParseFloat(m.ResponseWriter.Header().Get("X-AudioCPP-RTF"), 64); err == nil {
			pm.AudioRTF = v
		}
	}

	return pm
}

// RewriteModelInBody parses the JSON body, replaces the "model" field, and returns the new body.
// Uses json.Marshal for correctness — byte-level replacement can miss edge cases
// with escaped characters in model names (e.g., GGUF names with / that may be
// escaped as \/ by json.Marshal but not matched by byte-level search).
// UseNumber keeps every integer verbatim: a plain Unmarshal turns numbers into
// float64, and an integer past 2^53 (a large seed, an id) silently changes
// value on the way to the backend.
func RewriteModelInBody(body []byte, newModel string) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		return nil, fmt.Errorf("unmarshal body: %w", err)
	}

	obj["model"] = newModel

	out, err := json.Marshal(obj)
	if err != nil {
		return nil, fmt.Errorf("marshal body: %w", err)
	}

	return out, nil
}

// DeclaredOutputBudget returns the request's declared output token budget: the
// larger of max_tokens and max_completion_tokens (both spellings can arrive
// together; the provider honours whichever it supports, so the larger keeps the
// TPM reservation an upper bound). 0 when neither is set. Used for TPM
// pre-call reservation.
func DeclaredOutputBudget(body []byte) int64 {
	var s struct {
		MaxTokens           *int64 `json:"max_tokens"`
		MaxCompletionTokens *int64 `json:"max_completion_tokens"`
	}
	if err := json.Unmarshal(body, &s); err != nil {
		return 0
	}
	var max int64
	if s.MaxTokens != nil && *s.MaxTokens > max {
		max = *s.MaxTokens
	}
	if s.MaxCompletionTokens != nil && *s.MaxCompletionTokens > max {
		max = *s.MaxCompletionTokens
	}
	return max
}

// modelRewriteWriter wraps a metricsWriter to replace the target model name
// with the original model name in JSON responses (both streaming and non-streaming).
// It wraps the metricsWriter so that metrics (TTFB, size, buffer) are captured
// for the actual data sent to the client.
type modelRewriteWriter struct {
	http.ResponseWriter
	oldModel      string
	newModel      string
	capturedModel string // backend model name captured before rewriting
	carry         []byte // tail held back: a model name may straddle a read boundary
}

func newModelRewriteWriter(mw *metricsWriter, oldModel, newModel string) *modelRewriteWriter {
	return &modelRewriteWriter{
		ResponseWriter: mw,
		oldModel:       oldModel,
		newModel:       newModel,
	}
}

// holdLen is how many trailing bytes to keep un-forwarded so a `"model":"..."`
// that straddles two upstream reads is still rewritten.
// pendingModelHold returns the number of trailing bytes of b that could still
// complete into a `"model":"<value>"` match once the next read arrives. It is
// len(b)-k, where k is the last `"model"` key whose value is not a closed
// string; when every model value is already closed it degrades to the longest
// trailing partial key (a lone quote up to `"model` — a key split across the
// boundary), which is at most 6 bytes; 0 for the common case (a fully-formed
// frame with no split key), in which case nothing is held and no per-chunk
// latency is added.
func pendingModelHold(b []byte) int {
	orig := b
	for {
		keyIdx := bytes.LastIndex(b, []byte(`"model"`))
		if keyIdx < 0 {
			break
		}
		endOfKey := keyIdx + len(`"model"`)
		// A longer key like "model_id" is not a model field — ignore and look earlier.
		if endOfKey < len(b) && IsJSONNameChar(b[endOfKey]) {
			b = b[:keyIdx]
			continue
		}
		colon := bytes.IndexByte(b[endOfKey:], ':')
		if colon < 0 {
			return len(b) - keyIdx // "model" present, value not started
		}
		valueStart := endOfKey + colon + 1
		for valueStart < len(b) && isWhitespace(b[valueStart]) {
			valueStart++
		}
		if valueStart >= len(b) || b[valueStart] != '"' {
			return len(b) - keyIdx // value not a started string
		}
		if FindJSONStringEnd(b, valueStart+1) < 0 {
			return len(b) - keyIdx // value string open at chunk end
		}
		break // last model value is closed; no earlier one can be split
	}
	// No open model value: the "model" key itself may straddle the boundary.
	// A trailing partial key (a lone quote up to `"model`) would be forwarded
	// now and the completed key would never match in the next buffer — its
	// opening quote is already on the wire — leaving the value un-rewritten.
	// Checked on orig: the loop's b may be truncated past a bogus key.
	const modelKey = `"model"`
	for l := len(modelKey) - 1; l >= 1; l-- {
		if bytes.HasSuffix(orig, []byte(modelKey[:l])) {
			return l
		}
	}
	return 0
}

func (r *modelRewriteWriter) Write(data []byte) (int, error) {
	// Prepend the tail held from the previous chunk: a model name split across
	// a read boundary only matches once both halves are buffered.
	buf := append(r.carry, data...)
	r.carry = nil
	rewritten, captured := rewriteModelInResponse(buf, r.oldModel, r.newModel)
	if r.capturedModel == "" && captured != "" {
		r.capturedModel = captured
	}
	hold := pendingModelHold(rewritten)
	if hold == 0 {
		return r.ResponseWriter.Write(rewritten)
	}
	if hold == len(rewritten) {
		// The whole chunk is a (partial) model field; hold it for the next read.
		r.carry = append([]byte(nil), rewritten...)
		return len(data), nil
	}
	// Copy the held tail: `rewritten` may alias the caller's read buffer, which
	// is reused on the next read, so a slice of it would be clobbered.
	flush := rewritten[:len(rewritten)-hold]
	r.carry = append([]byte(nil), rewritten[len(rewritten)-hold:]...)
	return r.ResponseWriter.Write(flush)
}

// Finish flushes the held tail at stream end. A trailing partial model value can
// no longer complete into a match, so forward it verbatim (the relay's own
// finish then delivers whatever that leaves pending).
func (r *modelRewriteWriter) Finish() {
	if len(r.carry) > 0 {
		_, _ = r.ResponseWriter.Write(r.carry)
		r.carry = nil
	}
}

func (r *modelRewriteWriter) Flush() {
	if flusher, ok := r.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// rewriteModelInResponse replaces model names in JSON response data.
// When oldModel != newModel: replaces "model":"oldModel" with "model":"newModel".
// When oldModel == newModel: replaces ANY "model":"X" with "model":"newModel"
// (the backend may return its actual model name even when we sent a different one).
// Returns the rewritten data and the captured backend model name (if any replacement was made).
func rewriteModelInResponse(data []byte, oldModel, newModel string) ([]byte, string) {
	if oldModel == "" || newModel == "" {
		return data, ""
	}

	if oldModel == newModel {
		// Backend may return its real model name (e.g., "unsloth/Qwen3...")
		// even when we sent "opus". Replace any model value with the client's model.
		result, captured := replaceAnyModelValue(data, newModel)
		return result, captured
	}

	result, n := replaceJSONModelValue(data, oldModel, newModel)
	if n == 0 {
		if bytes.Contains(data, []byte(`"model"`)) {
			log.Debugf("modelRewrite: found 'model' key but no match for %q in chunk: %s", oldModel, truncateBytes(data, 256))
		}
		return data, ""
	}
	log.Debugf("modelRewrite: replaced %d occurrence(s) of %q → %q", n, oldModel, newModel)
	return result, oldModel
}

// replaceAnyModelValue replaces any "model":"X" with "model":"newModel".
// Used when oldModel == newModel but the backend returns its actual model name.
// Returns the rewritten data and the first captured backend model name.
// `scan` walks forward looking for keys; `start` marks the unappended tail and
// only advances at a real match, so skipped keys never drop bytes.
func replaceAnyModelValue(data []byte, newModel string) ([]byte, string) {
	key := []byte(`"model"`)
	var result []byte
	var captured string
	start := 0
	scan := 0
	escaped := escapeJSONString(newModel)
	replacements := 0

	for {
		keyIdx := bytes.Index(data[scan:], key)
		if keyIdx < 0 {
			break
		}
		absKeyIdx := scan + keyIdx
		endOfKey := absKeyIdx + len(key)

		// Skip if it's a longer key like "model_id"
		if endOfKey < len(data) && IsJSONNameChar(data[endOfKey]) {
			scan = endOfKey
			continue
		}

		// Find colon
		colonIdx := bytes.Index(data[endOfKey:], []byte{':'})
		if colonIdx < 0 {
			break
		}
		valueStart := endOfKey + colonIdx + 1

		// Skip whitespace
		for valueStart < len(data) && isWhitespace(data[valueStart]) {
			valueStart++
		}
		if valueStart >= len(data) || data[valueStart] != '"' {
			scan = valueStart
			continue
		}

		// Find end of string value
		strStart := valueStart + 1
		strEnd := FindJSONStringEnd(data, strStart)
		if strEnd < 0 {
			scan = valueStart
			continue
		}
		// strEnd points to the closing quote
		currentValue := data[strStart:strEnd]

		// Skip if already the target model
		if bytes.Equal(currentValue, escaped) {
			scan = strEnd + 1
			continue
		}

		// Capture the first backend model name
		if captured == "" {
			captured = string(currentValue)
		}

		// Replace
		if result == nil {
			result = make([]byte, 0, len(data))
		}
		result = append(result, data[start:valueStart]...)
		result = append(result, '"')
		result = append(result, escaped...)
		result = append(result, '"')
		start = strEnd + 1
		scan = start
		replacements++
	}

	if result == nil {
		return data, ""
	}
	if replacements > 0 {
		log.Debugf("modelRewrite(any): replaced %d model value(s) → %q", replacements, newModel)
	}
	return append(result, data[start:]...), captured
}

// FindJSONStringEnd finds the closing quote of a JSON string starting at pos.
// Returns the index of the closing quote, or -1 if not found.
func FindJSONStringEnd(data []byte, pos int) int {
	for pos < len(data) {
		if data[pos] == '\\' {
			pos += 2 // skip escaped character
			continue
		}
		if data[pos] == '"' {
			return pos
		}
		pos++
	}
	return -1
}

// truncateBytes returns at most max bytes of b, suffixed with "..." when b is
// longer. It never mutates b: a plain append(b[:max], ...) would write the
// dots into b's own backing array (cap(b) >= len(b) > max), clobbering the
// live response/relay buffer that callers pass in for logging.
func truncateBytes(b []byte, max int) []byte {
	if len(b) <= max {
		return b
	}
	out := make([]byte, max+3)
	copy(out, b[:max])
	out[max], out[max+1], out[max+2] = '.', '.', '.'
	return out
}

// replaceJSONModelValue finds and replaces "model" values matching oldModel.
// Two cursors: `scan` walks forward looking for keys, `start` marks the
// unappended tail — it only advances at a real match, so skipped (non-matching
// or boundary-truncated) keys can never drop the bytes between matches.
func replaceJSONModelValue(data []byte, oldModel, newModel string) ([]byte, int) {
	key := []byte(`"model"`)
	replacements := 0
	var result []byte
	start := 0
	scan := 0

	for {
		keyIdx := bytes.Index(data[scan:], key)
		if keyIdx < 0 {
			break
		}
		absKeyIdx := scan + keyIdx
		endOfKey := absKeyIdx + len(key)

		// Verify it's the exact key
		if endOfKey < len(data) && IsJSONNameChar(data[endOfKey]) {
			scan = endOfKey
			continue
		}

		// Find colon
		colonIdx := bytes.Index(data[endOfKey:], []byte{':'})
		if colonIdx < 0 {
			break
		}
		valueStart := endOfKey + colonIdx + 1

		// Skip whitespace after colon
		for valueStart < len(data) && isWhitespace(data[valueStart]) {
			valueStart++
		}
		if valueStart >= len(data) || data[valueStart] != '"' {
			scan = valueStart
			continue
		}

		// Check if value matches oldModel
		escOld := escapeJSONString(oldModel)
		pattern := append([]byte{'"'}, escOld...)
		pattern = append(pattern, '"')

		if valueStart+len(pattern) > len(data) {
			break
		}
		if !bytes.Equal(data[valueStart:valueStart+len(pattern)], pattern) {
			scan = valueStart + 1
			continue
		}

		// Replace
		if result == nil {
			result = make([]byte, 0, len(data))
		}
		result = append(result, data[start:valueStart]...)
		result = append(result, '"')
		result = append(result, escapeJSONString(newModel)...)
		result = append(result, '"')
		start = valueStart + len(pattern)
		scan = start
		replacements++
	}

	if replacements == 0 {
		return data, 0
	}
	return append(result, data[start:]...), replacements
}

// escapeJSONString escapes a string for use in JSON.
func escapeJSONString(s string) []byte {
	b := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch c {
		case '"':
			b = append(b, '\\', '"')
		case '\\':
			b = append(b, '\\', '\\')
		case '\n':
			b = append(b, '\\', 'n')
		case '\r':
			b = append(b, '\\', 'r')
		case '\t':
			b = append(b, '\\', 't')
		case '\b':
			b = append(b, '\\', 'b')
		case '\f':
			b = append(b, '\\', 'f')
		default:
			if c < 0x20 {
				b = append(b, '\\', 'u', '0', '0',
					hex(c>>4), hex(c&0xF))
			} else {
				b = append(b, c)
			}
		}
	}
	return b
}

// hex returns the hex digit for a nibble (0-15).
func hex(n byte) byte {
	if n < 10 {
		return '0' + n
	}
	return 'a' + n - 10
}

// isJSONNameChar reports whether b is a valid JSON object key character.
func IsJSONNameChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_' || b == '-'
}

// isWhitespace reports whether b is a JSON whitespace character.
func isWhitespace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

// loopDetector wraps an http.ResponseWriter to detect when the backend
// gets stuck in an infinite loop, repeatedly sending the same content.
// Based on LiteLLM's REPEATED_STREAMING_CHUNK_LIMIT pattern.
//
// When a loop is detected, the detector cancels the request context
// (which cancels the upstream request) and sends an error frame to the client.
// 100 is LiteLLM's tuned number for the same guard (`REPEATED_STREAMING_CHUNK_LIMIT`,
// 20 in the pattern this was first written against), and the short-content rule in
// Write is what makes that number survivable: a model streaming whitespace, quotes
// or newlines repeats SHORT deltas legitimately, and a false trip is expensive
// twice over now that opencode and pi retry the error frame this detector authors.
const loopDetectionWindow = 100 // number of recent SSE contents to track

// loopShortContentLen is the delta length at and below which a repeat is not
// evidence of a loop: whitespace, a newline, a quote, a list bullet, a bracket.
// LiteLLM resets its counter on content this short for the same reason.
const loopShortContentLen = 2

type loopDetector struct {
	http.ResponseWriter
	ctx context.Context
	// anthropic is the CLIENT's dialect (path-keyed, exactly as sendMidStreamError
	// is): the loop frame it authors must be readable by that client's SDK.
	anthropic bool
	// Ring buffer of recent SSE text contents
	recent   []string
	index    int
	count    int // number of contents seen
	detected bool
	written  bool
}

func newLoopDetector(w http.ResponseWriter, ctx context.Context, anthropic bool) *loopDetector {
	return &loopDetector{
		ResponseWriter: w,
		ctx:            ctx,
		anthropic:      anthropic,
		recent:         make([]string, loopDetectionWindow),
	}
}

// WriteHeader records that the response has started. Without it d.written
// would stay false after a normal response, and a loop detected later would
// call sendLoopError's WriteHeader(500): a second WriteHeader, which net/http
// ignores on the wire while metricsWriter records the second status.
func (d *loopDetector) WriteHeader(code int) {
	if d.written {
		return
	}
	d.written = true
	d.ResponseWriter.WriteHeader(code)
}

func (d *loopDetector) Write(data []byte) (int, error) {
	if d.detected {
		return 0, fmt.Errorf("stream loop detected: backend is repeating content")
	}

	// Extract text content from SSE events
	contents := extractSSEContents(data)
	for _, content := range contents {
		if content == "" {
			continue
		}
		// Skip non-content events (role, tool calls, etc.)
		if len(content) > 1024 {
			content = content[:1024]
		}
		// A repeated SHORT delta is not evidence of a loop: a model streaming
		// whitespace, newlines, quotes, brackets or list bullets fills a stream
		// with identical one- and two-char deltas legitimately. LiteLLM resets its
		// counter on content this short; skipping the count is the same rule with
		// no state to reset, and it is what lets the window stay small enough to
		// cut a real loop (which repeats real content) early.
		if len(content) <= loopShortContentLen {
			continue
		}
		d.recent[d.index%loopDetectionWindow] = content
		d.index++
		d.count++

		if d.count >= loopDetectionWindow {
			if d.allRecentIdentical() {
				d.detected = true
				// Cancel upstream request
				if err := d.sendLoopError(); err != nil {
					return 0, err
				}
				return 0, fmt.Errorf("stream loop detected: backend is repeating content")
			}
		}
	}

	d.written = true // the response has started; a later loop frame is appended
	return d.ResponseWriter.Write(data)
}

// Flush forwards the flush down the writer chain so SSE events reach the
// client as they are produced. Without this, net/http buffers response writes
// in ~4KB lumps and the client receives short responses as one blob at the end
// — a delivery pattern that triggers client-side chunk-concatenation bugs
// (e.g. opencode #7692).
func (d *loopDetector) Flush() {
	if flusher, ok := d.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func (d *loopDetector) allRecentIdentical() bool {
	first := d.recent[0]
	if first == "" {
		return false
	}
	for i := 1; i < loopDetectionWindow; i++ {
		if d.recent[i] != first {
			return false
		}
	}
	return true
}

func (d *loopDetector) sendLoopError() error {
	// Write through the underlying writer, not d.Write: the detected guard must
	// not swallow the error frame we are sending to the client. The frame is a
	// control event, so it goes out in the CLIENT's dialect, for the reason
	// spelled out on sendMidStreamError: an Anthropic SDK silently drops a bare
	// data: frame, which would leave the client a truncated answer and no error.
	var event string
	if d.anthropic {
		event = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\"," +
			"\"message\":\"Generation stopped: model appears to be stuck in a loop.\"}}\n\n"
	} else {
		errJSON := `{"choices":[{"finish_reason":"error","delta":{"content":"Generation stopped: model appears to be stuck in a loop."}}]}`
		event = "data: " + errJSON + "\n\n"
	}

	if !d.written {
		d.written = true
		h := d.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		// Below d.WriteHeader on purpose: d.written is already true, and this is
		// the one place a header may still be written (detection before any
		// normal write).
		d.ResponseWriter.WriteHeader(http.StatusInternalServerError)
	}

	_, err := d.ResponseWriter.Write([]byte(event))
	if flusher, ok := d.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
	return err
}

// translateWriter sits between the SSE relay (which hands it complete
// blank-line-terminated frames) and the heartbeat writers. SSE frames are
// translated frame by frame; a JSON body is buffered to the end and translated in
// one pass, because an Anthropic client can not parse a partial Chat Completions
// object.
type translateWriter struct {
	http.ResponseWriter
	tr      StreamTranslator
	json    bool
	jsonBuf []byte
	pass    bool
}

func newTranslateWriter(w http.ResponseWriter, tr StreamTranslator) *translateWriter {
	return &translateWriter{ResponseWriter: w, tr: tr}
}

// setJSON arms JSON buffering. StreamProxy already learns the response kind from
// the upstream headers and arms the relay the same way. Nil-safe: passthrough
// traffic never builds this writer.
func (t *translateWriter) setJSON(on bool) {
	if t != nil {
		t.json = on
	}
}

// passthrough stops translating, for a frame that is already in the client's
// dialect (sendMidStreamError keys on the client's path) — and delivers whatever
// the translator is still holding. On an SSE stream that is nothing (bytes went
// out as they arrived); on a buffered JSON body it is the whole partial answer,
// and dropping it would hand the client a 200 with no body at all, which is the
// truncated-answer-with-no-error failure this repo refuses.
func (t *translateWriter) passthrough() {
	if t == nil {
		return
	}
	t.pass = true
	if b := t.takeBuf(); len(b) > 0 {
		if _, err := t.ResponseWriter.Write(b); err != nil {
			log.Warnf("translateWriter: partial body write failed: %v", err)
		}
	}
}

func (t *translateWriter) Write(data []byte) (int, error) {
	if t == nil {
		return len(data), nil
	}
	if t.pass {
		return t.ResponseWriter.Write(data)
	}
	if !t.json {
		for _, frame := range t.tr.WriteFrame(data) {
			if _, err := t.ResponseWriter.Write(frame); err != nil {
				return 0, err
			}
		}
		return len(data), nil
	}
	if len(t.jsonBuf)+len(data) > MaxTranslatedBody {
		log.Warnf("translateWriter: response exceeds %d bytes, relaying untranslated", MaxTranslatedBody)
		t.pass = true
		// The chunk that crossed the threshold goes out with the prefix it
		// follows — relaying the response untranslated means relaying all of it.
		_, err := t.ResponseWriter.Write(append(t.takeBuf(), data...))
		return len(data), err
	}
	t.jsonBuf = append(t.jsonBuf, data...)
	return len(data), nil
}

func (t *translateWriter) takeBuf() []byte {
	b := t.jsonBuf
	t.jsonBuf = nil
	return b
}

// Flush forwards the flush downstream without translating anything. Embedding
// http.ResponseWriter does NOT put Flush in this type's method set, so without
// this the relay's per-frame write+flush would stop at this writer and the client
// would receive the whole stream as one lump at stream end.
func (t *translateWriter) Flush() {
	if f, ok := t.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// finish delivers what the translator still owes: the frames that close open
// blocks, or the translated JSON body. Nil-safe, like the rest of the calls
// StreamProxy makes on it.
func (t *translateWriter) finish() {
	if t == nil || t.pass {
		return
	}
	if !t.json {
		for _, frame := range t.tr.FinishFrames() {
			if _, err := t.ResponseWriter.Write(frame); err != nil {
				log.Warnf("translateWriter: frame write failed: %v", err)
			}
		}
	} else if b := t.takeBuf(); len(b) > 0 {
		translated, err := t.tr.TranslateJSON(b)
		if err != nil {
			log.Warnf("translateWriter: json translation failed, relaying native body: %v", err)
			translated = b
		}
		if _, err := t.ResponseWriter.Write(translated); err != nil {
			log.Warnf("translateWriter: translated body write failed: %v", err)
		}
	}
	if f, ok := t.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// extractSSEContents extracts streamed prose from SSE data events: OpenAI
// choices[0].delta content/reasoning_content (string or multimodal text parts),
// Anthropic delta text/thinking, and Responses' top-level string delta
// (response.output_text.delta). Repeated reasoning, thinking or Responses text
// otherwise streams past the loop detector unseen.
func extractSSEContents(data []byte) []string {
	var contents []string
	dataStr := string(data)

	// Append string content or the text parts of a multimodal content array.
	appendText := func(v any) {
		switch x := v.(type) {
		case string:
			if x != "" {
				contents = append(contents, x)
			}
		case []any:
			for _, part := range x {
				if p, ok := part.(map[string]any); ok {
					if text, ok := p["text"].(string); ok && text != "" {
						contents = append(contents, text)
					}
				}
			}
		}
	}

	// Split by "data:" prefix (with optional leading whitespace after colon)
	for line := range strings.SplitSeq(dataStr, "data:") {
		line = strings.TrimPrefix(line, " ")
		if len(line) < 2 {
			continue
		}
		// Take only up to the newline
		if nl := strings.IndexByte(line, '\n'); nl >= 0 {
			line = line[:nl]
		}
		if line == "[DONE]" {
			continue
		}
		if len(line) < 2 {
			continue
		}

		// Extract content from JSON; fragments that are not JSON objects
		// (event: lines, partial frames) are skipped, not logged
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal([]byte(line), &obj); err != nil {
			log.Debugf("extractSSEContents: failed to parse SSE data line: %v", err)
			continue
		}

		// OpenAI format: choices[0].delta.content / reasoning_content
		if choices, ok := obj["choices"].([]any); ok && len(choices) > 0 {
			if choice, ok := choices[0].(map[string]any); ok {
				if delta, ok := choice["delta"].(map[string]any); ok {
					appendText(delta["content"])
					appendText(delta["reasoning_content"])
				}
			}
		}
		// Anthropic format: delta.text / delta.thinking; Responses format:
		// top-level delta string (response.output_text.delta).
		if delta, ok := obj["delta"].(map[string]any); ok {
			appendText(delta["text"])
			appendText(delta["thinking"])
		} else {
			appendText(obj["delta"])
		}
	}

	return contents
}

// IsBackendAnswer reports an error that IS a backend's own HTTP answer (its status
// and body), as opposed to a transport failure. It is the distinction that decides
// what a client may be told: a backend answer carries no internal topology, while a
// Go `*url.Error` names the backend's host and port.
func IsBackendAnswer(err error) bool {
	var se *StreamErrorResponse
	var ue *UpstreamResponseError
	return errors.As(err, &se) || errors.As(err, &ue)
}

// MidStreamError is returned when the backend fails after headers have already
// been sent to the client. Unlike pre-response errors, mid-stream errors cannot
// trigger fallback because the client already received a partial response.
type MidStreamError struct {
	Err     error
	Written int64 // bytes written to client before the error
}

func (e *MidStreamError) Error() string {
	return fmt.Sprintf("mid-stream error after %d bytes: %v", e.Written, SanitizeError(e.Err))
}

func (e *MidStreamError) Unwrap() error {
	return SanitizeError(e.Err)
}

// StreamErrorResponse is returned when the backend answers a 5xx whose body is
// already-accumulated SSE stream frames (a backend that died mid-generation
// after buffering output). Nothing was written to the client, so the router can
// retry or fall back instead of forwarding an unparseable response.
type StreamErrorResponse struct {
	StatusCode int
	Body       string
}

func (e *StreamErrorResponse) Error() string {
	body := e.Body
	if len(body) > 512 {
		body = body[:512] + "..."
	}
	return fmt.Sprintf("backend returned HTTP %d with SSE-form error body: %q", e.StatusCode, body)
}

// UpstreamResponseError is a backend answer the router can hand to the next
// attempt: the backend said 429/5xx, and NOT ONE byte of that response reached
// the client. The status, headers (Retry-After included) and a bounded body are
// carried so the router can retry elsewhere and, if no backend serves the
// request, deliver this answer verbatim instead of inventing a proxy status.
type UpstreamResponseError struct {
	StatusCode int
	Header     http.Header
	Body       *bytes.Buffer
}

func (e *UpstreamResponseError) Error() string {
	body := e.Body.String()
	if len(body) > 512 {
		body = body[:512] + "..."
	}
	return fmt.Sprintf("backend returned HTTP %d: %q", e.StatusCode, body)
}

// retryableUpstreamStatus reports whether a status the backend answered with is
// one the router should try to serve from another backend: 429 (this backend is
// throttled; the next one may not be) and any 5xx (the backend's own failure).
// Every other 4xx is the client's request being wrong, which reads the same at
// every backend — retrying it elsewhere only hides the reason.
func retryableUpstreamStatus(status int) bool {
	return status == http.StatusTooManyRequests || status >= 500
}

// looksLikeStreamFrameBody reports whether body reads as SSE text frames
// (starts with a "data:", "event:", or comment line).
func looksLikeStreamFrameBody(body []byte) bool {
	trimmed := bytes.TrimLeft(body, " \t\r\n")
	return len(trimmed) > 0 &&
		(bytes.HasPrefix(trimmed, []byte("data:")) ||
			bytes.HasPrefix(trimmed, []byte("event:")) ||
			bytes.HasPrefix(trimmed, []byte(": ")))
}

// StreamProxy forwards the request and streams the response directly to the writer.
// Returns an error on network failure (before any headers are written to w).
// HTTP 5xx responses are NOT treated as errors — they are forwarded to the client.
// Two exceptions are buffered and returned instead, so the router can retry or
// fall back with nothing sent: a 5xx whose body is already SSE stream frames
// (*StreamErrorResponse), and a 429/5xx with a body small enough to hold
// (*UpstreamResponseError, up to 32KB — an oversized body is relayed as-is).
// If originalModel is non-empty and differs from targetModel, the "model" field
// in the response is rewritten from targetModel back to originalModel so the
// client sees its own model name.
// If rh is non-nil, X-Router-* headers are injected into the response and
// rh.Proxy (when set) routes the upstream request through that HTTP proxy.
// If strip is true, injected stream-usage artifacts (empty-choice SSE
// frames appended by upstreams that received stream_options.include_usage) are
// filtered from the client stream while still being captured in metrics.
// If ping is non-nil, SSE heartbeats are injected into text/event-stream
// responses when the upstream stays silent for KeepAliveIdle (client read
// timeouts during long backend pauses). ping carries the protocol-appropriate
// heartbeat frame (Anthropic "event: ping" or an OpenAI SSE comment).
//
// Mid-stream errors (backend disconnects after headers are sent) are detected
// and returned as *MidStreamError. The client receives an error event appended
// to the stream, but fallback is not possible because headers are already sent.
// NormalizeBaseURL applies the router's default scheme to a backend base URL.
func NormalizeBaseURL(rawURL string) string {
	if !strings.Contains(rawURL, "://") {
		return "https://" + rawURL
	}
	return rawURL
}

func StreamProxy(ctx context.Context, targetURL string, apiKey string, req *http.Request, w http.ResponseWriter, targetModel, originalModel string, rh *RouterHeaders, strip bool, ping []byte) (*ProxyMetrics, error) {
	rawURL := NormalizeBaseURL(targetURL)

	target, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("parse target URL: %w", SanitizeError(err))
	}

	// A conversion aims the request at the dialect's endpoint; "" = the client's
	// own path. The mid-stream and loop-detector error frames keep keying on
	// req.URL.Path — that is the client's dialect, which is what the client reads.
	reqPath := req.URL.Path
	if rh != nil && rh.UpstreamPath != "" {
		reqPath = rh.UpstreamPath
	}
	targetBase := strings.TrimRight(target.Path, "/")
	targetPath := targetBase + reqPath
	// URL dedup: a server URL that already ends with /v1 plus a request path
	// that starts with /v1 would otherwise produce /v1/v1/... — drop the
	// redundant prefix so the two merge into a single /v1.
	if strings.HasSuffix(targetBase, "/v1") && strings.HasPrefix(reqPath, "/v1") {
		targetPath = targetBase + reqPath[len("/v1"):]
	} else if strings.HasSuffix(targetBase, "/v1") {
		// The inverse: llama.cpp serves TTS (and the STT alias) at the ROOT
		// (/tts, /audio/transcriptions), so a server URL that carries /v1 for
		// its chat endpoints must lose it for those paths. Without this a single
		// llama.cpp server could not serve both chat and audio.
		targetPath = strings.TrimSuffix(targetBase, "/v1") + reqPath
	}

	start := time.Now()
	baseW := w
	var ka *silenceWriter
	// Per-request keepalive override, resolved as: X-Router-KeepAlive header
	// (seconds, clamped [1,300], "0" disables) > server-configured
	// rh.KeepAliveIdle > global KeepAliveIdle.
	kaIdle := KeepAliveIdle
	if rh != nil && rh.KeepAliveIdle > 0 {
		kaIdle = rh.KeepAliveIdle
	}
	if h := req.Header.Get("X-Router-KeepAlive"); h != "" {
		if n, err := strconv.Atoi(h); err == nil {
			switch {
			case n == 0:
				kaIdle = 0
			case n < 1:
				kaIdle = time.Second
			case n > 300:
				kaIdle = 300 * time.Second
			default:
				kaIdle = time.Duration(n) * time.Second
			}
		}
	}
	if ping != nil && kaIdle > 0 {
		ka = newSilenceWriter(w, kaIdle, ping)
		defer ka.Stop()
		baseW = ka
	}
	// The wait-signal writer sits between the upstream response and the
	// client-facing writers: it monitors silence and injects "still waiting"
	// frames when the upstream stays quiet for WaitSignalIdle. This keeps
	// client SDK read loops alive during long backend think times, preventing
	// "Request timed out" retries that waste work.
	ws := newSilenceWriter(baseW, WaitSignalIdle, ping)
	defer ws.Stop()
	// The translator is the last writer that restyles bytes: it sits above the
	// relay (so it sees whole frames, not TCP chunks) and below both silence
	// writers (so a heartbeat is emitted in the client's dialect and never
	// re-enters the translator), while metricsWriter, modelRewriteWriter and the
	// trace tap stay on the native side of it. A passthrough request does not pay
	// for it at all: no writer is built, exactly as with the trace tap.
	var tw *translateWriter
	if rh != nil && rh.Translate != nil {
		tw = newTranslateWriter(ws, rh.Translate)
	}
	var relayTo http.ResponseWriter = ws
	if tw != nil {
		relayTo = tw
	}
	clientW := newSSERelay(relayTo, strip)
	mw := newMetricsWriter(clientW, start)
	defer bufPool.Put(mw.bodyBuffer) //nolint:errcheck
	mrw := newModelRewriteWriter(mw, targetModel, originalModel)
	var rw http.ResponseWriter = mrw

	// Inject X-Router-* headers: eager ones (Server/Server-Name) now,
	// X-Router-Status at WriteHeader time via metricsWriter.
	if rh != nil {
		SetRouterHeaders(rw, rh)
		mw.injectStatus = true
		mw.requestID = rh.RequestID
		mw.trace = rh.Trace
	}

	// Wrap with loop detector to catch backends that get stuck repeating content.
	// Its frame is authored in the client's dialect (the client's path, as for
	// sendMidStreamError below — a converted attempt's upstream path is not it).
	ld := newLoopDetector(rw, ctx, strings.Contains(req.URL.Path, "/messages"))

	// Direct the request
	//
	// The upstream request does NOT inherit the client context's cancellation:
	// as soon as the client context is canceled mid-stream, net/http closes the
	// upstream connection — which a reverse-proxy backend (llama.cpp router
	// mode) reads as "client canceled" and aborts the generation the client is
	// about to retry from scratch. Instead the response is drained to
	// completion (see drainUpstreamBody), so the backend finishes naturally.
	// Deadline-based timeouts from the original context are preserved.
	detachedCtx := context.WithoutCancel(req.Context())
	if dl, ok := req.Context().Deadline(); ok {
		var cancel context.CancelFunc
		detachedCtx, cancel = context.WithDeadline(detachedCtx, dl)
		defer cancel()
	}
	// The stream watchdog cancels this (nothing else does), so a wedged backend
	// ends the attempt instead of wedging it. It is a child of the detached
	// context on purpose: the client leaving must never reach the backend here.
	streamCtx, cancelStream := context.WithCancel(detachedCtx)
	defer cancelStream()
	proxyReq := req.Clone(streamCtx)
	// req.Clone inherits the client's Host header; net/http sends Request.Host
	// when set, so a direct backend would see the client's host instead of its
	// own. Clearing it lets net/http derive the Host from the target URL.
	proxyReq.Host = ""
	proxyReq.URL.Scheme = target.Scheme
	proxyReq.URL.Host = target.Host
	proxyReq.URL.Path = targetPath
	proxyReq.URL.RawQuery = req.URL.RawQuery
	proxyReq.Header = proxyReq.Header.Clone()
	if apiKey != "" {
		// Set BOTH authentication conventions: OpenAI-compatible upstreams
		// expect `Authorization: Bearer`, Anthropic-compatible ones (and
		// llama.cpp's /v1/messages) expect `x-api-key`. Forcing x-api-key
		// also overwrites the client's own key — Claude Code authenticates
		// with a personal x-api-key that must not reach (or be checked
		// against) the configured upstream. llama.cpp validates
		// `Authorization` first and falls back to `X-Api-Key`, so setting
		// both satisfies either check.
		proxyReq.Header.Set("x-api-key", apiKey)
		proxyReq.Header.Set("Authorization", "Bearer "+apiKey)
	}
	for name, value := range staticHeaders(rh) {
		// A gateway in front of the backend can require a header the client has
		// no business choosing (a tenant id, an internal routing tag), so the
		// configured value overwrites whatever the client sent under that name.
		proxyReq.Header.Set(name, value)
	}
	proxyReq.Header.Del("Host")
	// The encoding of the UPSTREAM response is the router's decision, not the
	// client's: every writer in the chain (the model rewriter, the SSE frame
	// buffer, the loop detector, the dialect translator) reads the response bytes,
	// and none of them can match anything inside a gzip member. Node's fetch
	// advertises gzip by default, so a compressing backend would hand the client
	// its own model name and un-framed events, silently - usage extraction is the
	// one reader that decompresses, so even the metrics stay clean. A server may
	// always answer identity, and this also keeps a gzipping proxy off the SSE
	// latency path. (LiteLLM forces the same thing for its streamed audio path.)
	proxyReq.Header.Set("Accept-Encoding", "identity")
	// The X-Router-* request namespace is the client's instructions to US (retry
	// budget, heartbeat interval, routing/conversion overrides). A backend has no
	// use for any of it, and on a converted attempt the upstream request is a
	// clone of the client's, so scrub the whole namespace here — the one place
	// every attempt's request passes through. (Our own X-Router-* response
	// headers are written later, on the way out.)
	for h := range proxyReq.Header {
		if strings.HasPrefix(h, "X-Router-") {
			proxyReq.Header.Del(h)
		}
	}
	// GetBody is deliberately NOT cleared: it is what lets net/http replay this
	// POST on a fresh connection after it failed to write it on a stale pooled
	// keep-alive (transport.shouldRetryRequest). The router sets it to the bytes of
	// the attempt in flight, so a replay repeats that attempt.
	proxyReq.RequestURI = "" // Must be empty for client requests (Clone preserves the server-side value)

	// Execute the upstream request (shared client with connection pooling, or a
	// per-proxy client when the server configures one for this protocol).
	client := upstreamClient
	if rh != nil && (rh.Proxy != "" || rh.ResponseHeaderTimeout > 0 || rh.InsecureTLS || rh.TLSCACert != "") {
		transport, transportErr := transportFor(rh.Proxy, rh.ResponseHeaderTimeout, rh.InsecureTLS, rh.TLSCACert)
		if transportErr != nil {
			return nil, transportErr
		}
		client = &http.Client{Transport: transport, CheckRedirect: NoRedirect}
	}
	upstreamResp, err := client.Do(proxyReq)
	if err != nil {
		// Pre-response error — no headers written to client yet.
		// Fallback is possible.
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("upstream request failed: %w", SanitizeError(err))
	}
	defer func() {
		if err := upstreamResp.Body.Close(); err != nil {
			log.Errorf("failed to close upstream response body: %v", err)
		}
	}()

	// A dying backend may answer 5xx with a body of already-accumulated SSE
	// frames (its buffered stream). No SSE client can parse such a response —
	// forwarding it changes a crash into "stream idle timeout" noise. Nothing
	// has been written to the client yet, so treat it as a retryable failure.
	// `pre` carries the peeked bytes into the normal relay below when the body
	// turns out to be a real error payload (5xx forwarding stays unchanged).
	var pre []byte
	var readErr error
	if retryableUpstreamStatus(upstreamResp.StatusCode) {
		const peekLimit = 32 * 1024
		pre, readErr = io.ReadAll(io.LimitReader(upstreamResp.Body, peekLimit+1))
		if readErr == nil && looksLikeStreamFrameBody(pre) {
			m := mw.metrics()
			m.StatusCode = upstreamResp.StatusCode
			return &m, &StreamErrorResponse{StatusCode: upstreamResp.StatusCode, Body: string(pre)}
		}
		// An oversized body is not worth buffering for one retry: relay it.
		if readErr != nil || len(pre) <= peekLimit {
			// The peek path never writes through mw, so mw.WriteHeader (which is
			// where Retry-After is normally captured) never ran for this response.
			mw.retryAfter = RetryAfterHeader(upstreamResp.Header)
			m := mw.metrics()
			m.StatusCode = upstreamResp.StatusCode
			errorBody := pre
			if len(errorBody) > 4096 {
				errorBody = errorBody[:4096]
			}
			m.ErrorBody = string(errorBody)
			if readErr != nil {
				return &m, fmt.Errorf("read upstream HTTP %d error response: %w", upstreamResp.StatusCode, SanitizeError(readErr))
			}
			return &m, &UpstreamResponseError{
				StatusCode: upstreamResp.StatusCode,
				Header:     upstreamResp.Header.Clone(),
				Body:       bytes.NewBuffer(pre),
			}
		}
	}

	// Copy response headers
	headers := ld.Header()
	// Copy response headers. The upstream does not author the router's own
	// namespace: a backend, or a chained router in front of one, can set
	// X-Router-* itself, and maps.Copy would overwrite the authoritative values
	// SetRouterHeaders and router.Handle wrote into this same map.
	for k := range upstreamResp.Header {
		if strings.HasPrefix(strings.ToLower(k), "x-router-") {
			upstreamResp.Header.Del(k)
		}
	}
	maps.Copy(headers, upstreamResp.Header)
	// The response body may be rewritten (model names change the byte length),
	// so drop length/framing headers and let Go compute correct chunked framing.
	headers.Del("Transfer-Encoding")
	headers.Del("Content-Length")

	// Arm heartbeats and wait signals for SSE streams: while the backend thinks
	// (or pauses between tokens) the client would otherwise see silence long
	// enough to trip its read timeout. Heartbeats use protocol-appropriate
	// frames (Anthropic "event: ping" or OpenAI comment); wait signals use a
	// custom `router_wait` event that SDKs ignore but that keeps the TCP read
	// side alive.
	contentType := upstreamResp.Header.Get("Content-Type")
	isStream := strings.Contains(contentType, "text/event-stream")
	isJSON := strings.Contains(contentType, "application/json")
	if ka != nil && isStream {
		ka.Start()
	}
	if ws != nil && isStream {
		ws.Start()
	}
	// The stream watchdog. It arms for SSE only, and measures the gap between
	// reads, so a backend that keeps producing tokens is never touched no matter
	// how long the generation runs; the heartbeats it competes with are the answer
	// to a backend that is merely slow to think.
	var lastRead atomic.Int64
	if isStream && StreamIdleTimeout > 0 {
		lastRead.Store(time.Now().UnixNano())
		interval := max(250*time.Millisecond, min(StreamIdleTimeout/4, 5*time.Second))
		go func() {
			tick := time.NewTicker(interval)
			defer tick.Stop()
			for {
				select {
				case <-streamCtx.Done():
					return
				case <-req.Context().Done():
					// The client is gone: the post-disconnect drain owns this
					// connection now, bounded by UpstreamDrainTimeout, and its whole
					// purpose is letting the backend finish the generation. A watchdog
					// for a live client's stream must not be the thing that cuts that
					// generation short.
					return
				case <-tick.C:
					if time.Since(time.Unix(0, lastRead.Load())) > StreamIdleTimeout {
						log.Warnf("[%s] upstream silent for %v mid-stream — cancelling the attempt",
							req.URL.Path, StreamIdleTimeout)
						cancelStream()
						return
					}
				}
			}
		}()
	}
	// Non-SSE bodies (JSON, and the raw audio of TTS/STT streams) have no frames
	// to split: framing them would hold bytes for a blank line that never
	// arrives, turning a streamed clip into one delivery at stream end.
	clientW.setRaw(!isStream)
	tw.setJSON(!isStream)

	// Write status code (triggers TTFB and X-Router-Status injection)
	ld.WriteHeader(upstreamResp.StatusCode)

	// Stream the response body, chunk by chunk, to detect mid-stream errors.
	// `pending` holds bytes already read while inspecting a 5xx response above.
	buf := make([]byte, 32*1024)
	firstChunk := true
	pending := pre
	for {
		chunk := pending
		pending = nil
		var readErr error
		if chunk == nil {
			var n int
			n, readErr = upstreamResp.Body.Read(buf)
			if n > 0 {
				chunk = buf[:n]
				lastRead.Store(time.Now().UnixNano())
			}
		}
		if chunk != nil {
			// Log first chunk for debugging model rewrite
			if firstChunk {
				firstChunk = false
				debug := chunk
				if len(debug) > 512 {
					debug = debug[:512]
				}
				log.Debugf("upstream first chunk: %s", debug)
			}
			_, writeErr := ld.Write(chunk)
			if writeErr != nil {
				// Loop detected: the error event was already appended to the stream
				// and headers are sent. Classify as mid-stream so the router does
				// not attempt fallback (a second response would corrupt the stream).
				if ld.detected {
					m := mw.metrics()
					m.BackendModel = mrw.capturedModel
					return &m, &MidStreamError{Err: fmt.Errorf("stream loop detected: backend is repeating content"), Written: m.ResponseSize}
				}
				// Error writing to client (e.g., client disconnect)
				if ctx.Err() != nil {
					// The frontend is gone, but the upstream must not be told
					// "client canceled": a reverse-proxy backend (llama.cpp
					// router mode) aborts the generation on connection close,
					// wasting the run and forcing the client to regenerate from
					// scratch on its next attempt. Drain the remaining response
					// instead so the backend finishes the generation naturally.
					if UpstreamDrainTimeout > 0 {
						drainUpstreamBody(upstreamResp.Body, UpstreamDrainTimeout)
					}
					m := mw.metrics()
					m.BackendModel = mrw.capturedModel
					return &m, ctx.Err()
				}
				// The status header has already gone out, so this write failure is
				// also mid-stream: retrying would append a second response.
				m := mw.metrics()
				m.BackendModel = mrw.capturedModel
				return &m, &MidStreamError{Err: fmt.Errorf("write to client: %w", writeErr), Written: m.ResponseSize}
			}
			// Flush after every chunk so the client receives each SSE event as it
			// is produced (proper relay behavior), instead of net/http's 4KB-buffered
			// lumps that make clients mis-split concatenated frames.
			ld.Flush()
		}

		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			// Mid-stream error from upstream
			if ctx.Err() != nil {
				m := mw.metrics()
				m.BackendModel = mrw.capturedModel
				return &m, ctx.Err()
			}
			// Send an error event only where the client can parse one. Binary and
			// other raw bodies must keep their original bytes; JSON retains the
			// existing buffered-answer behavior.
			tw.passthrough()
			if isStream || isJSON {
				sendMidStreamError(ld, readErr, strings.Contains(req.URL.Path, "/messages"))
			}
			m := mw.metrics()
			m.BackendModel = mrw.capturedModel
			return &m, &MidStreamError{Err: readErr, Written: m.ResponseSize}
		}
	}

	// Check if loop was detected (proxy may have returned after context cancellation)
	if ld.detected {
		m := mw.metrics()
		m.BackendModel = mrw.capturedModel
		return &m, fmt.Errorf("stream loop detected: backend is repeating content")
	}

	// Deliver any bytes the relay is still holding (e.g. a trailing frame the
	// backend closed without a blank-line terminator). Regular flush no longer
	// pushes pending bytes mid-stream (it must not fragment data lines), so the
	// relay gets an explicit finish at stream end. The model rewrite runs
	// upstream of the relay, so flush its held tail first; the relay then
	// delivers whatever that leaves pending.
	mrw.Finish()
	clientW.finish()
	tw.finish()

	m := mw.metrics()
	m.BackendModel = mrw.capturedModel
	return &m, nil
}

// sendMidStreamError appends an error event to the ongoing stream to inform
// the client that the backend disconnected mid-stream. The frame shape is
// protocol-specific: OpenAI clients parse bare data: frames, but Anthropic
// SDKs only dispatch frames carrying a recognized event: type and silently
// drop everything else — a bare data: frame on a /messages stream would leave
// the client with a truncated message and no error. So for Anthropic streams
// the standard `event: error` frame is sent, which the SDK turns into an API
// error. Real newlines terminate the SSE event. The message text is fixed — see
// midStreamErrorMessage.
// midStreamErrorMessage is what the client is told when the backend dies
// mid-stream. The Go transport error it replaces is a `*url.Error` naming the
// backend's host and port, and those bytes leave the trust boundary in every
// screenshot and bug report. The phrase is one both pi's and
// deepseek-harness's retry classifiers list
// (`upstream.?sse.?stream.?failed`), so a fixed text is still actionable. The
// real error is logged.
const midStreamErrorMessage = "upstream SSE stream failed"

func sendMidStreamError(w http.ResponseWriter, err error, anthropic bool) {
	var errEvent string
	if anthropic {
		errEvent = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"" +
			midStreamErrorMessage + "\"}}\n\n"
	} else {
		errEvent = "data: {\"choices\":[{\"finish_reason\":\"error\",\"delta\":{\"content\":\"[error: " +
			midStreamErrorMessage + "]\"}}]}\n\n"
	}
	_, writeErr := w.Write([]byte(errEvent))
	if writeErr != nil {
		log.Errorf("failed to send mid-stream error event to client: %v", writeErr)
	}
	log.Errorf("backend died mid-stream, client sent %q: %v", midStreamErrorMessage, SanitizeError(err))
	// Flush immediately
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

// drainUpstreamBody reads the upstream response body to completion, discarding
// the bytes. Used when the client connection is already gone: the upstream TCP
// connection stays open so a reverse-proxy backend finishes the generation
// instead of seeing a closed socket (i.e. cancel) mid-stream. Bounded by
// timeout so a wedged backend cannot pin the handler goroutine forever.
// The read runs in its own goroutine because a blocking Read never returns to
// a deadline checked between reads; closing the body on expiry is what
// unblocks it.
func drainUpstreamBody(body io.ReadCloser, timeout time.Duration) {
	done := make(chan struct{})
	go func() {
		defer close(done)
		buf := make([]byte, 32*1024)
		for {
			if _, err := body.Read(buf); err != nil {
				return
			}
		}
	}()
	select {
	case <-done:
	case <-time.After(timeout):
		_ = body.Close()
		<-done
	}
}
