package domain

import "time"

// RequestMetric holds performance data for a single proxied request.
type RequestMetric struct {
	Timestamp           time.Time `json:"timestamp"`
	Model               string    `json:"model"`
	TargetModel         string    `json:"target_model"`
	BackendModel        string    `json:"backend_model"`
	ServerID            string    `json:"server_id"`
	StatusCode          int       `json:"status_code"`
	ErrorBody           string    `json:"error_body"`
	LatencyMs           int64     `json:"latency_ms"`
	TTFBMs              int64     `json:"ttfb_ms"`
	ResponseSize        int64     `json:"response_size"`
	WasFallback         bool      `json:"was_fallback"`
	PromptTokens        int       `json:"prompt_tokens"`
	CompletionTokens    int       `json:"completion_tokens"`
	TotalTokens         int       `json:"total_tokens"`
	CachedTokens        int       `json:"cached_tokens"`
	ReasoningTokens     int       `json:"reasoning_tokens"`
	CacheCreationTokens int       `json:"cache_creation_tokens"`
	DraftTokens         int       `json:"draft_tokens"`
	DraftTokensAccepted int       `json:"draft_tokens_accepted"`
	APIType             APIType   `json:"api_type"`
	APIEndpoint         string    `json:"api_endpoint"`

	// UpstreamEndpoint is the path the serving attempt actually used, Convert
	// names the conversion (`messages>chat`, empty = none), ConvertNotes lists
	// what a deliberate drop cost. The client's own endpoint stays in APIEndpoint:
	// the class table answers "what did the client send".
	UpstreamEndpoint string   `json:"upstream_endpoint,omitempty"`
	Convert          string   `json:"convert,omitempty"`
	ConvertNotes     []string `json:"convert_notes,omitempty"`

	ClientIP string `json:"client_ip"`

	// RequestID correlates a metric row with the client's own log: the client's
	// X-Request-ID when it sent one, else the id the router generated (the same
	// value the X-Router-Request-Id response header carries).
	RequestID string `json:"request_id,omitempty"`

	// Request shape, classified by heuristic on every request (0 tokens):
	// the endpoint class plus the signs a byte scan saw (stream, tools:<n>,
	// images:<n>, …). Aggregated into `class:<label>` summaries.
	Class    string   `json:"class,omitempty"`
	Features []string `json:"features,omitempty"`

	PrefillTimeMs         int64   `json:"prefill_time_ms"`
	DecodeTimeMs          int64   `json:"decode_time_ms"`
	PrefillTokPerSec      float64 `json:"prefill_tok_per_sec"`
	DecodeTokPerSec       float64 `json:"decode_tok_per_sec"`
	NativePromptMs        float64 `json:"native_prompt_ms"`
	NativePredictedMs     float64 `json:"native_predicted_ms"`
	NativePromptTokPerSec float64 `json:"native_prefill_tok_per_sec"`
	NativeDecodeTokPerSec float64 `json:"native_decode_tok_per_sec"`
	NativeQueueMs         float64 `json:"native_queue_ms"`

	// Audio endpoints (TTS/STT) have no tokens to report. What a backend does
	// report is the length of the audio and how fast it was produced
	// (rtf = wall ms per ms of audio); zero on text endpoints.
	AudioDurationMs int64   `json:"audio_duration_ms,omitempty"`
	AudioRTF        float64 `json:"audio_rtf,omitempty"`

	// Jev auto-routing decision (empty/zero on static rules): the chosen
	// candidate, its confidence, how long the decision took, the decision model,
	// why that candidate won, and tokens the decision itself cost.
	JevChoice     string  `json:"jev_choice,omitempty"`
	JevConfidence float64 `json:"jev_confidence,omitempty"`
	JevLatencyMs  int64   `json:"jev_latency_ms,omitempty"`
	JevModel      string  `json:"jev_model,omitempty"`
	JevReason     string  `json:"jev_reason,omitempty"`
	JevTokens     int     `json:"jev_tokens,omitempty"`
	JevScores     string  `json:"jev_scores,omitempty"`
}

// Summary aggregates metrics for a group (by model, server, etc.).
type Summary struct {
	TotalRequests int `json:"total_requests"`
	// MeasuredRequests counts the samples that entered the latency averages.
	// A failed attempt (RecordAttempt) charges counts and status classes only,
	// so TotalRequests is not the average's denominator. Internal bookkeeping,
	// not serialized.
	MeasuredRequests int     `json:"-"`
	SuccessCount     int     `json:"success_count"`
	ErrorCount       int     `json:"error_count"`
	FallbackCount    int     `json:"fallback_count"`
	AvgLatencyMs     float64 `json:"avg_latency_ms"`
	MinLatencyMs     int64   `json:"min_latency_ms"`
	MaxLatencyMs     int64   `json:"max_latency_ms"`
	AvgTTFBMs        float64 `json:"avg_ttfb_ms"`
	TotalBytes       int64   `json:"total_bytes"`
	TotalPromptTok   int     `json:"total_prompt_tokens"`
	// TotalInputTok is the whole input context of the group — the cache-hit
	// denominator. OpenAI's prompt_tokens already contains its cached tokens,
	// Anthropic's input_tokens does not, so the two conventions can not be
	// summed into one field without double counting one of them.
	TotalInputTok         int     `json:"total_input_tokens"`
	TotalCompleteTok      int     `json:"total_completion_tokens"`
	TotalTokens           int     `json:"total_tokens"`
	TotalCachedTok        int     `json:"total_cached_tokens"`
	TotalReasoningTok     int     `json:"total_reasoning_tokens"`
	TotalCacheCreationTok int     `json:"total_cache_creation_tokens"`
	AvgPrefillTokSec      float64 `json:"avg_prefill_tok_per_sec"`
	AvgDecodeTokSec       float64 `json:"avg_decode_tok_per_sec"`
	// StatusClassCount counts requests per HTTP-status class ("2xx", "3xx",
	// "4xx", "5xx", "transport" for a request that never got a response). The
	// aggregate ErrorCount can not tell a backend that is throttling us from one
	// that is dying, and those two need opposite answers.
	StatusClassCount map[string]int `json:"status_class_count,omitempty"`
	// LatencyMsBuckets/TTFBMsBuckets are cumulative histogram bucket counts over
	// fixed bounds (see LatencyBucketsMs), so a Prometheus scrape can compute
	// quantiles — avg/min/max alone hide the tail, which is what paging is about.
	LatencyMsBuckets []int `json:"latency_ms_buckets,omitempty"`
	TTFBMsBuckets    []int `json:"ttfb_ms_buckets,omitempty"`
	LatencyMsSum     int64 `json:"latency_ms_sum"`
	TTFBMsSum        int64 `json:"ttfb_ms_sum"`
}

// LatencyBucketsMs are the histogram upper bounds (ms) shared by the latency and
// TTFB histograms: whole seconds and their halves across the range a local LLM
// generation actually spans, from a fast non-streaming reply to a long stream.
var LatencyBucketsMs = []int64{50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000, 120000, 300000}

// StatusClass names the histogram bucket of an HTTP status for metrics: 0 (no
// response at all — a transport failure) is its own class, because throttling,
// dying and unreachable need to be told apart.
func StatusClass(status int) string {
	switch {
	case status == 0:
		return "transport"
	case status < 300:
		return "2xx"
	case status < 400:
		return "3xx"
	case status < 500:
		return "4xx"
	}
	return "5xx"
}

// AddLatencyBucket adds one sample to a cumulative histogram (a sample lands in
// every bucket whose bound it fits, plus the implicit +Inf bucket, which is the
// last element — so len(buckets) == len(LatencyBucketsMs)+1).
func AddLatencyBucket(buckets []int, ms int64) []int {
	if buckets == nil {
		buckets = make([]int, len(LatencyBucketsMs)+1)
	}
	for i, bound := range LatencyBucketsMs {
		if ms <= bound {
			buckets[i]++
		}
	}
	buckets[len(buckets)-1]++
	return buckets
}
