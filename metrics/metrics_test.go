package metrics

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"llm-api-router/domain"
)

func TestNew(t *testing.T) {
	s := New(100)
	if s == nil {
		t.Fatal("New returned nil")
	}
	recent := s.Recent()
	if len(recent) != 0 {
		t.Errorf("expected empty recent, got %d", len(recent))
	}
	summaries := s.Summaries()
	if len(summaries) != 0 {
		t.Errorf("expected empty summaries, got %d", len(summaries))
	}
}

// A failed attempt has no measured latency: charging it as a zero sample
// would drag min/average and the P50/P95/P99 buckets down with a value that
// was never measured. Counts and status classes are the only charge.
func TestRecordAttemptChargesCountsNotLatency(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Timestamp: time.Now(), Model: "m", ServerID: "s1", StatusCode: 200,
		LatencyMs: 100, TTFBMs: 50, CachedTokens: 0,
	})
	s.RecordAttempt("s1", 502)

	sum := s.Summaries()["server:s1"]
	if sum.TotalRequests != 2 {
		t.Errorf("TotalRequests = %d, want 2 (served + failed attempt)", sum.TotalRequests)
	}
	if sum.ErrorCount != 1 {
		t.Errorf("ErrorCount = %d, want 1", sum.ErrorCount)
	}
	if sum.MinLatencyMs != 100 {
		t.Errorf("MinLatencyMs = %d, want 100 (the failed attempt has no sample)", sum.MinLatencyMs)
	}
	if sum.LatencyMsSum != 100 {
		t.Errorf("LatencyMsSum = %d, want 100", sum.LatencyMsSum)
	}
	if sum.AvgLatencyMs != 100 {
		t.Errorf("AvgLatencyMs = %v, want 100", sum.AvgLatencyMs)
	}
	if len(sum.LatencyMsBuckets) > 0 && sum.LatencyMsBuckets[0] != 0 {
		t.Errorf("zero bucket = %d, want 0 (no invented sample)", sum.LatencyMsBuckets[0])
	}
}

func TestAddAndRecent(t *testing.T) {
	s := New(100)

	now := time.Now()
	m := domain.RequestMetric{
		Timestamp:        now,
		Model:            "gpt-4",
		TargetModel:      "gpt-4",
		ServerID:         "s1",
		StatusCode:       200,
		LatencyMs:        1000,
		TTFBMs:           200,
		ResponseSize:     5000,
		WasFallback:      false,
		PromptTokens:     50,
		CompletionTokens: 100,
		TotalTokens:      150,
		CachedTokens:     10,
	}
	s.Add(m)

	recent := s.Recent()
	if len(recent) != 1 {
		t.Fatalf("expected 1 recent, got %d", len(recent))
	}

	got := recent[0]
	if got.Model != "gpt-4" {
		t.Errorf("Model = %q, want %q", got.Model, "gpt-4")
	}
	if got.LatencyMs != 1000 {
		t.Errorf("LatencyMs = %d, want 1000", got.LatencyMs)
	}
	if got.TTFBMs != 200 {
		t.Errorf("TTFBMs = %d, want 200", got.TTFBMs)
	}
	if got.PrefillTimeMs != 200 {
		t.Errorf("PrefillTimeMs = %d, want 200", got.PrefillTimeMs)
	}
	if got.DecodeTimeMs != 800 {
		t.Errorf("DecodeTimeMs = %d, want 800", got.DecodeTimeMs)
	}
}

func TestAddComputedFields(t *testing.T) {
	s := New(100)

	s.Add(domain.RequestMetric{
		Model:            "gpt-4",
		ServerID:         "s1",
		StatusCode:       200,
		LatencyMs:        1000,
		TTFBMs:           200,
		PromptTokens:     50,
		CompletionTokens: 100,
	})

	recent := s.Recent()
	got := recent[0]

	if got.PrefillTokPerSec < 249 || got.PrefillTokPerSec > 251 {
		t.Errorf("PrefillTokPerSec = %f, want ~250", got.PrefillTokPerSec)
	}
	// 99 tokens after the first, over the 800ms decode window.
	if got.DecodeTokPerSec < 123.2 || got.DecodeTokPerSec > 124.3 {
		t.Errorf("DecodeTokPerSec = %f, want ~123.75", got.DecodeTokPerSec)
	}
}

func TestAddNegativeDecodeTime(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:      "gpt-4",
		ServerID:   "s1",
		StatusCode: 200,
		LatencyMs:  100,
		TTFBMs:     200,
	})
	recent := s.Recent()
	if recent[0].DecodeTimeMs != 0 {
		t.Errorf("DecodeTimeMs = %d, want 0", recent[0].DecodeTimeMs)
	}
}

func TestAddNoTokens(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:      "gpt-4",
		ServerID:   "s1",
		StatusCode: 200,
		LatencyMs:  100,
		TTFBMs:     50,
	})
	recent := s.Recent()
	if recent[0].PrefillTokPerSec != 0 {
		t.Errorf("PrefillTokPerSec = %f, want 0", recent[0].PrefillTokPerSec)
	}
	if recent[0].DecodeTokPerSec != 0 {
		t.Errorf("DecodeTokPerSec = %f, want 0", recent[0].DecodeTokPerSec)
	}
}

func TestRingBuffer(t *testing.T) {
	s := New(3)

	for range 10 {
		s.Add(domain.RequestMetric{
			Model:    "gpt-4",
			ServerID: "s1",
		})
	}

	recent := s.Recent()
	if len(recent) != 3 {
		t.Errorf("expected 3 recent, got %d", len(recent))
	}
}

func TestSummaries(t *testing.T) {
	s := New(100)

	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, LatencyMs: 100, TTFBMs: 50, PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30, ResponseSize: 100})
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, LatencyMs: 200, TTFBMs: 100, PromptTokens: 20, CompletionTokens: 40, TotalTokens: 60, ResponseSize: 200})
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 500, LatencyMs: 300, TTFBMs: 150, PromptTokens: 0, CompletionTokens: 0, TotalTokens: 0, ResponseSize: 50})

	summaries := s.Summaries()

	modelSum, ok := summaries["gpt-4"]
	if !ok {
		t.Fatal("summary for gpt-4 not found")
	}

	if modelSum.TotalRequests != 3 {
		t.Errorf("TotalRequests = %d, want 3", modelSum.TotalRequests)
	}
	if modelSum.SuccessCount != 2 {
		t.Errorf("SuccessCount = %d, want 2", modelSum.SuccessCount)
	}
	if modelSum.ErrorCount != 1 {
		t.Errorf("ErrorCount = %d, want 1", modelSum.ErrorCount)
	}
	if modelSum.MinLatencyMs != 100 {
		t.Errorf("MinLatencyMs = %d, want 100", modelSum.MinLatencyMs)
	}
	if modelSum.MaxLatencyMs != 300 {
		t.Errorf("MaxLatencyMs = %d, want 300", modelSum.MaxLatencyMs)
	}
	if modelSum.TotalPromptTok != 30 {
		t.Errorf("TotalPromptTok = %d, want 30", modelSum.TotalPromptTok)
	}
	if modelSum.TotalCompleteTok != 60 {
		t.Errorf("TotalCompleteTok = %d, want 60", modelSum.TotalCompleteTok)
	}
	if modelSum.TotalBytes != 350 {
		t.Errorf("TotalBytes = %d, want 350", modelSum.TotalBytes)
	}
}

func TestSummariesFallbackCount(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, WasFallback: false})
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s2", StatusCode: 200, WasFallback: true})

	summaries := s.Summaries()
	modelSum := summaries["gpt-4"]
	if modelSum.FallbackCount != 1 {
		t.Errorf("FallbackCount = %d, want 1", modelSum.FallbackCount)
	}

	serverSum := summaries["server:s1"]
	if serverSum.FallbackCount != 0 {
		t.Errorf("server s1 FallbackCount = %d, want 0", serverSum.FallbackCount)
	}

	serverSum2 := summaries["server:s2"]
	if serverSum2.FallbackCount != 1 {
		t.Errorf("server s2 FallbackCount = %d, want 1", serverSum2.FallbackCount)
	}
}

func TestSummariesTargetModel(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", TargetModel: "gpt-4o", ServerID: "s1", StatusCode: 200})
	// Empty target (pass-through rule) falls back to the incoming model.
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200})
	// Same target model on a different server stays a separate summary.
	s.Add(domain.RequestMetric{Model: "gpt-4", TargetModel: "gpt-4o", ServerID: "s2", StatusCode: 200})

	summaries := s.Summaries()

	if sum := summaries["target:s1:gpt-4o"]; sum.TotalRequests != 1 {
		t.Errorf("target:s1:gpt-4o TotalRequests = %d, want 1", sum.TotalRequests)
	}
	if sum := summaries["target:s1:gpt-4"]; sum.TotalRequests != 1 {
		t.Errorf("target:s1:gpt-4 TotalRequests = %d, want 1", sum.TotalRequests)
	}
	if sum := summaries["target:s2:gpt-4o"]; sum.TotalRequests != 1 {
		t.Errorf("target:s2:gpt-4o TotalRequests = %d, want 1", sum.TotalRequests)
	}
	if _, ok := summaries["target:gpt-4o"]; ok {
		t.Error("cross-server target summaries must not be merged")
	}
}

func TestSummariesNegativeCachedTokens(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, CachedTokens: -1})
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, CachedTokens: 5})

	summaries := s.Summaries()
	modelSum := summaries["gpt-4"]
	if modelSum.TotalCachedTok != 5 {
		t.Errorf("TotalCachedTok = %d, want 5", modelSum.TotalCachedTok)
	}
}

// The two usage conventions nest the cache counters differently: OpenAI's
// prompt_tokens already contains prompt_tokens_details.cached_tokens, while
// Anthropic's input_tokens sits next to cache_read_input_tokens. The GUI's
// Cache hit column divides by this sum, so a double count would halve the
// ratio for every OpenAI-flavoured backend.
func TestSummariesTotalInputTokPerConvention(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model: "openai-style", ServerID: "s1", StatusCode: 200, APIType: domain.APITypeOpenAI,
		PromptTokens: 1000, CachedTokens: 1000, CacheCreationTokens: 200,
	})
	s.Add(domain.RequestMetric{
		Model: "anthropic-style", ServerID: "s1", StatusCode: 200, APIType: domain.APITypeAnthropic,
		PromptTokens: 500, CachedTokens: 300, CacheCreationTokens: 100,
	})

	summaries := s.Summaries()
	if got := summaries["openai-style"].TotalInputTok; got != 1000 {
		t.Errorf("OpenAI TotalInputTok = %d, want 1000 (cached is inside prompt_tokens)", got)
	}
	if got := summaries["anthropic-style"].TotalInputTok; got != 900 {
		t.Errorf("Anthropic TotalInputTok = %d, want 900 (input + cache read + cache write)", got)
	}
}

func TestSummariesWeightedAverages(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model: "gpt-4", ServerID: "s1", StatusCode: 200,
		LatencyMs: 1000, TTFBMs: 100,
		PromptTokens: 100, CompletionTokens: 200,
	})
	s.Add(domain.RequestMetric{
		Model: "gpt-4", ServerID: "s1", StatusCode: 200,
		LatencyMs: 2000, TTFBMs: 200,
		PromptTokens: 200, CompletionTokens: 400,
	})

	summaries := s.Summaries()
	modelSum := summaries["gpt-4"]

	if modelSum.AvgLatencyMs != 1500 {
		t.Errorf("AvgLatencyMs = %f, want 1500", modelSum.AvgLatencyMs)
	}

	if modelSum.AvgTTFBMs != 150 {
		t.Errorf("AvgTTFBMs = %f, want 150", modelSum.AvgTTFBMs)
	}
}

func TestReset(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200})
	s.Reset()

	recent := s.Recent()
	if len(recent) != 0 {
		t.Errorf("expected empty after reset, got %d", len(recent))
	}
	summaries := s.Summaries()
	if len(summaries) != 0 {
		t.Errorf("expected empty summaries after reset, got %d", len(summaries))
	}
}

func TestRecentReturnsCopy(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", LatencyMs: 100})

	recent := s.Recent()
	recent[0].LatencyMs = 999

	recent2 := s.Recent()
	if recent2[0].LatencyMs == 999 {
		t.Error("Recent() should return a copy")
	}
}

func TestSummariesReturnsCopy(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt-4", ServerID: "s1", StatusCode: 200, LatencyMs: 100})

	summaries := s.Summaries()
	sum := summaries["gpt-4"]
	sum.TotalRequests = 999

	summaries2 := s.Summaries()
	if summaries2["gpt-4"].TotalRequests == 999 {
		t.Error("Summaries() should return a copy")
	}
}

func TestDecodeTokPerSecCountsTokensAfterTheFirstOne(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:            "gpt-4",
		ServerID:         "s1",
		StatusCode:       200,
		LatencyMs:        1100,
		TTFBMs:           200,
		PromptTokens:     50,
		CompletionTokens: 10,
	})

	// The first token is what TTFB measures, so the decode window produced the
	// N-1 that followed it: 9 tokens in 900ms is 10 tok/s. Counting all 10
	// reports 11.11, a rate 11% too high on a 10-token answer and 100% too high
	// on a 2-token one.
	got := s.Recent()[0]
	if got.DecodeTokPerSec < 9.9 || got.DecodeTokPerSec > 10.1 {
		t.Errorf("DecodeTokPerSec = %f, want ~10 (the tokens after the first, over the decode window)", got.DecodeTokPerSec)
	}
}

func TestDecodeTokPerSecIsNotMeasuredForASingleToken(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:            "gpt-4",
		ServerID:         "s1",
		StatusCode:       200,
		LatencyMs:        1000,
		TTFBMs:           200,
		PromptTokens:     50,
		CompletionTokens: 1,
	})

	// One token is the token TTFB already accounts for: the decode window held
	// nothing, so any rate for it is invented. LiteLLM's stream latency per
	// output token returns no value for the same case (prometheus.py).
	got := s.Recent()[0]
	if got.DecodeTokPerSec != 0 {
		t.Errorf("DecodeTokPerSec = %f, want 0 (no decode interval to measure)", got.DecodeTokPerSec)
	}
}

func TestNativeTimingsPreferred(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:                 "gpt-4",
		ServerID:              "s1",
		StatusCode:            200,
		LatencyMs:             1000,
		TTFBMs:                300,
		PromptTokens:          500,
		CompletionTokens:      200,
		NativePromptMs:        150,     // server reports 150ms for prompt processing
		NativePredictedMs:     600,     // server reports 600ms for token generation
		NativePromptTokPerSec: 3333.33, // 500 / 0.15
		NativeDecodeTokPerSec: 333.33,  // 200 / 0.6
	})

	recent := s.Recent()
	got := recent[0]

	// Should use native timings, not wall-clock TTFB
	if got.PrefillTimeMs != 150 {
		t.Errorf("PrefillTimeMs = %d, want 150 (from native timings)", got.PrefillTimeMs)
	}
	if got.DecodeTimeMs != 600 {
		t.Errorf("DecodeTimeMs = %d, want 600 (from native timings)", got.DecodeTimeMs)
	}
	// Should use native tok/s, not wall-clock calculated
	if got.PrefillTokPerSec < 3333 || got.PrefillTokPerSec > 3334 {
		t.Errorf("PrefillTokPerSec = %f, want ~3333.33 (from native)", got.PrefillTokPerSec)
	}
	if got.DecodeTokPerSec < 333 || got.DecodeTokPerSec > 334 {
		t.Errorf("DecodeTokPerSec = %f, want ~333.33 (from native)", got.DecodeTokPerSec)
	}
}

func TestNativeTimingsFallbackToWallClock(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{
		Model:            "gpt-4",
		ServerID:         "s1",
		StatusCode:       200,
		LatencyMs:        1000,
		TTFBMs:           200,
		PromptTokens:     50,
		CompletionTokens: 100,
		// No native timings — should fall back to wall-clock
	})

	recent := s.Recent()
	got := recent[0]

	if got.PrefillTimeMs != 200 {
		t.Errorf("PrefillTimeMs = %d, want 200 (TTFB fallback)", got.PrefillTimeMs)
	}
	if got.DecodeTimeMs != 800 {
		t.Errorf("DecodeTimeMs = %d, want 800 (latency - TTFB fallback)", got.DecodeTimeMs)
	}
}

func TestAddSummariesByRequestClass(t *testing.T) {
	s := New(100)
	s.Add(domain.RequestMetric{Model: "gpt", ServerID: "s1", StatusCode: 200, Class: "chat",
		PromptTokens: 100, CachedTokens: 50, CacheCreationTokens: 50})
	s.Add(domain.RequestMetric{Model: "gpt", ServerID: "s1", StatusCode: 200, Class: "chat",
		PromptTokens: 100, CachedTokens: 0})
	s.Add(domain.RequestMetric{Model: "gpt", ServerID: "s1", StatusCode: 200, Class: "messages",
		PromptTokens: 10, CachedTokens: -1})

	summaries := s.Summaries()
	chat, ok := summaries["class:chat"]
	if !ok {
		t.Fatalf("summaries %v missing class:chat", keys(summaries))
	}
	if chat.TotalRequests != 2 {
		t.Errorf("requests = %d, want 2", chat.TotalRequests)
	}
	// Cache hit is read off the group's token sums by the GUI, so the sums must
	// be complete: 50 cached out of 200+50+50 prompt-side tokens.
	if chat.TotalCachedTok != 50 || chat.TotalPromptTok != 200 || chat.TotalCacheCreationTok != 50 {
		t.Errorf("token sums = cached %d prompt %d new %d, want 50/200/50",
			chat.TotalCachedTok, chat.TotalPromptTok, chat.TotalCacheCreationTok)
	}
	if _, ok := summaries["class:messages"]; !ok {
		t.Error("every class must get its own summary")
	}
}

func keys(m map[string]domain.Summary) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func TestSummaryNativeRateWithZeroTokensDoesNotProduceNaN(t *testing.T) {
	// Native timings can carry a rate with no usage object at all: zero token
	// counts next to a positive rate must not divide by a zero denominator.
	s := New(100)
	s.Add(domain.RequestMetric{Model: "m", ServerID: "s1", StatusCode: 200,
		NativePromptTokPerSec: 100, NativeDecodeTokPerSec: 50})
	sum := s.summaries["m"]
	if math.IsNaN(sum.AvgPrefillTokSec) || math.IsNaN(sum.AvgDecodeTokSec) {
		t.Errorf("NaN rates: prefill=%v decode=%v", sum.AvgPrefillTokSec, sum.AvgDecodeTokSec)
	}
	if _, err := json.Marshal(sum); err != nil {
		t.Errorf("summary is not JSON-serializable: %v", err)
	}
}

func TestRecordAttemptDoesNotDiluteAverageLatency(t *testing.T) {
	// A failed attempt charges counts and status classes only; it has no
	// latency sample, so it must not enter the average's denominator.
	s := New(100)
	s.RecordAttempt("s1", 502)
	s.Add(domain.RequestMetric{Model: "m", ServerID: "s1", StatusCode: 200, LatencyMs: 100, TTFBMs: 50})
	sum := s.summaries["server:s1"]
	if sum.AvgLatencyMs != 100 {
		t.Errorf("AvgLatencyMs = %v, want 100 (a failed attempt carries no latency sample)", sum.AvgLatencyMs)
	}
	if sum.AvgTTFBMs != 50 {
		t.Errorf("AvgTTFBMs = %v, want 50", sum.AvgTTFBMs)
	}
}
