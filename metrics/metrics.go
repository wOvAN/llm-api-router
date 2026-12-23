package metrics

import (
	"maps"
	"slices"
	"sync"
	"sync/atomic"

	"llm-api-router/domain"
)

// Store holds metrics in memory with a ring buffer for recent requests
// and aggregated summaries.
type Store struct {
	mu             sync.RWMutex
	recentRequests []domain.RequestMetric
	ringIndex      int
	ringCount      int
	summaries      map[string]*domain.Summary
	maxRecent      int
	activeRequests atomic.Int64
}

// New creates a new metrics store.
func New(maxRecent int) *Store {
	return &Store{
		recentRequests: make([]domain.RequestMetric, maxRecent),
		summaries:      make(map[string]*domain.Summary),
		maxRecent:      maxRecent,
	}
}

// Add records a new request metric.
func (s *Store) Add(m domain.RequestMetric) {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Use native llama-server timings when available; fall back to wall-clock.
	if m.NativePromptMs > 0 {
		m.PrefillTimeMs = int64(m.NativePromptMs)
	} else {
		m.PrefillTimeMs = m.TTFBMs
	}

	if m.NativePredictedMs > 0 {
		m.DecodeTimeMs = int64(m.NativePredictedMs)
	} else {
		m.DecodeTimeMs = max(m.LatencyMs-m.TTFBMs, 0)
	}

	// Use native tok/s when available; fall back to wall-clock calculation.
	if m.NativePromptTokPerSec > 0 {
		m.PrefillTokPerSec = m.NativePromptTokPerSec
	} else if m.PrefillTimeMs > 0 && m.PromptTokens > 0 {
		m.PrefillTokPerSec = float64(m.PromptTokens) / (float64(m.PrefillTimeMs) / 1000.0)
	}

	if m.NativeDecodeTokPerSec > 0 {
		m.DecodeTokPerSec = m.NativeDecodeTokPerSec
	} else if m.DecodeTimeMs > 0 && m.CompletionTokens > 1 {
		// TTFB is the first token's time, so the decode window produced the
		// N-1 tokens after it. Counting all N overstates the rate by 1/N, and a
		// one-token answer has no decode interval at all — reporting one for it
		// invents a throughput nobody measured.
		m.DecodeTokPerSec = float64(m.CompletionTokens-1) / (float64(m.DecodeTimeMs) / 1000.0)
	}

	s.recentRequests[s.ringIndex] = m
	s.ringIndex = (s.ringIndex + 1) % s.maxRecent
	if s.ringCount < s.maxRecent {
		s.ringCount++
	}

	s.updateSummary(m.Model, m, true)
	s.updateSummary("server:"+m.ServerID, m, true)
	// Empty target (pass-through rule) means the target is the incoming model.
	// Keyed by server+target so the same model on different servers stays
	// separate. Server ID comes first: it must not contain ':' (model names
	// may — ollama-style qwen3:32b).
	target := m.TargetModel
	if target == "" {
		target = m.Model
	}
	s.updateSummary("target:"+m.ServerID+":"+target, m, true)
	// Requests of the same shape aggregate together (chat vs speech vs …), so
	// the GUI's table machinery and the cache-hit maths work per class too.
	if m.Class != "" {
		s.updateSummary("class:"+m.Class, m, true)
	}
}

// updateSummary folds one metric into a group. measured=false charges only
// counts and status classes: a failed attempt has no latency sample, and a
// zero would read as a measurement.
func (s *Store) updateSummary(key string, m domain.RequestMetric, measured bool) {
	sum, ok := s.summaries[key]
	if !ok {
		sum = &domain.Summary{}
		s.summaries[key] = sum
	}

	sum.TotalRequests++
	if m.StatusCode >= 200 && m.StatusCode < 300 {
		sum.SuccessCount++
	} else {
		sum.ErrorCount++
	}
	if sum.StatusClassCount == nil {
		sum.StatusClassCount = make(map[string]int, 5)
	}
	sum.StatusClassCount[domain.StatusClass(m.StatusCode)]++
	if m.WasFallback {
		sum.FallbackCount++
	}
	if measured {
		sum.MeasuredRequests++
		sum.LatencyMsBuckets = domain.AddLatencyBucket(sum.LatencyMsBuckets, m.LatencyMs)
		sum.TTFBMsBuckets = domain.AddLatencyBucket(sum.TTFBMsBuckets, m.TTFBMs)
		sum.LatencyMsSum += m.LatencyMs
		sum.TTFBMsSum += m.TTFBMs

		if sum.MinLatencyMs == 0 || m.LatencyMs < sum.MinLatencyMs {
			sum.MinLatencyMs = m.LatencyMs
		}
		if m.LatencyMs > sum.MaxLatencyMs {
			sum.MaxLatencyMs = m.LatencyMs
		}

		sum.AvgLatencyMs = (sum.AvgLatencyMs*float64(sum.MeasuredRequests-1) + float64(m.LatencyMs)) / float64(sum.MeasuredRequests)
		sum.AvgTTFBMs = (sum.AvgTTFBMs*float64(sum.MeasuredRequests-1) + float64(m.TTFBMs)) / float64(sum.MeasuredRequests)
	}
	sum.TotalBytes += m.ResponseSize

	sum.TotalPromptTok += m.PromptTokens
	// Cache-hit denominator: the request's whole input context. The Anthropic
	// spelling reports cache reads/writes next to input_tokens, the OpenAI
	// spelling nests them inside prompt_tokens, so only the Anthropic path adds
	// them (a CachedTokens of -1 means "usage not reported").
	input := m.PromptTokens
	if m.APIType == domain.APITypeAnthropic {
		if m.CachedTokens > 0 {
			input += m.CachedTokens
		}
		input += m.CacheCreationTokens
	}
	sum.TotalInputTok += input
	sum.TotalCompleteTok += m.CompletionTokens
	sum.TotalTokens += m.TotalTokens
	if m.CachedTokens >= 0 {
		sum.TotalCachedTok += m.CachedTokens
	}
	sum.TotalReasoningTok += m.ReasoningTokens
	sum.TotalCacheCreationTok += m.CacheCreationTokens

	// A native rate can arrive with no usage object at all (zero token counts):
	// a zero denominator would produce NaN, which encoding/json can not write.
	if m.PrefillTokPerSec > 0 && sum.TotalPromptTok > 0 {
		sum.AvgPrefillTokSec = (sum.AvgPrefillTokSec*float64(sum.TotalPromptTok-m.PromptTokens) + m.PrefillTokPerSec*float64(m.PromptTokens)) / float64(sum.TotalPromptTok)
	}
	if m.DecodeTokPerSec > 0 && sum.TotalCompleteTok > 0 {
		sum.AvgDecodeTokSec = (sum.AvgDecodeTokSec*float64(sum.TotalCompleteTok-m.CompletionTokens) + m.DecodeTokPerSec*float64(m.CompletionTokens)) / float64(sum.TotalCompleteTok)
	}
}

// Recent returns the last N recorded requests in chronological order.
func (s *Store) Recent() []domain.RequestMetric {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make([]domain.RequestMetric, s.ringCount)
	if s.ringCount == 0 {
		return out
	}
	if s.ringCount < s.maxRecent {
		copy(out, s.recentRequests[:s.ringCount])
	} else {
		// Ring buffer is full: read from ringIndex to end, then 0 to ringIndex-1
		n := copy(out, s.recentRequests[s.ringIndex:])
		copy(out[n:], s.recentRequests[:s.ringIndex])
	}
	return out
}

// RecordAttempt charges a server for an attempt that did not serve the request.
// The metric a request leaves behind describes the attempt that SERVED, so a
// request that got a 500 from A and a 200 from B was a clean success in B's row
// and absent from A's: the per-server failure rate was structurally blind to
// exactly the servers that are failing. Counts and status classes only - a
// failed attempt's latency is not measured per attempt, and an invented one is
// worse than none.
func (s *Store) RecordAttempt(serverID string, statusCode int) {
	if serverID == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.updateSummary("server:"+serverID, domain.RequestMetric{
		ServerID:   serverID,
		StatusCode: statusCode,
	}, false)
}

// Summaries returns all aggregated summaries.
func (s *Store) Summaries() map[string]domain.Summary {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make(map[string]domain.Summary, len(s.summaries))
	for k, v := range s.summaries {
		sum := *v
		// The histogram buckets are slices: share them with the caller and a
		// concurrent request writes behind the reader's back.
		sum.StatusClassCount = maps.Clone(v.StatusClassCount)
		sum.LatencyMsBuckets = slices.Clone(v.LatencyMsBuckets)
		sum.TTFBMsBuckets = slices.Clone(v.TTFBMsBuckets)
		out[k] = sum
	}
	return out
}

// Reset clears all metrics.
func (s *Store) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.recentRequests = make([]domain.RequestMetric, s.maxRecent)
	s.ringIndex = 0
	s.ringCount = 0
	s.summaries = make(map[string]*domain.Summary)
	// NOTE: activeRequests is intentionally NOT reset here — it counts live
	// in-flight requests; zeroing it while requests run would let their deferred
	// DecrActive push the counter negative.
}

// ActiveRequests returns the current number of in-flight requests.
func (s *Store) ActiveRequests() int64 {
	return s.activeRequests.Load()
}

// IncrActive increments the active request counter.
func (s *Store) IncrActive() {
	s.activeRequests.Add(1)
}

// DecrActive decrements the active request counter.
func (s *Store) DecrActive() {
	s.activeRequests.Add(-1)
}
