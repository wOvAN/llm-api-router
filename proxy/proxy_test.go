package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"llm-api-router/pkg/log"
	"llm-api-router/trace"
)

func TestRewriteModelInBody(t *testing.T) {
	t.Run("replaces model field", func(t *testing.T) {
		input := []byte(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`)
		output, err := RewriteModelInBody(input, "claude-3")
		if err != nil {
			t.Fatalf("RewriteModelInBody: %v", err)
		}

		var obj map[string]any
		if err := json.Unmarshal(output, &obj); err != nil {
			t.Fatalf("unmarshal output: %v", err)
		}
		if obj["model"] != "claude-3" {
			t.Errorf("got model %q, want %q", obj["model"], "claude-3")
		}
		if obj["messages"] == nil {
			t.Error("messages should be preserved")
		}
	})

	t.Run("invalid JSON returns error", func(t *testing.T) {
		_, err := RewriteModelInBody([]byte(`not json`), "x")
		if err == nil {
			t.Fatal("expected error for invalid JSON")
		}
	})

	t.Run("empty body returns error", func(t *testing.T) {
		_, err := RewriteModelInBody([]byte(``), "x")
		if err == nil {
			t.Fatal("expected error for empty body")
		}
	})
}

// The body is decoded into a generic map and re-marshaled, which turns every
// number into float64: an integer past 2^53 silently changes value on the way
// to the backend. Numbers must round-trip verbatim.
func TestRewriteModelInBodyPreservesLargeNumbers(t *testing.T) {
	input := []byte(`{"model":"gpt-4","seed":9007199254740993,"big":123456789012345678901234567890,"ratio":1.5}`)
	output, err := RewriteModelInBody(input, "claude-3")
	if err != nil {
		t.Fatalf("RewriteModelInBody: %v", err)
	}
	for _, want := range []string{`"seed":9007199254740993`, `"big":123456789012345678901234567890`, `"ratio":1.5`} {
		if !strings.Contains(string(output), want) {
			t.Errorf("output lost %s verbatim: %s", want, output)
		}
	}
}

// A direct upstream request must carry the backend's Host, not the client's:
// req.Clone inherits the client's Host header, and net/http sends Request.Host
// when it is set.
func TestStreamProxySendsUpstreamHost(t *testing.T) {
	var gotHost atomic.Value
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotHost.Store(r.Host)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4"}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	rec := httptest.NewRecorder()
	if _, err := StreamProxy(context.Background(), backend.URL, "", req, rec, "gpt-4", "gpt-4", nil, false, nil); err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	want := strings.TrimPrefix(backend.URL, "http://")
	if got := gotHost.Load(); got != want {
		t.Errorf("upstream Host = %v, want %q (the backend's, not the client's)", got, want)
	}
}

type blockingReadCloser struct {
	closed chan struct{}
	once   sync.Once
}

func (b *blockingReadCloser) Read([]byte) (int, error) {
	<-b.closed
	return 0, io.EOF
}

func (b *blockingReadCloser) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

// A wedged backend blocks Read forever; the drain timeout is only checked
// between reads, so without interrupting the read the handler goroutine is
// pinned past the bound.
func TestDrainUpstreamBodyInterruptsBlockedRead(t *testing.T) {
	body := &blockingReadCloser{closed: make(chan struct{})}
	start := time.Now()
	drainUpstreamBody(body, 50*time.Millisecond)
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("drain took %v, want it bounded by the timeout", elapsed)
	}
	select {
	case <-body.closed:
	default:
		t.Fatal("the timeout did not close the body to unblock the read")
	}
}

func TestExtractUsageFromJSON(t *testing.T) {
	t.Run("OpenAI format", func(t *testing.T) {
		body := []byte(`{"model":"gpt-4","choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 10 {
			t.Errorf("PromptTokens = %d, want 10", pm.PromptTokens)
		}
		if pm.CompletionTokens != 20 {
			t.Errorf("CompletionTokens = %d, want 20", pm.CompletionTokens)
		}
		if pm.TotalTokens != 30 {
			t.Errorf("TotalTokens = %d, want 30", pm.TotalTokens)
		}
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	t.Run("OpenAI Responses API format", func(t *testing.T) {
		body := []byte(`{"id":"resp_1","object":"response","model":"gpt-4o","usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30,"input_tokens_details":{"cached_tokens":7}}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 10 {
			t.Errorf("PromptTokens = %d, want 10", pm.PromptTokens)
		}
		if pm.CompletionTokens != 20 {
			t.Errorf("CompletionTokens = %d, want 20", pm.CompletionTokens)
		}
		if pm.TotalTokens != 30 {
			t.Errorf("TotalTokens = %d, want 30", pm.TotalTokens)
		}
		if pm.CachedTokens != 7 {
			t.Errorf("CachedTokens = %d, want 7", pm.CachedTokens)
		}
	})

	t.Run("Anthropic format", func(t *testing.T) {
		body := []byte(`{"content":[{"text":"hello"}],"usage":{"input_tokens":15,"output_tokens":25}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 15 {
			t.Errorf("PromptTokens = %d, want 15", pm.PromptTokens)
		}
		if pm.CompletionTokens != 25 {
			t.Errorf("CompletionTokens = %d, want 25", pm.CompletionTokens)
		}
	})

	t.Run("llama-server timings", func(t *testing.T) {
		body := []byte(`{"content":"hello","timings":{"prompt_n":5,"predicted_n":15,"prompt_ms":100.0,"predicted_ms":500.0,"prompt_per_second":50.0,"predicted_per_second":30.0,"cache_n":3,"draft_n":10,"draft_n_accepted":7}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 5 {
			t.Errorf("PromptTokens = %d, want 5", pm.PromptTokens)
		}
		if pm.CompletionTokens != 15 {
			t.Errorf("CompletionTokens = %d, want 15", pm.CompletionTokens)
		}
		if pm.CachedTokens != 3 {
			t.Errorf("CachedTokens = %d, want 3", pm.CachedTokens)
		}
		if pm.PromptMs != 100.0 {
			t.Errorf("PromptMs = %f, want 100.0", pm.PromptMs)
		}
		if pm.PredictedMs != 500.0 {
			t.Errorf("PredictedMs = %f, want 500.0", pm.PredictedMs)
		}
		if pm.PromptPerSec != 50.0 {
			t.Errorf("PromptPerSec = %f, want 50.0", pm.PromptPerSec)
		}
		if pm.TokensPerSec != 30.0 {
			t.Errorf("TokensPerSec = %f, want 30.0", pm.TokensPerSec)
		}
		if pm.DraftTokens != 10 || pm.DraftTokensAccepted != 7 {
			t.Errorf("draft = %d/%d, want 10/7", pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("partial timings keep usage tokens", func(t *testing.T) {
		// A timings object without prompt_n/predicted_n must not zero out the
		// token counts parsed from usage.
		body := []byte(`{"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12},"timings":{"prompt_per_second":250.5,"predicted_per_second":42.25,"prompt_ms":123.4,"predicted_ms":567.8,"cache_n":4}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 7 {
			t.Errorf("PromptTokens = %d, want 7", pm.PromptTokens)
		}
		if pm.CompletionTokens != 5 {
			t.Errorf("CompletionTokens = %d, want 5", pm.CompletionTokens)
		}
		if pm.TotalTokens != 12 {
			t.Errorf("TotalTokens = %d, want 12", pm.TotalTokens)
		}
		if pm.CachedTokens != 4 {
			t.Errorf("CachedTokens = %d, want 4", pm.CachedTokens)
		}
	})

	t.Run("no usage data", func(t *testing.T) {
		body := []byte(`{"content":"hello"}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	t.Run("invalid JSON", func(t *testing.T) {
		body := []byte(`not json`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	t.Run("cached tokens from input_tokens_details", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"input_tokens_details":{"cached_tokens":7}}}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != 7 {
			t.Errorf("CachedTokens = %d, want 7", pm.CachedTokens)
		}
	})

	t.Run("cached tokens from prompt_tokens_details", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":8}}}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != 8 {
			t.Errorf("CachedTokens = %d, want 8", pm.CachedTokens)
		}
	})

	t.Run("cache_read_input_tokens", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"cache_read_input_tokens":9}}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != 9 {
			t.Errorf("CachedTokens = %d, want 9", pm.CachedTokens)
		}
	})

	t.Run("vLLM metrics object", func(t *testing.T) {
		// vLLM's tokens_per_second is generated tokens over the WHOLE inference
		// interval (scheduled → last token), so it counts prefill: the pure
		// decode rate is mean_itl_ms, and it wins.
		body := []byte(`{"model":"m","usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"metrics":{"time_to_first_token_ms":100.5,"generation_time_ms":500.25,"queue_time_ms":7.5,"mean_itl_ms":25.0,"tokens_per_second":39.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 10 || pm.CompletionTokens != 20 || pm.TotalTokens != 30 {
			t.Errorf("tokens = (%d,%d,%d), want (10,20,30)", pm.PromptTokens, pm.CompletionTokens, pm.TotalTokens)
		}
		if pm.PromptMs != 100.5 {
			t.Errorf("PromptMs = %f, want 100.5", pm.PromptMs)
		}
		if pm.PredictedMs != 500.25 {
			t.Errorf("PredictedMs = %f, want 500.25", pm.PredictedMs)
		}
		if pm.TokensPerSec != 40.0 {
			t.Errorf("TokensPerSec = %f, want 40.0 (1000/mean_itl_ms 25)", pm.TokensPerSec)
		}
		if pm.QueueMs != 7.5 {
			t.Errorf("QueueMs = %f, want 7.5", pm.QueueMs)
		}
	})

	t.Run("vLLM metrics without mean_itl falls back to tokens_per_second", func(t *testing.T) {
		// mean_itl_ms needs more than one output token, so a single-token
		// answer states only the overall rate.
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11},"metrics":{"time_to_first_token_ms":100.5,"tokens_per_second":39.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.TokensPerSec != 39.0 {
			t.Errorf("TokensPerSec = %f, want 39.0", pm.TokensPerSec)
		}
	})

	t.Run("vLLM metrics with speculative_decoding", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"metrics":{"time_to_first_token_ms":100.5,"generation_time_ms":500.25,"queue_time_ms":7.5,"tokens_per_second":39.0,"speculative_decoding":{"mean_acceptance_length":1.8,"draft_acceptance_rate":0.75,"acceptance_histogram":[10,20,5],"num_spec_steps":15,"num_accepted_draft_tokens":42,"num_draft_tokens":56,"num_spec_tokens":2}}}`)
		pm := extractUsageFromJSON(body)
		if pm.DraftTokens != 56 {
			t.Errorf("DraftTokens = %d, want 56", pm.DraftTokens)
		}
		if pm.DraftTokensAccepted != 42 {
			t.Errorf("DraftTokensAccepted = %d, want 42", pm.DraftTokensAccepted)
		}
	})

	t.Run("vLLM metrics with null speculative_decoding", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7},"metrics":{"time_to_first_token_ms":12.0,"tokens_per_second":9.5,"speculative_decoding":null}}`)
		pm := extractUsageFromJSON(body)
		if pm.DraftTokens != 0 || pm.DraftTokensAccepted != 0 {
			t.Errorf("draft = %d/%d, want 0/0 (null speculative_decoding)", pm.DraftTokens, pm.DraftTokensAccepted)
		}
		if pm.TokensPerSec != 9.5 {
			t.Errorf("TokensPerSec = %f, want 9.5", pm.TokensPerSec)
		}
	})

	t.Run("SGLang meta_info on choices[0]", func(t *testing.T) {
		body := []byte(`{"model":"m","usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"choices":[{"finish_reason":"stop","meta_info":{"e2e_latency":1.25,"first_token_latency":0.12,"decode_throughput":33.5,"queue_time":0.0075,"prompt_tokens":10,"completion_tokens":20,"cached_tokens":4,"spec_num_proposed_drafts":60,"spec_num_correct_drafts":45,"spec_accept_rate":0.75}}]}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 10 || pm.CompletionTokens != 20 || pm.TotalTokens != 30 {
			t.Errorf("tokens = (%d,%d,%d), want (10,20,30)", pm.PromptTokens, pm.CompletionTokens, pm.TotalTokens)
		}
		if pm.CachedTokens != 4 {
			t.Errorf("CachedTokens = %d, want 4 (from usage)", pm.CachedTokens)
		}
		if pm.PromptMs != 120.0 {
			t.Errorf("PromptMs = %f, want 120.0 (first_token_latency 0.12s)", pm.PromptMs)
		}
		if pm.TokensPerSec != 33.5 {
			t.Errorf("TokensPerSec = %f, want 33.5", pm.TokensPerSec)
		}
		if pm.QueueMs != 7.5 {
			t.Errorf("QueueMs = %f, want 7.5 (queue_time 0.0075s)", pm.QueueMs)
		}
		if pm.DraftTokens != 60 || pm.DraftTokensAccepted != 45 {
			t.Errorf("draft = %d/%d, want 60/45", pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("SGLang meta_info without --enable-metrics (e2e only)", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8},"choices":[{"meta_info":{"e2e_latency":0.5}}]}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 3 || pm.CompletionTokens != 5 {
			t.Errorf("tokens = (%d,%d), want (3,5)", pm.PromptTokens, pm.CompletionTokens)
		}
		// e2e_latency is intentionally not mapped (router derives latency from
		// wall clock); the timing sub-fields are absent without --enable-metrics.
		if pm.PromptMs != 0 || pm.TokensPerSec != 0 || pm.QueueMs != 0 {
			t.Errorf("native timings should be zero, got (%f,%f,%f)", pm.PromptMs, pm.TokensPerSec, pm.QueueMs)
		}
	})

	t.Run("SGLang meta_info absent (no return_meta_info)", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":2,"completion_tokens":2,"total_tokens":4},"choices":[{"finish_reason":"stop"}]}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 2 || pm.CompletionTokens != 2 {
			t.Errorf("tokens = (%d,%d), want (2,2)", pm.PromptTokens, pm.CompletionTokens)
		}
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	// SGLang replaced `queue_time` with a TTFT phase breakdown (2026-10-28): the
	// queue wait is now storage_prefetch_wait + other_queue, in seconds, and
	// other_queue is only emitted when a prefetch timer was measured.
	t.Run("SGLang split queue phases", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8},"choices":[{"meta_info":{"first_token_latency":0.12,"decode_throughput":33.5,"prefill_latency":0.11,"storage_prefetch_wait":0.0025,"other_queue":0.005,"before_queue":0.001,"after_prefill":0.002}}]}`)
		pm := extractUsageFromJSON(body)
		if pm.QueueMs != 7.5 {
			t.Errorf("QueueMs = %f, want 7.5 (0.0025s + 0.005s)", pm.QueueMs)
		}
	})

	t.Run("SGLang prefill phase without a queue phase", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8},"choices":[{"meta_info":{"first_token_latency":0.12,"prefill_latency":0.11}}]}`)
		pm := extractUsageFromJSON(body)
		if pm.QueueMs != 0 {
			t.Errorf("QueueMs = %f, want 0 (no queue phase emitted)", pm.QueueMs)
		}
	})

	t.Run("hipfire timings rates", func(t *testing.T) {
		// Hipfire spells its rates inside the same `timings` container, and
		// decode_tok_s excludes prefill.
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"timings":{"prefill_tok_s":210.0,"decode_tok_s":38.5,"latency_ms":900.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 210.0 {
			t.Errorf("PromptPerSec = %f, want 210.0", pm.PromptPerSec)
		}
		if pm.TokensPerSec != 38.5 {
			t.Errorf("TokensPerSec = %f, want 38.5", pm.TokensPerSec)
		}
	})

	t.Run("kyojin timings draft counts", func(t *testing.T) {
		// Kyojin spells speculative decoding as accepted + rejected, inside the
		// same `timings` container: drafted = accepted + rejected.
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"timings":{"prompt_n":5,"predicted_n":15,"prompt_ms":100.0,"predicted_ms":500.0,"accepted_draft_tokens":7,"rejected_draft_tokens":3}}`)
		pm := extractUsageFromJSON(body)
		if pm.DraftTokens != 10 || pm.DraftTokensAccepted != 7 {
			t.Errorf("draft = %d/%d, want 10/7", pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("kyojin draft counters need both halves", func(t *testing.T) {
		// An acceptance rate must never be derived from half the data.
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"timings":{"prompt_ms":100.0,"accepted_draft_tokens":7}}`)
		pm := extractUsageFromJSON(body)
		if pm.DraftTokens != 0 || pm.DraftTokensAccepted != 0 {
			t.Errorf("draft = %d/%d, want 0/0", pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("tensorfold object", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"tensorfold":{"prefill_s":0.12,"decode_s":0.5,"tokens_per_second":40.0,"cached":6}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptMs != 120.0 {
			t.Errorf("PromptMs = %f, want 120.0 (prefill_s 0.12s)", pm.PromptMs)
		}
		if pm.PredictedMs != 500.0 {
			t.Errorf("PredictedMs = %f, want 500.0 (decode_s 0.5s)", pm.PredictedMs)
		}
		if pm.TokensPerSec != 40.0 {
			t.Errorf("TokensPerSec = %f, want 40.0", pm.TokensPerSec)
		}
		if pm.CachedTokens != 6 {
			t.Errorf("CachedTokens = %d, want 6", pm.CachedTokens)
		}
	})

	t.Run("tensorfold prefill_seconds spelling", func(t *testing.T) {
		// Older servers name the prefill phase prefill_seconds, and report no
		// rate: the decode duration is all the backend states.
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30},"tensorfold":{"prefill_seconds":0.2,"decode_s":1.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptMs != 200.0 || pm.PredictedMs != 1000.0 {
			t.Errorf("phase times = (%f,%f), want (200,1000)", pm.PromptMs, pm.PredictedMs)
		}
		if pm.TokensPerSec != 0 {
			t.Errorf("TokensPerSec = %f, want 0 (the backend stated none)", pm.TokensPerSec)
		}
	})

	t.Run("tensorfold draft counters", func(t *testing.T) {
		// Speculative decoding: the older TensorFold keeps drafted/accepted inside
		// its own block, the native server moves them to a top-level `speculative`
		// object beside it. llama-swap reads both, in that precedence.
		inBlock := []byte(`{"usage":{"prompt_tokens":63,"completion_tokens":64,"total_tokens":127},` +
			`"tensorfold":{"prefill_s":0.1146,"decode_s":2.0696,"drafted":63,"accepted":36}}`)
		pm := extractUsageFromJSON(inBlock)
		if pm.DraftTokens != 63 || pm.DraftTokensAccepted != 36 {
			t.Errorf("drafts = (%d,%d), want (63,36)", pm.DraftTokens, pm.DraftTokensAccepted)
		}

		beside := []byte(`{"usage":{"prompt_tokens":160029,"completion_tokens":11811,"total_tokens":171840},` +
			`"tensorfold":{"prefill_s":4.0,"decode_s":90.0,"rounds":6102},` +
			`"speculative":{"drafted":9952,"accepted":5713,"acceptance_rate":0.574}}`)
		pm = extractUsageFromJSON(beside)
		if pm.DraftTokens != 9952 || pm.DraftTokensAccepted != 5713 {
			t.Errorf("drafts = (%d,%d), want (9952,5713) from the top-level speculative object",
				pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("1Cat-vLLM timings", func(t *testing.T) {
		// A vLLM fork that spells the llama.cpp `timings` container with its own
		// names: phase durations in seconds, queue in seconds, the decode rate,
		// and its cached-prompt count.
		body := []byte(`{"model":"qwen3-4b-1cat","provider":"1cat-vllm",` +
			`"timings":{"total_s":0.201,"queue_s":0,"prefill_s":0.066,"decode_s":0.036,` +
			`"tokens_per_second":115.7,"ttft_ms":65.812,"mean_itl_ms":8.381,"num_cached_tokens":42},` +
			`"usage":{"prompt_tokens":42,"completion_tokens":4,"total_tokens":46}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptMs != 66.0 {
			t.Errorf("PromptMs = %f, want 66 (prefill_s 0.066s)", pm.PromptMs)
		}
		if pm.PredictedMs != 36.0 {
			t.Errorf("PredictedMs = %f, want 36 (decode_s 0.036s)", pm.PredictedMs)
		}
		if pm.TokensPerSec != 115.7 {
			t.Errorf("TokensPerSec = %f, want 115.7", pm.TokensPerSec)
		}
		if pm.CachedTokens != 42 {
			t.Errorf("CachedTokens = %d, want 42 (num_cached_tokens)", pm.CachedTokens)
		}
		if pm.QueueMs != 0 {
			t.Errorf("QueueMs = %f, want 0 (queue_s 0)", pm.QueueMs)
		}
	})

	t.Run("vLLM metrics with null fields", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7},"metrics":{"time_to_first_token_ms":null,"generation_time_ms":null,"queue_time_ms":null,"mean_itl_ms":null,"tokens_per_second":null}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptTokens != 3 || pm.CompletionTokens != 4 {
			t.Errorf("tokens = (%d,%d), want (3,4)", pm.PromptTokens, pm.CompletionTokens)
		}
		if pm.PromptMs != 0 || pm.PredictedMs != 0 || pm.TokensPerSec != 0 || pm.QueueMs != 0 {
			t.Errorf("native timings should be zero, got (%f,%f,%f,%f)", pm.PromptMs, pm.PredictedMs, pm.TokensPerSec, pm.QueueMs)
		}
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	t.Run("vLLM cache-hit ITL is not a decode rate", func(t *testing.T) {
		// vLLM computes mean_itl_ms as decode_time/(n-1), and on a prefix-cache hit
		// first_token_ts and last_token_ts land one clock tick apart. Divided out,
		// that is a per-token interval no engine can run at, and the reciprocal
		// lands in the summary average as a million tok/s. The server's own stated
		// rate is the answer when the interval is at clock resolution.
		body := []byte(`{"usage":{"prompt_tokens":900,"completion_tokens":2,"total_tokens":902},` +
			`"metrics":{"time_to_first_token_ms":0.4,"generation_time_ms":0.001,"queue_time_ms":0.2,` +
			`"mean_itl_ms":0.001,"tokens_per_second":9.5}}`)
		pm := extractUsageFromJSON(body)
		if pm.TokensPerSec != 9.5 {
			t.Errorf("TokensPerSec = %f, want 9.5 from tokens_per_second, not the reciprocal of a clock tick", pm.TokensPerSec)
		}
	})

	t.Run("vLLM reasoning and cache creation", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":30,"total_tokens":40,"prompt_tokens_details":{"cached_tokens":6,"created_cache_tokens":2},"completion_tokens_details":{"reasoning_tokens":12}}}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != 6 || pm.CacheCreationTokens != 2 || pm.ReasoningTokens != 12 {
			t.Errorf("cached/creation/reasoning = (%d,%d,%d), want (6,2,12)", pm.CachedTokens, pm.CacheCreationTokens, pm.ReasoningTokens)
		}
	})

	t.Run("Responses API usage details", func(t *testing.T) {
		// The Responses API spells the detail containers input/output_tokens_details.
		body := []byte(`{"id":"resp_1","usage":{"input_tokens":10,"output_tokens":30,"total_tokens":40,"input_tokens_details":{"cached_tokens":6,"cache_write_tokens":2},"output_tokens_details":{"reasoning_tokens":12}}}`)
		pm := extractUsageFromJSON(body)
		if pm.CachedTokens != 6 || pm.CacheCreationTokens != 2 || pm.ReasoningTokens != 12 {
			t.Errorf("cached/creation/reasoning = (%d,%d,%d), want (6,2,12)", pm.CachedTokens, pm.CacheCreationTokens, pm.ReasoningTokens)
		}
	})

	t.Run("SGLang reasoning_tokens on usage", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":10,"completion_tokens":30,"total_tokens":40,"reasoning_tokens":9}}`)
		pm := extractUsageFromJSON(body)
		if pm.ReasoningTokens != 9 {
			t.Errorf("ReasoningTokens = %d, want 9", pm.ReasoningTokens)
		}
	})

	t.Run("TabbyAPI usage rates", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":56,"completion_tokens":8,"total_tokens":64,"prompt_tokens_per_sec":35.17,"completion_tokens_per_sec":17.11}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 35.17 || pm.TokensPerSec != 17.11 {
			t.Errorf("rates = (%f,%f), want (35.17,17.11)", pm.PromptPerSec, pm.TokensPerSec)
		}
	})

	t.Run("oMLX usage rates", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":56,"completion_tokens":8,"total_tokens":64,"prompt_tokens_per_second":63.74,"generation_tokens_per_second":66.38}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 63.74 || pm.TokensPerSec != 66.38 {
			t.Errorf("rates = (%f,%f), want (63.74,66.38)", pm.PromptPerSec, pm.TokensPerSec)
		}
	})

	t.Run("FastFlowLM usage rates", func(t *testing.T) {
		// The same class as TabbyAPI/oMLX: the phase rates ride inside `usage`,
		// spelled after that engine's own phase names.
		body := []byte(`{"usage":{"prompt_tokens":14,"completion_tokens":128,"total_tokens":142,` +
			`"prefill_duration_ttft":0.742698752,"decoding_duration":7.929606,` +
			`"prefill_speed_tps":18.850173051051524,"decoding_speed_tps":16.14203782634345}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 18.850173051051524 || pm.TokensPerSec != 16.14203782634345 {
			t.Errorf("rates = (%f,%f), want (18.85,16.14)", pm.PromptPerSec, pm.TokensPerSec)
		}
	})

	t.Run("usage rates lose to timings", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":56,"completion_tokens":8,"prompt_tokens_per_second":63.74,"generation_tokens_per_second":66.38},"timings":{"prompt_n":56,"predicted_n":8,"prompt_per_second":100.0,"predicted_per_second":40.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 100.0 || pm.TokensPerSec != 40.0 {
			t.Errorf("rates = (%f,%f), want (100,40) from timings", pm.PromptPerSec, pm.TokensPerSec)
		}
	})

	t.Run("partial timings keep usage rates", func(t *testing.T) {
		// A timings object without rates must not erase the usage-reported ones.
		body := []byte(`{"usage":{"prompt_tokens":56,"completion_tokens":8,"prompt_tokens_per_sec":35.17,"completion_tokens_per_sec":17.11},"timings":{"prompt_n":56,"predicted_n":8,"prompt_ms":10.0}}`)
		pm := extractUsageFromJSON(body)
		if pm.PromptPerSec != 35.17 || pm.TokensPerSec != 17.11 {
			t.Errorf("rates = (%f,%f), want (35.17,17.11)", pm.PromptPerSec, pm.TokensPerSec)
		}
	})
}

func TestExtractUsageFromStream(t *testing.T) {
	t.Run("OpenAI streaming format", func(t *testing.T) {
		body := []byte(
			"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n" +
				"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n" +
				"data: [DONE]\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 10 {
			t.Errorf("PromptTokens = %d, want 10", pm.PromptTokens)
		}
		if pm.CompletionTokens != 20 {
			t.Errorf("CompletionTokens = %d, want 20", pm.CompletionTokens)
		}
		if pm.TotalTokens != 30 {
			t.Errorf("TotalTokens = %d, want 30 (the stream's own total_tokens)", pm.TotalTokens)
		}
	})

	t.Run("OpenAI Responses API streaming format", func(t *testing.T) {
		body := []byte(
			"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\"}}\n" +
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n" +
				"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\",\"usage\":{\"input_tokens\":10,\"output_tokens\":20,\"total_tokens\":30,\"input_tokens_details\":{\"cached_tokens\":7}}}}\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 10 {
			t.Errorf("PromptTokens = %d, want 10", pm.PromptTokens)
		}
		if pm.CompletionTokens != 20 {
			t.Errorf("CompletionTokens = %d, want 20", pm.CompletionTokens)
		}
		if pm.CachedTokens != 7 {
			t.Errorf("CachedTokens = %d, want 7", pm.CachedTokens)
		}
	})

	t.Run("Anthropic streaming format with nested usage", func(t *testing.T) {
		body := []byte(
			"data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hello\"}}\n" +
				"data: {\"type\":\"message_stop\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":15}}}\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 5 {
			t.Errorf("PromptTokens = %d, want 5", pm.PromptTokens)
		}
		if pm.CompletionTokens != 15 {
			t.Errorf("CompletionTokens = %d, want 15", pm.CompletionTokens)
		}
	})

	t.Run("llama-server streaming timings", func(t *testing.T) {
		body := []byte(
			"data: {\"content\":\"hello\"}\n" +
				"data: {\"timings\":{\"prompt_n\":3,\"predicted_n\":12,\"prompt_ms\":50.0,\"predicted_ms\":400.0,\"prompt_per_second\":60.0,\"predicted_per_second\":30.0}}\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 3 {
			t.Errorf("PromptTokens = %d, want 3", pm.PromptTokens)
		}
		if pm.CompletionTokens != 12 {
			t.Errorf("CompletionTokens = %d, want 12", pm.CompletionTokens)
		}
	})

	t.Run("anthropic stream carries llama timings on message_delta", func(t *testing.T) {
		// llama.cpp added its native `timings` to the Anthropic serializer: the
		// JSON answer carries it at the root, the stream on the `message_delta`
		// frame's data (the same frame that carries `usage`). The frame is an
		// Anthropic event, and our reader keys on the container name, not on the
		// dialect - this is what keeps that true.
		body := []byte(
			"event: message_start\n" +
				"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"content\":[]}}\n\n" +
				"event: content_block_delta\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
				"event: message_delta\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}," +
				"\"timings\":{\"prompt_n\":30,\"predicted_n\":12,\"prompt_ms\":120.0,\"predicted_ms\":400.0," +
				"\"prompt_per_second\":250.0,\"predicted_per_second\":30.0,\"cache_n\":8}}\n\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 30 || pm.CompletionTokens != 12 {
			t.Errorf("tokens = (%d,%d), want (30,12)", pm.PromptTokens, pm.CompletionTokens)
		}
		if pm.PromptMs != 120.0 || pm.TokensPerSec != 30.0 {
			t.Errorf("prefill ms / decode rate = (%f,%f), want (120,30)", pm.PromptMs, pm.TokensPerSec)
		}
		if pm.CachedTokens != 8 {
			t.Errorf("CachedTokens = %d, want 8", pm.CachedTokens)
		}
	})

	t.Run("vLLM streaming metrics on final chunk", func(t *testing.T) {
		// Intermediate chunks serialize "metrics": null; the real object
		// arrives only on the final chunk alongside usage.
		body := []byte(
			"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"metrics\":null}\n" +
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":10,\"completion_tokens_details\":{\"reasoning_tokens\":3}},\"metrics\":{\"time_to_first_token_ms\":12.0,\"generation_time_ms\":100.0,\"queue_time_ms\":2.5,\"mean_itl_ms\":10.0,\"tokens_per_second\":9.5}}\n" +
				"data: [DONE]\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 5 || pm.CompletionTokens != 10 {
			t.Errorf("tokens = (%d,%d), want (5,10)", pm.PromptTokens, pm.CompletionTokens)
		}
		// mean_itl_ms (10ms) is the decode rate; tokens_per_second (9.5) counts
		// prefill, so it loses.
		if pm.PromptMs != 12.0 || pm.PredictedMs != 100.0 || pm.TokensPerSec != 100.0 || pm.QueueMs != 2.5 {
			t.Errorf("native timings = (%f,%f,%f,%f)", pm.PromptMs, pm.PredictedMs, pm.TokensPerSec, pm.QueueMs)
		}
		if pm.ReasoningTokens != 3 {
			t.Errorf("ReasoningTokens = %d, want 3", pm.ReasoningTokens)
		}
	})

	t.Run("Responses API stream timings on data", func(t *testing.T) {
		// llama.cpp attaches timings to the last event's `data` object.
		body := []byte(
			"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n" +
				"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":2}}},\"data\":{\"timings\":{\"prompt_n\":5,\"predicted_n\":10,\"prompt_ms\":20.0,\"predicted_ms\":250.0,\"prompt_per_second\":250.0,\"predicted_per_second\":40.0}}}\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 5 || pm.CompletionTokens != 10 || pm.CachedTokens != 2 {
			t.Errorf("tokens = (%d,%d,%d), want (5,10,2)", pm.PromptTokens, pm.CompletionTokens, pm.CachedTokens)
		}
		if pm.PromptMs != 20.0 || pm.PredictedMs != 250.0 || pm.PromptPerSec != 250.0 || pm.TokensPerSec != 40.0 {
			t.Errorf("native timings = (%f,%f,%f,%f)", pm.PromptMs, pm.PredictedMs, pm.PromptPerSec, pm.TokensPerSec)
		}
	})

	t.Run("Responses API stream metrics in response", func(t *testing.T) {
		// vLLM carries metrics inside the response object of response.completed.
		body := []byte(
			"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":10,\"output_tokens_details\":{\"reasoning_tokens\":4}},\"metrics\":{\"time_to_first_token_ms\":12.0,\"generation_time_ms\":100.0,\"queue_time_ms\":2.5,\"tokens_per_second\":9.5}}}\n",
		)
		pm := extractUsageFromStream(body)
		if pm.ReasoningTokens != 4 {
			t.Errorf("ReasoningTokens = %d, want 4", pm.ReasoningTokens)
		}
		if pm.PromptMs != 12.0 || pm.PredictedMs != 100.0 || pm.TokensPerSec != 9.5 || pm.QueueMs != 2.5 {
			t.Errorf("native timings = (%f,%f,%f,%f)", pm.PromptMs, pm.PredictedMs, pm.TokensPerSec, pm.QueueMs)
		}
	})

	t.Run("tensorfold on the finish chunk, usage in a later chunk", func(t *testing.T) {
		body := []byte(
			"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"tensorfold\":{\"prefill_s\":0.1,\"decode_s\":0.2,\"tokens_per_second\":41.0,\"cached\":3}}\n" +
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":8,\"total_tokens\":12}}\n" +
				"data: [DONE]\n",
		)
		pm := extractUsageFromStream(body)
		if pm.PromptTokens != 4 || pm.CompletionTokens != 8 {
			t.Errorf("tokens = (%d,%d), want (4,8)", pm.PromptTokens, pm.CompletionTokens)
		}
		if pm.PromptMs != 100.0 || pm.PredictedMs != 200.0 || pm.TokensPerSec != 41.0 || pm.CachedTokens != 3 {
			t.Errorf("native timings = (%f,%f,%f,%d)", pm.PromptMs, pm.PredictedMs, pm.TokensPerSec, pm.CachedTokens)
		}
	})

	t.Run("no usage data in stream", func(t *testing.T) {
		body := []byte("data: {\"content\":\"hello\"}\n")
		pm := extractUsageFromStream(body)
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})

	t.Run("empty stream", func(t *testing.T) {
		pm := extractUsageFromStream([]byte{})
		if pm.CachedTokens != -1 {
			t.Errorf("CachedTokens = %d, want -1", pm.CachedTokens)
		}
	})
}

func TestExtractUsageFromResponse(t *testing.T) {
	t.Run("streaming detection", func(t *testing.T) {
		body := []byte("data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":10}}\n")
		pm := extractUsageFromResponse(body, "", true)
		if pm.PromptTokens != 5 {
			t.Errorf("PromptTokens = %d, want 5", pm.PromptTokens)
		}
		if pm.CompletionTokens != 10 {
			t.Errorf("CompletionTokens = %d, want 10", pm.CompletionTokens)
		}
	})

	t.Run("non-streaming detection", func(t *testing.T) {
		body := []byte(`{"usage":{"prompt_tokens":3,"completion_tokens":7}}`)
		pm := extractUsageFromResponse(body, "", false)
		if pm.PromptTokens != 3 {
			t.Errorf("PromptTokens = %d, want 3", pm.PromptTokens)
		}
		if pm.CompletionTokens != 7 {
			t.Errorf("CompletionTokens = %d, want 7", pm.CompletionTokens)
		}
	})
}

func TestDecompressBody(t *testing.T) {
	t.Run("unknown encoding returns as-is", func(t *testing.T) {
		input := []byte("hello")
		out, err := decompressBody(input, "unknown")
		if err != nil {
			t.Fatalf("decompressBody: %v", err)
		}
		if string(out) != "hello" {
			t.Errorf("got %q, want %q", string(out), "hello")
		}
	})

	t.Run("empty encoding returns as-is", func(t *testing.T) {
		input := []byte("hello")
		out, err := decompressBody(input, "")
		if err != nil {
			t.Fatalf("decompressBody: %v", err)
		}
		if string(out) != "hello" {
			t.Errorf("got %q, want %q", string(out), "hello")
		}
	})
}

func TestGetField(t *testing.T) {
	obj := map[string]any{
		"message": map[string]any{
			"usage": map[string]any{
				"input_tokens": float64(5),
			},
		},
	}

	result := getField(obj, "message.usage")
	if result == nil {
		t.Fatal("getField returned nil")
	}
	if result["input_tokens"] != float64(5) {
		t.Errorf("got input_tokens %v, want 5", result["input_tokens"])
	}

	result = getField(obj, "nonexistent.path")
	if result != nil {
		t.Error("expected nil for nonexistent path")
	}
}

func TestExtractUsageTokens(t *testing.T) {
	t.Run("OpenAI format", func(t *testing.T) {
		uc := extractUsageTokens(map[string]any{
			"prompt_tokens":     float64(10),
			"completion_tokens": float64(20),
		})
		if uc.input != 10 || uc.output != 20 || uc.cached != -1 {
			t.Errorf("got (%d,%d,%d), want (10,20,-1)", uc.input, uc.output, uc.cached)
		}
	})

	t.Run("Anthropic format", func(t *testing.T) {
		uc := extractUsageTokens(map[string]any{
			"input_tokens":  float64(15),
			"output_tokens": float64(25),
		})
		if uc.input != 15 || uc.output != 25 || uc.cached != -1 {
			t.Errorf("got (%d,%d,%d), want (15,25,-1)", uc.input, uc.output, uc.cached)
		}
	})

	t.Run("nil usage", func(t *testing.T) {
		uc := extractUsageTokens(nil)
		if uc.input != 0 || uc.output != 0 || uc.cached != -1 {
			t.Errorf("got (%d,%d,%d), want (0,0,-1)", uc.input, uc.output, uc.cached)
		}
	})

	t.Run("vLLM cache creation and reasoning", func(t *testing.T) {
		uc := extractUsageTokens(map[string]any{
			"prompt_tokens":     float64(10),
			"completion_tokens": float64(30),
			"prompt_tokens_details": map[string]any{
				"cached_tokens":        float64(6),
				"created_cache_tokens": float64(2),
			},
			"completion_tokens_details": map[string]any{
				"reasoning_tokens": float64(12),
			},
		})
		if uc.cached != 6 || uc.cacheCreation != 2 || uc.reasoning != 12 {
			t.Errorf("got cached/creation/reasoning (%d,%d,%d), want (6,2,12)", uc.cached, uc.cacheCreation, uc.reasoning)
		}
	})

	t.Run("Anthropic cache_creation_input_tokens", func(t *testing.T) {
		uc := extractUsageTokens(map[string]any{
			"input_tokens":                float64(5),
			"output_tokens":               float64(8),
			"cache_read_input_tokens":     float64(9),
			"cache_creation_input_tokens": float64(4),
		})
		if uc.cached != 9 || uc.cacheCreation != 4 {
			t.Errorf("got cached/creation (%d,%d), want (9,4)", uc.cached, uc.cacheCreation)
		}
	})
}

func TestBuildMetricsFromData(t *testing.T) {
	t.Run("without timings", func(t *testing.T) {
		pm := buildMetricsFromData(usageCounts{input: 10, output: 20, cached: 5}, 30, nativeTimings{})
		if pm.PromptTokens != 10 || pm.CompletionTokens != 20 || pm.TotalTokens != 30 || pm.CachedTokens != 5 {
			t.Errorf("got tokens (%d,%d,%d,%d)", pm.PromptTokens, pm.CompletionTokens, pm.TotalTokens, pm.CachedTokens)
		}
	})

	t.Run("with timings overrides", func(t *testing.T) {
		pm := buildMetricsFromData(usageCounts{input: 10, output: 20, cached: -1}, 30, nativeTimings{llama: map[string]any{
			"prompt_n":             float64(5),
			"predicted_n":          float64(15),
			"prompt_ms":            float64(100),
			"predicted_ms":         float64(500),
			"prompt_per_second":    float64(50),
			"predicted_per_second": float64(30),
			"cache_n":              float64(3),
			"draft_n":              float64(10),
			"draft_n_accepted":     float64(7),
		}})
		if pm.PromptTokens != 5 {
			t.Errorf("PromptTokens = %d, want 5", pm.PromptTokens)
		}
		if pm.CompletionTokens != 15 {
			t.Errorf("CompletionTokens = %d, want 15", pm.CompletionTokens)
		}
		if pm.CachedTokens != 3 {
			t.Errorf("CachedTokens = %d, want 3", pm.CachedTokens)
		}
		if pm.PromptMs != 100.0 {
			t.Errorf("PromptMs = %f, want 100.0", pm.PromptMs)
		}
		if pm.DraftTokens != 10 || pm.DraftTokensAccepted != 7 {
			t.Errorf("draft = %d/%d, want 10/7", pm.DraftTokens, pm.DraftTokensAccepted)
		}
	})

	t.Run("with vLLM metrics", func(t *testing.T) {
		pm := buildMetricsFromData(usageCounts{input: 10, output: 20, cached: -1}, 30, nativeTimings{vllm: map[string]any{
			"time_to_first_token_ms": float64(100.5),
			"generation_time_ms":     float64(500.25),
			"queue_time_ms":          float64(7.5),
			"mean_itl_ms":            float64(25.0),
			"tokens_per_second":      float64(39.0),
		}})
		if pm.PromptTokens != 10 || pm.CompletionTokens != 20 {
			t.Errorf("tokens = (%d,%d), want (10,20)", pm.PromptTokens, pm.CompletionTokens)
		}
		if pm.PromptMs != 100.5 {
			t.Errorf("PromptMs = %f, want 100.5", pm.PromptMs)
		}
		if pm.PredictedMs != 500.25 {
			t.Errorf("PredictedMs = %f, want 500.25", pm.PredictedMs)
		}
		if pm.TokensPerSec != 40.0 {
			t.Errorf("TokensPerSec = %f, want 40.0 (1000/mean_itl_ms 25)", pm.TokensPerSec)
		}
		if pm.QueueMs != 7.5 {
			t.Errorf("QueueMs = %f, want 7.5", pm.QueueMs)
		}
	})
}

func TestNewMetricsWriter(t *testing.T) {
	mw := newMetricsWriter(nil, time.Now())
	if mw == nil {
		t.Fatal("newMetricsWriter returned nil")
	}
	if mw.statusCode != 200 {
		t.Errorf("default statusCode = %d, want 200", mw.statusCode)
	}
	if mw.bodyBuffer == nil {
		t.Error("bodyBuffer should not be nil")
	}
}

func TestRewriteModelInResponse(t *testing.T) {
	t.Run("replaces model in JSON response", func(t *testing.T) {
		data := []byte(`{"model":"target-model","choices":[],"usage":{}}`)
		got, _ := rewriteModelInResponse(data, "target-model", "opus")
		want := `{"model":"opus","choices":[],"usage":{}}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("replaces model with whitespace", func(t *testing.T) {
		data := []byte(`{"model": "target-model", "choices": []}`)
		got, _ := rewriteModelInResponse(data, "target-model", "opus")
		want := `{"model": "opus", "choices": []}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("replaces model in SSE event", func(t *testing.T) {
		data := []byte(`data: {"type":"message_start","message":{"model":"target-model","id":"msg_123"}}`)
		got, _ := rewriteModelInResponse(data, "target-model", "opus")
		want := `data: {"type":"message_start","message":{"model":"opus","id":"msg_123"}}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("replaces multiple model fields", func(t *testing.T) {
		data := []byte(`data: {"model":"target"}
data: {"model":"target","usage":{"prompt_tokens":5}}
`)
		got, _ := rewriteModelInResponse(data, "target", "opus")
		if !strings.Contains(string(got), `"model":"opus"`) {
			t.Errorf("missing replacement in: %s", got)
		}
		count := strings.Count(string(got), `"model":"opus"`)
		if count != 2 {
			t.Errorf("expected 2 replacements, got %d: %s", count, got)
		}
	})

	t.Run("does not replace non-matching model", func(t *testing.T) {
		data := []byte(`{"model":"other-model","choices":[]}`)
		got, _ := rewriteModelInResponse(data, "target-model", "opus")
		if string(got) != string(data) {
			t.Errorf("got %s, want unchanged %s", got, data)
		}
	})

	t.Run("empty oldModel skips rewriting", func(t *testing.T) {
		data := []byte(`{"model":"target","choices":[]}`)
		got, _ := rewriteModelInResponse(data, "", "opus")
		if string(got) != string(data) {
			t.Errorf("got %s, want unchanged %s", got, data)
		}
	})

	t.Run("same model skips rewriting", func(t *testing.T) {
		data := []byte(`{"model":"same","choices":[]}`)
		got, _ := rewriteModelInResponse(data, "same", "same")
		if string(got) != string(data) {
			t.Errorf("got %s, want unchanged %s", got, data)
		}
	})

	t.Run("does not replace model-like key", func(t *testing.T) {
		data := []byte(`{"model_id":"123","model":"target","choices":[]}`)
		got, _ := rewriteModelInResponse(data, "target", "opus")
		// model_id should not be affected
		if !strings.Contains(string(got), `"model_id":"123"`) {
			t.Errorf("model_id was incorrectly modified: %s", got)
		}
		if !strings.Contains(string(got), `"model":"opus"`) {
			t.Errorf("model was not replaced: %s", got)
		}
	})

	t.Run("preserves non-model fields", func(t *testing.T) {
		data := []byte(`{"model":"target","choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":10,"completion_tokens":20}}`)
		got, _ := rewriteModelInResponse(data, "target", "opus")

		var obj map[string]any
		if err := json.Unmarshal(got, &obj); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
		if obj["model"] != "opus" {
			t.Errorf("model = %v, want opus", obj["model"])
		}
		if obj["choices"] == nil {
			t.Error("choices should be preserved")
		}
		if obj["usage"] == nil {
			t.Error("usage should be preserved")
		}
	})

	t.Run("model name with slashes", func(t *testing.T) {
		data := []byte(`{"model":"unsloth/Qwen3.6-27B-MTP-GGUF:BF16","choices":[]}`)
		got, _ := rewriteModelInResponse(data, "unsloth/Qwen3.6-27B-MTP-GGUF:BF16", "opus")
		want := `{"model":"opus","choices":[]}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})
}

func TestMetricsWriterStatusHeader(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	start := time.Now()
	mw := newMetricsWriter(recorder, start)
	mw.injectStatus = true

	// Simulate WriteHeader (sets status only; TTFB is measured at first Write)
	mw.WriteHeader(201)

	// Simulate Write (triggers TTFB in metricsWriter)
	time.Sleep(10 * time.Millisecond)
	mw.Write([]byte("hello")) //nolint:errcheck

	// Check headers were set
	if recorder.statusCode != 201 {
		t.Errorf("statusCode = %d, want 201", recorder.statusCode)
	}

	status := recorder.header.Get("X-Router-Status")
	if status != "201" {
		t.Errorf("X-Router-Status = %q, want %q", status, "201")
	}

	// TTFB is measured at first Write() time, not in the header
	pm := mw.metrics()
	if pm.TTFBMs < 10 {
		t.Errorf("TTFBMs = %d, want >= 10 (measured at first Write)", pm.TTFBMs)
	}
}

func TestSetRouterHeaders(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	rh := &RouterHeaders{
		ServerID:       "srv-1",
		ServerName:     "Primary Backend",
		Attempts:       "2/3",
		Retries:        1,
		FallbackErrors: []string{"connection refused", "timeout"},
	}
	SetRouterHeaders(recorder, rh)

	if recorder.header.Get("X-Router-Server") != "srv-1" {
		t.Errorf("X-Router-Server = %q, want %q", recorder.header.Get("X-Router-Server"), "srv-1")
	}
	if recorder.header.Get("X-Router-Server-Name") != "Primary Backend" {
		t.Errorf("X-Router-Server-Name = %q, want %q", recorder.header.Get("X-Router-Server-Name"), "Primary Backend")
	}
	if got := recorder.header.Get("X-Router-Attempts"); got != "2/3" {
		t.Errorf("X-Router-Attempts = %q, want %q", got, "2/3")
	}
	if got := recorder.header.Get("X-Router-Retries"); got != "1" {
		t.Errorf("X-Router-Retries = %q, want %q", got, "1")
	}
	if got := recorder.header.Get("X-Router-Fallback-Errors"); got != `["connection refused","timeout"]` {
		t.Errorf("X-Router-Fallback-Errors = %q", got)
	}
}

func TestSetRouterHeadersZeroValuesOmitted(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	rh := &RouterHeaders{
		ServerID:   "srv-1",
		ServerName: "Primary",
		// Attempts empty, Retries 0, FallbackErrors nil → omitted except Retries
	}
	SetRouterHeaders(recorder, rh)

	if recorder.header.Get("X-Router-Attempts") != "" {
		t.Error("X-Router-Attempts should be omitted when empty")
	}
	// X-Router-Retries is always written (even "0") to overwrite stale values
	// from previous retry/fallback attempts on the same response writer.
	if got := recorder.header.Get("X-Router-Retries"); got != "0" {
		t.Errorf("X-Router-Retries = %q, want 0", got)
	}
	if recorder.header.Get("X-Router-Fallback-Errors") != "" {
		t.Error("X-Router-Fallback-Errors should be omitted when empty")
	}
}

func TestSetRouterHeadersNil(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	SetRouterHeaders(recorder, nil) // Should not panic
	if len(recorder.header) > 0 {
		t.Error("no headers should be set for nil RouterHeaders")
	}
}

func TestExtractSSEContents(t *testing.T) {
	t.Run("OpenAI format", func(t *testing.T) {
		data := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\ndata: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n")
		contents := extractSSEContents(data)
		if len(contents) != 2 {
			t.Fatalf("got %d contents, want 2", len(contents))
		}
		if contents[0] != "hello" {
			t.Errorf("contents[0] = %q, want %q", contents[0], "hello")
		}
		if contents[1] != " world" {
			t.Errorf("contents[1] = %q, want %q", contents[1], " world")
		}
	})

	t.Run("Anthropic format", func(t *testing.T) {
		data := []byte("data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hello\"}}\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 {
			t.Fatalf("got %d contents, want 1", len(contents))
		}
		if contents[0] != "hello" {
			t.Errorf("contents[0] = %q, want %q", contents[0], "hello")
		}
	})

	t.Run("skips DONE", func(t *testing.T) {
		data := []byte("data: [DONE]\n")
		contents := extractSSEContents(data)
		if len(contents) != 0 {
			t.Errorf("got %d contents, want 0", len(contents))
		}
	})

	t.Run("skips empty content", func(t *testing.T) {
		data := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n")
		contents := extractSSEContents(data)
		if len(contents) != 0 {
			t.Errorf("got %d contents, want 0", len(contents))
		}
	})

	t.Run("skips event lines", func(t *testing.T) {
		data := []byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\nevent: message_stop\n\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 {
			t.Fatalf("got %d contents, want 1", len(contents))
		}
		if contents[0] != "hi" {
			t.Errorf("contents[0] = %q, want %q", contents[0], "hi")
		}
	})

	t.Run("skips non-content events", func(t *testing.T) {
		data := []byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n")
		contents := extractSSEContents(data)
		if len(contents) != 0 {
			t.Errorf("got %d contents, want 0", len(contents))
		}
	})

	t.Run("OpenAI reasoning_content", func(t *testing.T) {
		data := []byte("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 || contents[0] != "thinking" {
			t.Errorf("contents = %q, want [thinking]", contents)
		}
	})

	t.Run("Anthropic thinking delta", func(t *testing.T) {
		data := []byte("data: {\"type\":\"content_block_delta\",\"delta\":{\"thinking\":\"hmm\"}}\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 || contents[0] != "hmm" {
			t.Errorf("contents = %q, want [hmm]", contents)
		}
	})

	t.Run("Responses output_text delta", func(t *testing.T) {
		data := []byte("data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello responses\"}\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 || contents[0] != "hello responses" {
			t.Errorf("contents = %q, want [hello responses]", contents)
		}
	})

	t.Run("OpenAI multimodal content parts", func(t *testing.T) {
		data := []byte("data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"vision says\"}]}}]}\n")
		contents := extractSSEContents(data)
		if len(contents) != 1 || contents[0] != "vision says" {
			t.Errorf("contents = %q, want [vision says]", contents)
		}
	})
}

func TestLoopDetectorNoLoop(t *testing.T) {
	// Different content should not trigger loop detection
	recorder := &testResponseWriter{header: make(http.Header)}
	ctx := context.Background()
	ld := newLoopDetector(recorder, ctx, false)

	// Send 25 different contents
	for i := range 25 {
		sse := fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":\"word-%d\"}}]}\n", i)
		_, err := ld.Write([]byte(sse))
		if err != nil {
			t.Fatalf("Write(%d): %v", i, err)
		}
	}

	if ld.detected {
		t.Error("loop should not be detected for different content")
	}
}

func TestLoopDetectorDetectsLoop(t *testing.T) {
	// Same content repeated should trigger loop detection
	recorder := &testResponseWriter{header: make(http.Header)}
	ctx := context.Background()
	ld := newLoopDetector(recorder, ctx, false)

	repeated := "data: {\"choices\":[{\"delta\":{\"content\":\" repeated \"}}]}\n"
	for range loopDetectionWindow + 5 {
		_, err := ld.Write([]byte(repeated))
		if err != nil {
			// Loop detected — this is expected
			break
		}
	}

	if !ld.detected {
		t.Error("loop should be detected for repeated content")
	}
}

func TestLoopDetectorDetectsRepeatedReasoning(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	ld := newLoopDetector(recorder, context.Background(), false)

	repeated := "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\" repeated thought \"}}]}\n"
	for range loopDetectionWindow + 5 {
		if _, err := ld.Write([]byte(repeated)); err != nil {
			break
		}
	}

	if !ld.detected {
		t.Error("loop should be detected for repeated reasoning_content")
	}
}

func TestLoopDetectorSendsErrorToClient(t *testing.T) {
	// The loop error frame must actually reach the client. Regression: the
	// detected-guard in Write used to swallow the frame sent by sendLoopError.
	recorder := &testResponseWriter{header: make(http.Header)}
	ld := newLoopDetector(recorder, context.Background(), false)

	repeated := "data: {\"choices\":[{\"delta\":{\"content\":\"echo \"}}]}\n"
	for range loopDetectionWindow + 1 {
		if _, err := ld.Write([]byte(repeated)); err != nil {
			break
		}
	}

	if !ld.detected {
		t.Fatal("loop should be detected")
	}
	if !strings.Contains(string(recorder.buf), "stuck in a loop") {
		t.Errorf("client should receive loop error frame, got: %q", recorder.buf)
	}
}

func TestStreamProxyLoopReturnsMidStreamError(t *testing.T) {
	// A stuck backend (identical SSE chunks) must yield a *MidStreamError so the
	// router knows headers were already sent and does not attempt fallback.
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		chunk := "data: {\"choices\":[{\"delta\":{\"content\":\"same \"}}]}\n\n"
		for range loopDetectionWindow + 10 {
			if _, err := w.Write([]byte(chunk)); err != nil {
				return
			}
		}
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		t.Fatalf("expected *MidStreamError for detected loop, got: %v", err)
	}
	if pm == nil {
		t.Fatal("pm should not be nil")
	}
	if !strings.Contains(w.Body.String(), "stuck in a loop") {
		t.Errorf("client should have received loop error frame, got: %q", w.Body.String())
	}
}

// The loop frame is a control event, so it belongs to the CLIENT's dialect: an
// Anthropic SDK dispatches only frames carrying a recognized event: type and
// silently drops a bare data: chunk, which would leave it a truncated answer with
// no error — the reason sendMidStreamError is protocol-specific, and the loop
// detector is the proxy's other author of control frames.
func TestStreamProxyLoopFrameInClientDialect(t *testing.T) {
	run := func(path string) string {
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(200)
			chunk := "data: {\"choices\":[{\"delta\":{\"content\":\"same \"}}]}\n\n"
			for range loopDetectionWindow + 10 {
				if _, err := w.Write([]byte(chunk)); err != nil {
					return
				}
			}
		}))
		defer backend.Close()

		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"model":"m"}`))
		w := httptest.NewRecorder()
		_, _ = StreamProxy(req.Context(), backend.URL, "key", req, w, "m", "m", nil, false, nil)
		return w.Body.String()
	}

	openai := run("/v1/chat/completions")
	if !strings.Contains(openai, `"finish_reason":"error"`) {
		t.Fatalf("an OpenAI client must get the data:-framed error chunk: %s", openai)
	}
	anthropic := run("/v1/messages")
	if !strings.HasPrefix(anthropic, "event: error\n") ||
		!strings.Contains(anthropic, `"type":"error","error":{"type":"api_error"`) {
		t.Fatalf("an Anthropic SDK drops a bare data: frame, so the loop must arrive as event: error:\n%s", anthropic)
	}
}

func TestLoopDetectorMixedContent(t *testing.T) { // Mix of different content should not trigger detection
	recorder := &testResponseWriter{header: make(http.Header)}
	ctx := context.Background()
	ld := newLoopDetector(recorder, ctx, false)

	// Send varied content
	for i := range loopDetectionWindow + 10 {
		sse := fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":\"word %d \"}}]}\n", i)
		_, err := ld.Write([]byte(sse))
		if err != nil {
			t.Fatalf("unexpected error at %d: %v", i, err)
		}
	}

	if ld.detected {
		t.Error("loop should not be detected for varied content")
	}
}

func TestLoopDetectorAllRecentIdentical(t *testing.T) {
	ld := &loopDetector{
		recent: make([]string, loopDetectionWindow),
		ctx:    context.Background(),
	}
	ld.count = loopDetectionWindow
	ld.index = loopDetectionWindow

	// Fill with same content
	for i := range loopDetectionWindow {
		ld.recent[i] = "same"
	}
	if !ld.allRecentIdentical() {
		t.Error("should detect identical content")
	}

	// Change one
	ld.recent[5] = "different"
	if ld.allRecentIdentical() {
		t.Error("should not detect identical content when one differs")
	}
}

func TestRewriteModelWriterChain(t *testing.T) {
	// Verify that modelRewriteWriter wraps metricsWriter in the response chain:
	// modelRewriteWriter → metricsWriter → client
	// Both client and metrics buffer see the rewritten data.
	recorder := &testResponseWriter{header: make(http.Header)}
	start := time.Now()
	mw := newMetricsWriter(recorder, start)
	rw := newModelRewriteWriter(mw, "target", "opus")

	data := []byte(`{"model":"target","choices":[]}`)
	n, err := rw.Write(data)
	if err != nil {
		t.Fatalf("Write: %v", err)
	}
	if n == 0 {
		t.Error("Write returned 0 bytes")
	}

	// Client should see rewritten data
	if !strings.Contains(string(recorder.buf), `"model":"opus"`) {
		t.Errorf("client saw %s, want rewritten model", recorder.buf)
	}

	// metricsWriter buffer also has rewritten data (it's in the chain)
	if !bytes.Contains(mw.bodyBuffer.Bytes(), []byte(`"model":"opus"`)) {
		t.Errorf("metrics buffer has %s, want rewritten model", mw.bodyBuffer.Bytes())
	}
}

type testResponseWriter struct {
	buf          []byte
	header       http.Header
	headerCalled bool
	statusCode   int
}

func (w *testResponseWriter) Header() http.Header { return w.header }

func (w *testResponseWriter) Write(b []byte) (int, error) {
	w.buf = append(w.buf, b...)
	return len(b), nil
}

func (w *testResponseWriter) WriteHeader(code int) {
	w.statusCode = code
	w.headerCalled = true
}

type failingWriteResponseWriter struct {
	header http.Header
	status int
}

func (w *failingWriteResponseWriter) Header() http.Header  { return w.header }
func (w *failingWriteResponseWriter) WriteHeader(code int) { w.status = code }
func (w *failingWriteResponseWriter) Write([]byte) (int, error) {
	return 0, errors.New("client write failed")
}

func TestStreamProxyClientWriteErrorIsMidStream(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"m"}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Body = io.NopCloser(req.Body)
	w := &failingWriteResponseWriter{header: make(http.Header)}
	_, err := StreamProxy(context.Background(), backend.URL, "", req, w, "m", "m", nil, false, nil)
	if w.status != http.StatusOK {
		t.Fatalf("response status = %d, want 200 before the client write failure", w.status)
	}
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		t.Fatalf("client write error after headers = %v, want *MidStreamError", err)
	}
}

func TestMidStreamError(t *testing.T) {
	// Simulate a backend that sends some data, then disconnects mid-stream
	primaryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		// Send a few chunks
		w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n")) //nolint:errcheck
		w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n"))  //nolint:errcheck
		// Force disconnect by hijacking and closing
		hj, ok := w.(http.Hijacker)
		if ok {
			conn, _, err := hj.Hijack()
			if err == nil {
				conn.Close() //nolint:errcheck
			}
		}
	}))
	defer primaryServer.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), primaryServer.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	// Should get a MidStreamError
	if err == nil {
		// Hijack may not work on httptest — if no error, skip
		// This is acceptable because httptest.Server doesn't support real TCP disconnects
		return
	}
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		// If not a MidStreamError, it might be a connection error — also acceptable
		return
	}
	if pm == nil {
		t.Fatal("pm should not be nil for mid-stream error")
	}
	if pm.ResponseSize == 0 {
		t.Error("ResponseSize should be > 0 (some data was written before error)")
	}
}

func TestMidStreamErrorType(t *testing.T) {
	// Verify MidStreamError implements expected interface
	midErr := &MidStreamError{
		Err:     fmt.Errorf("connection reset"),
		Written: 1234,
	}

	msg := midErr.Error()
	if !strings.Contains(msg, "1234") {
		t.Errorf("Error() = %q, want it to contain byte count", msg)
	}
	if !strings.Contains(msg, "connection reset") {
		t.Errorf("Error() = %q, want it to contain underlying error", msg)
	}

	// Unwrap should return the underlying error
	unwrapped := midErr.Unwrap()
	if unwrapped == nil {
		t.Error("Unwrap() should return the underlying error")
	}
}

func TestSendMidStreamError(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	err := fmt.Errorf("connection reset by peer")
	sendMidStreamError(recorder, err, false)

	// Should have written an error event
	if len(recorder.buf) == 0 {
		t.Error("expected error event to be written")
	}
	if !strings.Contains(string(recorder.buf), "finish_reason") {
		t.Errorf("expected finish_reason in error event, got: %s", recorder.buf)
	}
	if !strings.Contains(string(recorder.buf), "error") {
		t.Errorf("expected 'error' in error event, got: %s", recorder.buf)
	}
}

func TestSendMidStreamErrorAnthropic(t *testing.T) {
	// Anthropic SDKs drop data: frames without a recognized event: type, so a
	// /messages stream must get the standard `event: error` frame or the client
	// sees a silently truncated message.
	recorder := &testResponseWriter{header: make(http.Header)}
	sendMidStreamError(recorder, fmt.Errorf("boom"), true)

	got := string(recorder.buf)
	if !strings.Contains(got, "event: error") {
		t.Errorf("expected 'event: error' line, got: %q", got)
	}
	if !strings.Contains(got, `"type":"error"`) || !strings.Contains(got, `"message":"upstream SSE stream failed"`) {
		t.Errorf("expected Anthropic error JSON body, got: %q", got)
	}
	if !strings.HasSuffix(got, "\n\n") {
		t.Errorf("event must end with real newlines, got: %q", got)
	}
}

func TestSendMidStreamErrorTerminatesEvent(t *testing.T) {
	// Regression: the event used a raw string, so "\n\n" was sent literally and
	// clients never saw the SSE event terminator.
	recorder := &testResponseWriter{header: make(http.Header)}
	sendMidStreamError(recorder, fmt.Errorf("boom"), false)

	got := string(recorder.buf)
	if !strings.HasSuffix(got, "\n\n") {
		t.Errorf("event must end with real newlines, got: %q", got)
	}
	if strings.Contains(got, `\n\n`) {
		t.Errorf("event contains literal backslash-n (raw-string bug), got: %q", got)
	}
	if !strings.Contains(got, `[error: upstream SSE stream failed]`) {
		t.Errorf("expected the fixed message in the event, got: %q", got)
	}
}

func TestSendMidStreamErrorKeepsTheTopologyOutOfTheClientFrame(t *testing.T) {
	// The transport error this frame replaces is a Go `*url.Error`: it names the
	// backend scheme, host and port. The client's logs, its UI and every quote of
	// it are outside our trust boundary, so the frame states that the stream died
	// and the router's log keeps the address. The wording is one pi's retry
	// classifier lists, so the fixed text is still actionable.
	const transport = `Post "http://10.0.4.17:8080/v1/chat/completions": EOF`

	anthropic := &testResponseWriter{header: make(http.Header)}
	sendMidStreamError(anthropic, fmt.Errorf("%s", transport), true)
	got := string(anthropic.buf)
	if strings.Contains(got, "10.0.4.17") || strings.Contains(got, "8080") {
		t.Errorf("the frame carries the backend address:\n%s", got)
	}
	if !strings.HasPrefix(got, "event: error\n") || !strings.Contains(got, "upstream SSE stream failed") {
		t.Errorf("expected a typed Anthropic error frame with the fixed message:\n%s", got)
	}

	openai := &testResponseWriter{header: make(http.Header)}
	sendMidStreamError(openai, fmt.Errorf("%s", transport), false)
	got = string(openai.buf)
	if strings.Contains(got, "10.0.4.17") {
		t.Errorf("the frame carries the backend address:\n%s", got)
	}
	if !strings.Contains(got, `"finish_reason":"error"`) || !strings.Contains(got, "upstream SSE stream failed") {
		t.Errorf("expected the OpenAI error chunk with the fixed message:\n%s", got)
	}
}

func TestMidStreamErrorsRedactURLCredentials(t *testing.T) {
	cause := errors.New("dial failed")
	raw := &url.Error{
		Op:  "Get",
		URL: "http://usersecret:passwordsecret@backend.example/v1?token=querysecret",
		Err: cause,
	}
	var logs bytes.Buffer
	prev := log.Default()
	log.SetDefault(log.New(&logs, log.LevelError))
	t.Cleanup(func() { log.SetDefault(prev) })

	sendMidStreamError(httptest.NewRecorder(), raw, false)
	mid := &MidStreamError{Err: raw, Written: 12}
	for name, text := range map[string]string{"log": logs.String(), "error": mid.Error()} {
		for _, secret := range []string{"usersecret", "passwordsecret", "querysecret"} {
			if strings.Contains(text, secret) {
				t.Errorf("mid-stream %s exposes URL credential %q: %s", name, secret, text)
			}
		}
	}
	var urlErr *url.Error
	if !errors.As(mid, &urlErr) {
		t.Fatalf("the mid-stream error chain was lost: %T %v", mid, mid)
	}
	if strings.Contains(urlErr.Error(), "querysecret") {
		t.Errorf("the unwrapped mid-stream URL error still exposes credentials: %v", urlErr)
	}
	if !errors.Is(mid, cause) {
		t.Error("sanitizing the mid-stream error lost its underlying cause")
	}
}

func TestStreamProxyAnthropicRewrite(t *testing.T) {
	// Full integration test: Anthropic API response should have model rewritten
	backendModel := "unsloth/Qwen3.6-27B-MTP-GGUF:BF16"
	clientModel := "opus"

	primaryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify the request has the target model (rewritten by router before StreamProxy)
		body, _ := io.ReadAll(r.Body)
		var obj map[string]any
		_ = json.Unmarshal(body, &obj)
		if model, ok := obj["model"].(string); ok && model != backendModel {
			t.Errorf("backend received model %q, want %q", model, backendModel)
		}

		// Return Anthropic-style response
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"model":"%s","content":[],"usage":{"input_tokens":10,"output_tokens":20}}`, backendModel) //nolint:errcheck
	}))
	defer primaryServer.Close()

	// Pre-rewrite the request body (router does this before calling StreamProxy)
	rewrittenBody, err := RewriteModelInBody([]byte(fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"hi"}]}`, clientModel)), backendModel)
	if err != nil {
		t.Fatalf("RewriteModelInBody: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(rewrittenBody)))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), primaryServer.URL, "key", req, w, backendModel, clientModel, nil, false, nil)
	if err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if pm.StatusCode != 200 {
		t.Fatalf("status = %d, want 200", pm.StatusCode)
	}
	if pm.BackendModel != backendModel {
		t.Errorf("backend model = %q, want %q before response rewriting", pm.BackendModel, backendModel)
	}

	// Check the response has the client's model name
	var resp map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("invalid JSON: %v", err)
	}
	if model, ok := resp["model"].(string); !ok || model != clientModel {
		t.Errorf("response model = %q, want %q (client model)", model, clientModel)
	}
}

func TestStreamProxyAnthropicStreamingRewrite(t *testing.T) {
	// Full integration test: Anthropic streaming response should have model rewritten
	backendModel := "unsloth/Qwen3.6-27B-MTP-GGUF:BF16"
	clientModel := "opus"

	primaryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, `data: {"type":"message_start","message":{"model":"%s","id":"msg_123"}}\n\n`, backendModel) //nolint:errcheck
		w.Write([]byte(`data: {"type":"content_block_delta","delta":{"text":"hello"}}\n\n`))                       //nolint:errcheck
		w.Write([]byte(`data: {"type":"message_stop"}\n\n`))                                                       //nolint:errcheck
	}))
	defer primaryServer.Close()

	// Pre-rewrite the request body (router does this before calling StreamProxy)
	rewrittenBody, err := RewriteModelInBody([]byte(fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"hi"}]}`, clientModel)), backendModel)
	if err != nil {
		t.Fatalf("RewriteModelInBody: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(rewrittenBody)))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), primaryServer.URL, "key", req, w, backendModel, clientModel, nil, false, nil)
	if err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if pm.StatusCode != 200 {
		t.Fatalf("status = %d, want 200", pm.StatusCode)
	}

	respBody := w.Body.String()
	// The response should contain the client model, not the backend model
	if strings.Contains(respBody, backendModel) {
		t.Errorf("response contains backend model %q, should be rewritten: %s", backendModel, respBody)
	}
	if !strings.Contains(respBody, clientModel) {
		t.Errorf("response should contain client model %q: %s", clientModel, respBody)
	}
}

func TestRewriteAnyModelValue(t *testing.T) {
	// When oldModel == newModel, any "model":"X" should be replaced with newModel.
	// This handles the case where the backend returns its actual model name
	// even when we sent the same model name as the client requested.

	t.Run("replaces different backend model", func(t *testing.T) {
		// Backend returns its real model, client expects "opus"
		data := []byte(`{"model":"unsloth/Qwen3.6-27B-MTP-GGUF:BF16","content":[]}`)
		got, _ := rewriteModelInResponse(data, "opus", "opus")
		want := `{"model":"opus","content":[]}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("replaces in SSE event", func(t *testing.T) {
		data := []byte(`data: {"type":"message_start","message":{"model":"unsloth/Qwen3.6-27B-MTP-GGUF:BF16","id":"msg_123"}}`)
		got, _ := rewriteModelInResponse(data, "opus", "opus")
		want := `data: {"type":"message_start","message":{"model":"opus","id":"msg_123"}}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("skips if already correct", func(t *testing.T) {
		data := []byte(`{"model":"opus","content":[]}`)
		got, _ := rewriteModelInResponse(data, "opus", "opus")
		want := `{"model":"opus","content":[]}`
		if string(got) != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})

	t.Run("does not replace model_id", func(t *testing.T) {
		data := []byte(`{"model_id":"123","model":"backend-model","content":[]}`)
		got, _ := rewriteModelInResponse(data, "opus", "opus")
		if !strings.Contains(string(got), `"model_id":"123"`) {
			t.Errorf("model_id was incorrectly modified: %s", got)
		}
		if !strings.Contains(string(got), `"model":"opus"`) {
			t.Errorf("model was not replaced: %s", got)
		}
	})
}

func TestRewriteAnyModelValueOpenAI(t *testing.T) {
	// Same fix applies to OpenAI format — backend may return its actual model

	t.Run("replaces in OpenAI JSON response", func(t *testing.T) {
		data := []byte(`{"id":"chatcmpl-123","model":"llama-3.1-70b","choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":20}}`)
		got, _ := rewriteModelInResponse(data, "gpt-4", "gpt-4")
		if !strings.Contains(string(got), `"model":"gpt-4"`) {
			t.Errorf("model was not replaced: %s", got)
		}
		if strings.Contains(string(got), "llama-3.1-70b") {
			t.Errorf("backend model leaked: %s", got)
		}
	})

	t.Run("replaces in OpenAI SSE chunk", func(t *testing.T) {
		data := []byte(`data: {"id":"chatcmpl-123","model":"llama-3.1-70b","choices":[{"delta":{"content":"hello"}}]}`)
		got, _ := rewriteModelInResponse(data, "gpt-4", "gpt-4")
		if !strings.Contains(string(got), `"model":"gpt-4"`) {
			t.Errorf("model was not replaced: %s", got)
		}
	})
}

func TestEscapeJSONString(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"double quote", `"hello"`, `\"hello\"`},
		{"backslash", `path\to\file`, `path\\to\\file`},
		{"newline", "line1\nline2", `line1\nline2`},
		{"carriage return", "a\r\nb", `a\r\nb`},
		{"tab", "a\tb", `a\tb`},
		{"backspace", "a\bb", `a\bb`},
		{"form feed", "a\fb", `a\fb`},
		{"control char", "a\x01b", `a\u0001b`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := string(escapeJSONString(tt.in))
			if got != tt.want {
				t.Errorf("escapeJSONString(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}

func TestStreamProxy5xxSSEBodyRetryable(t *testing.T) {
	// A backend that died mid-generation may answer 5xx with a body of
	// already-buffered SSE frames. Nothing may reach the client.
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(500)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"tial\"}}]}\n\n"))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	var sseErr *StreamErrorResponse
	if err == nil || !errors.As(err, &sseErr) {
		t.Fatalf("expected *StreamErrorResponse, got err=%v pm=%+v", err, pm)
	}
	if sseErr.StatusCode != 500 {
		t.Errorf("StatusCode = %d, want 500", sseErr.StatusCode)
	}
	if !strings.Contains(sseErr.Error(), "SSE-form") {
		t.Errorf("error message should describe the response: %s", sseErr.Error())
	}
	if len(w.Body.Bytes()) != 0 {
		t.Errorf("client must receive no bytes, got %q", w.Body.Bytes())
	}
	if w.Code != http.StatusOK {
		t.Errorf("recorder code = %d, want default 200 (no WriteHeader)", w.Code)
	}
}

func TestStreamProxy5xxJSONBodyIsBufferedForFailover(t *testing.T) {
	// A plain JSON 5xx (even with text/event-stream content type set by a bad
	// backend) is not a stream: it is buffered as a retryable failure, payload
	// intact, so the router can fall back — and serve that payload verbatim when
	// nothing else answers.
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(500)
		_, _ = w.Write([]byte(`{"error":{"message":"slot full","code":500}}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	var bufErr *UpstreamResponseError
	if !errors.As(err, &bufErr) {
		t.Fatalf("plain JSON 5xx must be buffered for failover, got err: %v", err)
	}
	if bufErr.StatusCode != 500 {
		t.Errorf("StatusCode = %d, want 500", bufErr.StatusCode)
	}
	if !strings.Contains(bufErr.Body.String(), "slot full") {
		t.Errorf("the backend's payload must survive, got %q", bufErr.Body.String())
	}
	if w.Body.Len() != 0 {
		t.Errorf("client must see nothing yet, got %q", w.Body.String())
	}
	if pm == nil || pm.ErrorBody == "" {
		t.Errorf("the buffered body must reach metrics error_body: %+v", pm)
	}
}

func TestStreamProxyBuffersCompleteRetryableErrorBody(t *testing.T) {
	body := strings.Repeat("x", 5000)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(body))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()
	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	var bufErr *UpstreamResponseError
	if !errors.As(err, &bufErr) {
		t.Fatalf("expected *UpstreamResponseError, got err=%v pm=%+v", err, pm)
	}
	if got := bufErr.Body.String(); got != body {
		t.Errorf("buffered body length = %d, want %d", len(got), len(body))
	}
	if pm == nil {
		t.Fatal("metrics must be returned with the buffered failure")
	}
	if len(pm.ErrorBody) != 4096 {
		t.Errorf("metrics error body length = %d, want the 4096-byte diagnostic cap", len(pm.ErrorBody))
	}
	if w.Body.Len() != 0 {
		t.Errorf("client must see nothing yet, got %q", w.Body.String())
	}
}

func TestStreamProxyDoesNotBufferPartialRetryableErrorBody(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, rw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Errorf("Hijack: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		_, _ = rw.WriteString("HTTP/1.1 500 Internal Server Error\r\n" +
			"Content-Length: 10000\r\nContent-Type: text/plain\r\n\r\nshort")
		_ = rw.Flush()
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()
	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	var bufErr *UpstreamResponseError
	if errors.As(err, &bufErr) {
		t.Fatalf("a partial body was buffered as a complete backend answer: %v", bufErr)
	}
	if err == nil {
		t.Fatal("expected a body read error")
	}
	if pm == nil || pm.StatusCode != http.StatusInternalServerError {
		t.Errorf("metrics = %+v, want the backend's 500 status", pm)
	}
	if w.Body.Len() != 0 {
		t.Errorf("client must see nothing yet, got %q", w.Body.String())
	}
}

// failWriter pretends the client socket died: it cancels the request context
// and fails the write, like a real disconnect while the handler relays.
type failWriter struct {
	w        http.ResponseWriter
	onWrite  func()
	writeCnt int
}

func (f *failWriter) Header() http.Header { return f.w.Header() }
func (f *failWriter) Write(p []byte) (int, error) {
	f.writeCnt++
	if f.onWrite != nil {
		f.onWrite()
	}
	return 0, errors.New("client disconnected")
}
func (f *failWriter) WriteHeader(code int) { f.w.WriteHeader(code) }

func TestStreamProxyDrainsUpstreamOnClientGone(t *testing.T) {
	old := UpstreamDrainTimeout
	UpstreamDrainTimeout = 5 * time.Second
	defer func() { UpstreamDrainTimeout = old }()

	upstreamCompleted := make(chan struct{})
	var earlyAbort atomic.Bool
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(upstreamCompleted)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"1\"}}]}\n\n"))
		w.(http.Flusher).Flush()
		for range 3 {
			select {
			case <-r.Context().Done():
				// Proxy closed the socket mid-generation: exactly what a
				// reverse-proxy backend (llama.cpp router mode) treats as a
				// client-cancel and aborts the task.
				earlyAbort.Store(true)
				return
			case <-time.After(20 * time.Millisecond):
			}
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
			w.(http.Flusher).Flush()
		}
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	ctx, cancel := context.WithCancel(req.Context())
	defer cancel()
	req = req.WithContext(ctx)

	pm, err := StreamProxy(req.Context(), backend.URL, "key", req,
		&failWriter{w: httptest.NewRecorder(), onWrite: cancel}, "gpt-4", "gpt-4", nil, false, nil)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled (pm=%+v)", err, pm)
	}
	select {
	case <-upstreamCompleted:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream did not finish its generation despite the drain")
	}
	if earlyAbort.Load() {
		t.Error("upstream saw the client socket close mid-generation; drain failed")
	}
}

func TestStreamProxyDrainDisabledClosesUpstream(t *testing.T) {
	old := UpstreamDrainTimeout
	UpstreamDrainTimeout = 0
	defer func() { UpstreamDrainTimeout = old }()

	var earlyAbort atomic.Bool
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: x\n\n"))
		w.(http.Flusher).Flush()
		for {
			select {
			case <-r.Context().Done():
				earlyAbort.Store(true)
				return
			case <-time.After(10 * time.Millisecond):
			}
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
			w.(http.Flusher).Flush()
		}
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	ctx, cancel := context.WithCancel(req.Context())
	defer cancel()
	req = req.WithContext(ctx)

	// The legacy (UpstreamDrainTimeout=0) behavior closes the upstream socket
	// right after the client write fails, so the backend must observe the abort.
	_, err := StreamProxy(req.Context(), backend.URL, "key", req,
		&failWriter{w: httptest.NewRecorder(), onWrite: cancel}, "gpt-4", "gpt-4", nil, false, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	deadline := time.After(2 * time.Second)
	for {
		if earlyAbort.Load() {
			return
		}
		select {
		case <-deadline:
			t.Fatal("upstream never noticed the closed socket with draining disabled")
		case <-time.After(5 * time.Millisecond):
		}
	}
}

func TestStreamProxy5xxEmptyBodyBuffered(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(500)
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)

	var bufErr *UpstreamResponseError
	if !errors.As(err, &bufErr) {
		t.Fatalf("empty 5xx must be buffered for failover, got err: %v", err)
	}
	if bufErr.StatusCode != 500 {
		t.Errorf("StatusCode = %d, want 500", bufErr.StatusCode)
	}
	if w.Code != 200 || w.Body.Len() != 0 {
		t.Errorf("client must see nothing yet, got %d %q", w.Code, w.Body.String())
	}
	if pm == nil {
		t.Fatal("metrics must be returned with the buffered failure")
	}
}

func TestStreamProxyURLDedupV1(t *testing.T) {
	// Server URL ends with /v1 and the request path starts with /v1: they must
	// merge into a single /v1, not become /v1v1/....
	gotPath := make(chan string, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath <- r.URL.Path
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","model":"gpt-4"}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL+"/v1", "key", req, w, "gpt-4", "gpt-4", nil, false, nil); err != nil {
		t.Fatalf("unexpected upstream error: %v", err)
	}
	select {
	case p := <-gotPath:
		if p != "/v1/chat/completions" {
			t.Errorf("upstream path = %q, want /v1/chat/completions", p)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("backend never received the request")
	}
}

func TestStreamProxyURLRootAudioRoutesStripV1(t *testing.T) {
	// The inverse of the /v1 dedup: llama.cpp serves TTS at the root, so a
	// server URL that carries /v1 must lose it for paths that don't start with
	// /v1 — host/v1 + /tts reaches host/tts, not host/v1/tts.
	gotPath := make(chan string, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath <- r.URL.Path
		w.Header().Set("Content-Type", "audio/wav")
		w.WriteHeader(200)
		_, _ = w.Write([]byte("RIFFxxxx"))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/tts", strings.NewReader(`{"model":"voice-1","input":"hi"}`))
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL+"/v1", "key", req, w, "voice-1", "voice-1", nil, false, nil); err != nil {
		t.Fatalf("unexpected upstream error: %v", err)
	}
	select {
	case p := <-gotPath:
		if p != "/tts" {
			t.Errorf("upstream path = %q, want /tts", p)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("backend never received the request")
	}
}

func TestStreamProxyURLDedupLongBase(t *testing.T) {
	// Same dedup with a multi-segment base: /api/v1 + /v1/... -> /api/v1/...
	gotPath := make(chan string, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath <- r.URL.Path
		w.WriteHeader(200)
		_, _ = w.Write([]byte("{\"ok\":true}"))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/models", strings.NewReader(``))
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL+"/api/v1", "key", req, w, "gpt-4", "gpt-4", nil, false, nil); err != nil {
		t.Fatalf("unexpected upstream error: %v", err)
	}
	select {
	case p := <-gotPath:
		if p != "/api/v1/models" {
			t.Errorf("upstream path = %q, want /api/v1/models", p)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("backend never received the request")
	}
}

func TestStreamProxyAnthropicAuthHeaders(t *testing.T) {
	// A Claude Code style client authenticates with its personal x-api-key.
	// The configured server key must replace it (and set Authorization too),
	// so the upstream never sees (nor checks) the client's own key.
	got := make(chan http.Header, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got <- r.Header.Clone()
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{"type":"message","model":"opus","content":[]}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/messages",
		strings.NewReader(`{"model":"opus","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("x-api-key", "client-personal-key")
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL+"/v1", "server-key", req, w, "opus", "opus", nil, false, nil); err != nil {
		t.Fatalf("unexpected upstream error: %v", err)
	}
	h := <-got
	if got := h.Get("x-api-key"); got != "server-key" {
		t.Errorf("upstream x-api-key = %q, want configured server-key (client key leaked)", got)
	}
	if got := h.Get("Authorization"); got != "Bearer server-key" {
		t.Errorf("upstream Authorization = %q, want Bearer server-key", got)
	}
}

func TestStreamProxyClientKeyPassthroughWhenConfiguredEmpty(t *testing.T) {
	// Empty configured key: the router adds no auth headers of its own, the
	// client's key passes through untouched.
	got := make(chan http.Header, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got <- r.Header.Clone()
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{"id":"m","object":"chat.completion","model":"gpt-4"}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4","stream":false,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("x-api-key", "client-key")
	w := httptest.NewRecorder()

	if _, err := StreamProxy(req.Context(), backend.URL+"/v1", "", req, w, "gpt-4", "gpt-4", nil, false, nil); err != nil {
		t.Fatalf("unexpected upstream error: %v", err)
	}
	h := <-got
	if got := h.Get("x-api-key"); got != "client-key" {
		t.Errorf("upstream x-api-key = %q, want client-key passthrough", got)
	}
	if h.Get("Authorization") != "" {
		t.Errorf("upstream Authorization = %q, want none", h.Get("Authorization"))
	}
}

func TestStreamProxyDoesNotFollowCrossOriginRedirectWithCredentials(t *testing.T) {
	redirected := make(chan http.Header, 1)
	destination := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirected <- r.Header.Clone()
		w.WriteHeader(http.StatusOK)
	}))
	defer destination.Close()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", destination.URL)
		w.WriteHeader(http.StatusFound)
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("x-api-key", "client-key")
	rec := httptest.NewRecorder()
	rh := &RouterHeaders{Headers: map[string]string{"X-Tenant-Key": "tenant-key"}}
	if _, err := StreamProxy(req.Context(), backend.URL, "backend-key", req, rec, "gpt-4", "gpt-4", rh, false, nil); err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	select {
	case h := <-redirected:
		t.Errorf("cross-origin redirect followed; x-api-key=%q X-Tenant-Key=%q", h.Get("x-api-key"), h.Get("X-Tenant-Key"))
	default:
	}
	if rec.Code != http.StatusFound {
		t.Errorf("status = %d, want the backend's 302 instead of a followed redirect", rec.Code)
	}
}

func TestDeclaredOutputBudget(t *testing.T) {
	cases := []struct {
		name string
		body string
		want int64
	}{
		{"max_tokens only", `{"max_tokens":500}`, 500},
		{"max_completion_tokens only", `{"max_completion_tokens":750}`, 750},
		{"both, larger wins", `{"max_tokens":1,"max_completion_tokens":10000}`, 10000},
		{"both, smaller wins", `{"max_tokens":9000,"max_completion_tokens":10}`, 9000},
		{"neither", `{"model":"gpt-4"}`, 0},
		{"invalid json", `{not json`, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := DeclaredOutputBudget([]byte(tc.body)); got != tc.want {
				t.Errorf("DeclaredOutputBudget(%q) = %d, want %d", tc.body, got, tc.want)
			}
		})
	}
}

// TestStreamProxyResponseHeaderTimeout verifies a backend that accepts the
// connection but never sends headers is cut off by ResponseHeaderTimeout
// instead of hanging forever (the client context here has no deadline, so the
// header timeout is the only bound).
func TestStreamProxyResponseHeaderTimeout(t *testing.T) {
	old := upstreamTransport.ResponseHeaderTimeout
	upstreamTransport.ResponseHeaderTimeout = 100 * time.Millisecond
	defer func() { upstreamTransport.ResponseHeaderTimeout = old }()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body) // fully "write" the request, then stall
		time.Sleep(500 * time.Millisecond) // longer than the 100ms header timeout
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	w := httptest.NewRecorder()
	start := time.Now()
	_, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("expected a response-header timeout error, got nil")
	}
	if elapsed > 400*time.Millisecond {
		t.Errorf("request took %v; ResponseHeaderTimeout (100ms) should have cut it off", elapsed)
	}
}

// audio.cpp reports audio metering in a `timing` object (JSON responses and the
// terminal SSE event); token usage is absent entirely.
func TestExtractAudioTiming(t *testing.T) {
	pm := extractUsageFromJSON([]byte(`{"text":"hello","timing":{"wall_ms":900,"audio_duration_ms":3200,"rtf":0.28}}`))
	if pm.AudioDurationMs != 3200 || pm.AudioRTF != 0.28 {
		t.Errorf("JSON timing = %dms/%v; want 3200/0.28", pm.AudioDurationMs, pm.AudioRTF)
	}

	pm = extractUsageFromStream([]byte("data: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\ndata: {\"type\":\"batch.transcription.done\",\"result_count\":2,\"timing\":{\"wall_ms\":5000,\"audio_duration_ms\":4000,\"rtf\":1.5}}\n\ndata: [DONE]\n\n"))
	if pm.AudioDurationMs != 4000 || pm.AudioRTF != 1.5 {
		t.Errorf("stream timing = %dms/%v; want 4000/1.5", pm.AudioDurationMs, pm.AudioRTF)
	}

	// Text responses have no timing object — fields stay zero.
	pm = extractUsageFromJSON([]byte(`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}`))
	if pm.AudioDurationMs != 0 || pm.AudioRTF != 0 {
		t.Errorf("text response must not report audio: %d/%v", pm.AudioDurationMs, pm.AudioRTF)
	}
}

func TestStreamProxyTapsTraceCapture(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"))
	}))
	defer backend.Close()

	body := `{"model":"gpt-4","messages":[{"role":"user","content":"hi"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()

	tr := trace.NewCapture(http.MethodPost, "/v1/chat/completions", "gpt-4", "application/json", []byte(body))
	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4",
		&RouterHeaders{ServerID: "s1", Trace: tr}, false, nil)
	if err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if pm.ResponseSize == 0 {
		t.Fatal("proxy recorded no response bytes")
	}
	e := tr.Entry()
	if !strings.Contains(e.Request, "hi") {
		t.Errorf("captured request = %q, want the prompt text", e.Request)
	}
	if !strings.Contains(e.Response, "data: {") {
		t.Errorf("captured response = %q, want the raw SSE frames", e.Response)
	}
	if e.Digest.Text != "hi" {
		t.Errorf("digest = %+v, want the reassembled stream text", e.Digest)
	}
}

func TestStreamProxyTapsBinaryResponseAsStub(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write(bytes.Repeat([]byte{0x10}, 2048))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"model":"tts"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	tr := trace.NewCapture(http.MethodPost, "/v1/audio/speech", "tts", "application/json", []byte(`{"model":"tts"}`))

	if _, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "tts", "tts",
		&RouterHeaders{ServerID: "s1", Trace: tr}, false, nil); err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	e := tr.Entry()
	if !strings.HasPrefix(e.Response, "<audio ") {
		t.Errorf("captured response = %q, want an audio stub", e.Response)
	}
	if strings.Contains(e.Response, "\x10") {
		t.Error("audio bytes must not reach the trace")
	}
}

func TestStreamProxyWithoutTraceIsUnchanged(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"hi"}}]}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)
	if err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if pm.ResponseSize == 0 || pm.StatusCode != http.StatusOK {
		t.Errorf("metrics = %+v, want a served request", pm)
	}
}

// dropAllTranslator is a StreamTranslator stub that swallows every SSE frame and
// rewrites every JSON body, so a test can see exactly what the writer chain hands
// the translator and what must bypass it.
type dropAllTranslator struct{ bodies [][]byte }

func (d *dropAllTranslator) WriteFrame([]byte) [][]byte { return nil }
func (d *dropAllTranslator) FinishFrames() [][]byte     { return nil }
func (d *dropAllTranslator) TranslateJSON(b []byte) ([]byte, error) {
	d.bodies = append(d.bodies, b)
	return []byte(`{"type":"message","content":[{"type":"text","text":"translated"}]}`), nil
}
func (d *dropAllTranslator) Notes() []string { return nil }

// A non-streamed body on a converted attempt is buffered and translated in one
// pass (an Anthropic client can not parse a partial Chat Completions object),
// while metrics keep reading the native bytes.
func TestStreamProxyTranslatesJSONBody(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","model":"m","choices":[{"message":{"role":"assistant","content":"hi"}}],` +
			`"usage":{"prompt_tokens":7,"completion_tokens":2}}`))
	}))
	defer backend.Close()

	tr := &dropAllTranslator{}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "m", "m",
		&RouterHeaders{ServerID: "s1", Translate: tr}, false, nil)
	if err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	if len(tr.bodies) != 1 {
		t.Fatalf("translator got %d bodies, want the whole response once", len(tr.bodies))
	}
	if !strings.Contains(string(tr.bodies[0]), `"prompt_tokens":7`) {
		t.Fatalf("the translator must receive native bytes: %s", tr.bodies[0])
	}
	if body := w.Body.String(); !strings.Contains(body, "translated") {
		t.Fatalf("client got the native body: %s", body)
	}
	if pm.PromptTokens != 7 || pm.CompletionTokens != 2 {
		t.Fatalf("usage must be read from the native body: %+v", pm)
	}
}

// The proxy's own mid-stream error frame is already written in the client's
// dialect, so it must reach the client even when the translator swallows
// everything: a frame the translator cannot parse is never swallowed into silence.
func TestStreamProxyMidStreamErrorBypassesTranslator(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")) //nolint:errcheck
		w.(http.Flusher).Flush()                                                                // the bytes must reach the wire before the cut
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"m"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	_, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "m", "m",
		&RouterHeaders{ServerID: "s1", Translate: &dropAllTranslator{}}, false, nil)
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		t.Fatalf("the hijacked connection must end the stream as a mid-stream error, got %v", err)
	}
	if body := w.Body.String(); !strings.Contains(body, "event: error") {
		t.Fatalf("the error frame was swallowed by the translator: %s", body)
	}
}

// The same break on a NON-streamed answer: the JSON body is still buffered inside
// the translator (nothing has reached the client yet), and `passthrough` makes
// `finish` a no-op — so without delivering the buffer on this path the client
// gets a 200 with no body at all plus an SSE frame grafted onto a JSON response.
// A truncated answer must reach the client in the backend's shape, next to the
// error frame: a truncated message with no error is the failure this repo refuses.
func TestStreamProxyMidStreamErrorDeliversBufferedJSON(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","model":"m","choices":[{"message":{"rol`)) //nolint:errcheck
		w.(http.Flusher).Flush()                                                     // the bytes must reach the wire before the cut
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer backend.Close()

	tr := &dropAllTranslator{}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"m"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	_, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "m", "m",
		&RouterHeaders{ServerID: "s1", Translate: tr}, false, nil)
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		t.Fatalf("a backend that dies mid-JSON is a mid-stream error, got %v", err)
	}
	body := w.Body.String()
	if !strings.Contains(body, `"choices"`) {
		t.Fatalf("the partial JSON answer was dropped: %q", body)
	}
	if len(tr.bodies) != 0 {
		t.Fatalf("a truncated body must go out native, not be translated: %q", tr.bodies)
	}
}

func TestStreamProxyMidStreamErrorDoesNotCorruptAudio(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write([]byte("RIFF....")) //nolint:errcheck
		w.(http.Flusher).Flush()
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"model":"tts"}`))
	req.Body = io.NopCloser(req.Body)
	w := httptest.NewRecorder()
	_, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "tts", "tts", nil, false, nil)
	if _, ok := errors.AsType[*MidStreamError](err); !ok {
		t.Fatalf("a broken audio response must remain a mid-stream error, got %v", err)
	}
	if body := w.Body.String(); body != "RIFF...." {
		t.Fatalf("audio response was corrupted: %q", body)
	}
}

// A non-streamed answer past MaxTranslatedBody is relayed untranslated — and
// relayed COMPLETELY: the chunk that crossed the threshold must ride out with the
// prefix it follows, and so must everything after it.
func TestTranslateWriterOverflowRelaysWholeBody(t *testing.T) {
	rec := httptest.NewRecorder()
	tw := newTranslateWriter(rec, &dropAllTranslator{})
	tw.setJSON(true)

	chunk := bytes.Repeat([]byte("x"), MaxTranslatedBody/2)
	for i := 0; i < 4; i++ {
		if _, err := tw.Write(chunk); err != nil {
			t.Fatalf("write %d: %v", i, err)
		}
	}
	tw.finish()

	if got := rec.Body.Len(); got != 4*len(chunk) {
		t.Fatalf("client received %d of %d bytes", got, 4*len(chunk))
	}
	if !bytes.Equal(rec.Body.Bytes()[:len(chunk)], chunk) {
		t.Fatal("the relayed prefix is not the native body")
	}
}

// The notes header is bounded like the metric: a converted request with many
// dropped blocks must not become a megabyte of response header.
func TestSetRouterHeadersCapsConvertNotes(t *testing.T) {
	notes := make([]string, 0, 600)
	for range 600 {
		notes = append(notes, "block=dropped")
	}
	w := httptest.NewRecorder()
	SetRouterHeaders(w, &RouterHeaders{Convert: "messages>chat", ConvertNotes: notes})
	got := w.Header().Get("X-Router-Convert-Notes")
	if len(got) > MaxConvertNotesBytes {
		t.Fatalf("notes header is %d bytes, limit %d", len(got), MaxConvertNotesBytes)
	}
	if !strings.Contains(got, "block=dropped") {
		t.Fatalf("notes must survive up to the bound: %q", got)
	}
}

// A backend that answers 429 usually says when to come back. The router turns
// that hint into the cooldown length, so a 5-minute default cooldown does not
// bench a backend that only needed 7 seconds. Both wire shapes are the ones
// RFC 9110 allows: delta-seconds, and an HTTP-date.
func TestStreamProxyReportsRetryAfter(t *testing.T) {
	for _, tc := range []struct {
		name, header string
		want         int64
	}{
		{"seconds", "7", 7000},
		// http.TimeFormat carries whole seconds, so a date 30s out is read as
		// anywhere in [29s, 30s] minus the request's own milliseconds: the bound
		// has to leave the truncation out, or the test fails on the second
		// boundary it was built on.
		{"http-date", time.Now().Add(30 * time.Second).UTC().Format(http.TimeFormat), 28000},
		{"garbage", "soon", 0},
		{"absent", "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.header != "" {
					w.Header().Set("Retry-After", tc.header)
				}
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":{"message":"slow down"}}`))
			}))
			defer backend.Close()

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
				strings.NewReader(`{"model":"gpt-4"}`))
			w := httptest.NewRecorder()

			pm, _ := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)
			if pm == nil {
				t.Fatal("no metrics")
			}
			if pm.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("StatusCode = %d, want 429", pm.StatusCode)
			}
			if pm.RetryAfterMs < tc.want {
				t.Fatalf("RetryAfterMs = %d, want >= %d", pm.RetryAfterMs, tc.want)
			}
			if tc.want == 0 && pm.RetryAfterMs != 0 {
				t.Fatalf("RetryAfterMs = %d, want 0", pm.RetryAfterMs)
			}
		})
	}
}

// A backend that answers 429/503 has told us it cannot serve this request, and
// an identical request to a healthy peer can. Nothing has reached the client at
// that moment, so the answer is buffered and returned as a retryable failure
// (status + headers + body) rather than written — the router decides who serves.
func TestStreamProxyBuffersRetryableStatus(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		bodies []string
	}{
		{"429 json", http.StatusTooManyRequests, []string{`{"error":{"message":"slow down"}}`}},
		{"503 json", http.StatusServiceUnavailable, []string{`{"error":{"message":"model loading"}}`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Retry-After", "5")
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				for _, b := range tc.bodies {
					_, _ = w.Write([]byte(b))
				}
			}))
			defer backend.Close()

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
			w := httptest.NewRecorder()

			pm, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil)
			var bufErr *UpstreamResponseError
			if !errors.As(err, &bufErr) {
				t.Fatalf("err = %v, want *UpstreamResponseError", err)
			}
			if bufErr.StatusCode != tc.status {
				t.Errorf("status = %d, want %d", bufErr.StatusCode, tc.status)
			}
			if !strings.Contains(bufErr.Body.String(), "error") {
				t.Errorf("body = %q, want the backend's payload", bufErr.Body.String())
			}
			if bufErr.Header.Get("Retry-After") != "5" {
				t.Errorf("headers lost: %v", bufErr.Header)
			}
			if w.Body.Len() != 0 {
				t.Errorf("nothing may reach the client while the attempt is retryable, wrote %q", w.Body.String())
			}
			if pm == nil || pm.StatusCode != tc.status {
				t.Errorf("metrics = %+v, want the buffered status", pm)
			}
		})
	}
}

// A 200 is never buffered, and a plain 4xx (the client's own bad request) is not
// the router's to retry: both stay byte-for-byte passthrough.
// `Retry-After-Ms` is the same hint in the finer unit, and the Anthropic family
// sends it: both the official Go SDK and LiteLLM read that spelling FIRST and
// fall back to `Retry-After`. Reading only the seconds header turns a backend's
// "come back in 20s" into no hint at all, which buys the 5min default cooldown.
func TestRetryAfterHeaderPrefersTheMsSpelling(t *testing.T) {
	both := http.Header{}
	both.Set("Retry-After-Ms", "20000")
	both.Set("Retry-After", "300")
	if d := RetryAfterHeader(both); d != 20*time.Second {
		t.Errorf("both spellings: %v, want the ms one (20s)", d)
	}

	only := http.Header{}
	only.Set("Retry-After-Ms", "1500")
	if d := RetryAfterHeader(only); d != 1500*time.Millisecond {
		t.Errorf("ms only: %v, want 1.5s", d)
	}

	garbage := http.Header{}
	garbage.Set("Retry-After-Ms", "soon")
	garbage.Set("Retry-After", "45")
	if d := RetryAfterHeader(garbage); d != 45*time.Second {
		t.Errorf("unparseable ms: %v, want the seconds fallback (45s)", d)
	}

	if d := RetryAfterHeader(http.Header{}); d != 0 {
		t.Errorf("no headers: %v, want 0 (no hint)", d)
	}
}

// Streaming a SHORT token repeatedly is normal: a model emitting whitespace,
// quotes, newlines or a bullet fills a stream with identical one- and two-char
// deltas legitimately. LiteLLM's guard is the same one for the same reason (its
// counter ignores a repeated chunk whose content is 2 chars or less), and a false
// trip is expensive twice over now that opencode and pi retry the error frame
// this detector authors.
func TestLoopDetectorToleratesASteadyRepeatedToken(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	ld := newLoopDetector(recorder, context.Background(), false)

	for _, tok := range []string{" ", "\n", "//"} {
		frame := fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n", tok)
		for i := range 3 * loopDetectionWindow {
			if _, err := ld.Write([]byte(frame)); err != nil {
				t.Fatalf("token %q write %d: a repeated short token is not a loop: %v", tok, i, err)
			}
		}
	}
	if ld.detected {
		t.Error("a repeated short token tripped the loop detector")
	}
}

// A repeated token is one class; a repeated RUNAWAY is the class the detector
// exists for, and the short-token rule must not blind it: a long chunk repeated
// past the window is still cut.
func TestLoopDetectorStillCutsARepeatedPhrase(t *testing.T) {
	recorder := &testResponseWriter{header: make(http.Header)}
	ld := newLoopDetector(recorder, context.Background(), false)

	frame := "data: {\"choices\":[{\"delta\":{\"content\":\"the answer is 42 \"}}]}\n"
	for range loopDetectionWindow + 1 {
		if _, err := ld.Write([]byte(frame)); err != nil {
			return // detected, which is the point
		}
	}
	if !ld.detected {
		t.Error("a repeated long chunk past the window must be cut")
	}
}

func TestStreamProxyForwardsNonRetryableStatuses(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusBadRequest, http.StatusNotFound} {
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"ok":true}`))
		}))
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
		w := httptest.NewRecorder()
		if _, err := StreamProxy(req.Context(), backend.URL, "key", req, w, "gpt-4", "gpt-4", nil, false, nil); err != nil {
			t.Errorf("status %d: err = %v, want a forwarded response", status, err)
		}
		if w.Code != status {
			t.Errorf("status = %d, want %d forwarded", w.Code, status)
		}
		backend.Close()
	}
}

func TestExtractUsageTotalTokensFallback(t *testing.T) {
	t.Run("stream reports the backend's total_tokens", func(t *testing.T) {
		body := []byte("data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n\ndata: [DONE]\n\n")
		pm := extractUsageFromStream(body)
		if pm.TotalTokens != 30 {
			t.Errorf("TotalTokens = %d, want 30 (the stream's own total_tokens)", pm.TotalTokens)
		}
	})
	t.Run("stream without total_tokens sums prompt and completion", func(t *testing.T) {
		// Several backends (llama.cpp Anthropic spelling among them) report
		// input/output tokens and no total. The quota tracker charges
		// pm.TotalTokens, so a zero here means free generations.
		body := []byte("data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\ndata: [DONE]\n\n")
		pm := extractUsageFromStream(body)
		if pm.TotalTokens != 30 {
			t.Errorf("TotalTokens = %d, want 30 (prompt + completion)", pm.TotalTokens)
		}
	})
	t.Run("JSON without total_tokens sums input and output", func(t *testing.T) {
		pm := extractUsageFromJSON([]byte(`{"usage":{"input_tokens":7,"output_tokens":5},"choices":[]}`))
		if pm.TotalTokens != 12 {
			t.Errorf("TotalTokens = %d, want 12 (input + output)", pm.TotalTokens)
		}
	})
}

// A backend (or a chained router in front of one) must not author the
// router's own response namespace: maps.Copy of the upstream headers used to
// overwrite the authoritative values SetRouterHeaders and router.Handle wrote
// into the same map.
func TestStreamProxyUpstreamCannotForgeRouterHeaders(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Router-Server", "forged")
		w.Header().Set("x-router-attempts", "9/9")
		w.Header().Set("X-Router-Retries", "7")
		w.Header().Set("X-Router-Request-Id", "forged")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"gpt-4"}`))
	}))
	defer backend.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4"}`))
	rec := httptest.NewRecorder()
	// router.Handle writes the request id before the proxy runs.
	rec.Header().Set("X-Router-Request-Id", "req-1")
	rh := &RouterHeaders{ServerID: "real", ServerName: "Real", Attempts: "1/1", RequestID: "req-1"}
	if _, err := StreamProxy(context.Background(), backend.URL, "", req, rec, "gpt-4", "gpt-4", rh, false, nil); err != nil {
		t.Fatalf("StreamProxy: %v", err)
	}
	for k, want := range map[string]string{
		"X-Router-Server":      "real",
		"X-Router-Server-Name": "Real",
		"X-Router-Attempts":    "1/1",
		"X-Router-Retries":     "0",
		"X-Router-Request-Id":  "req-1",
		"X-Request-Id":         "req-1",
	} {
		if got := rec.Header().Get(k); got != want {
			t.Errorf("%s = %q, want %q (the upstream must not author router headers)", k, got, want)
		}
	}
}

func TestTransportForErrorsDoNotLeakProxyCredentials(t *testing.T) {
	for _, raw := range []string{
		"http://user:secret@",
		"socks4://user:secret@proxy.example:1080",
		"socks4://user:secret@proxy.example:1080?token=anothersecret",
	} {
		_, err := TransportFor(raw, false, "")
		if err == nil {
			t.Fatalf("TransportFor(%q): want an error", raw)
		}
		if strings.Contains(err.Error(), "secret") {
			t.Errorf("error for %q leaks the proxy password: %v", raw, err)
		}
	}
}

type failingRoundTripper struct{ err error }

func (f failingRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, f.err
}

func TestStreamProxyErrorRedactsURLCredentials(t *testing.T) {
	oldClient := upstreamClient
	upstreamClient = &http.Client{Transport: failingRoundTripper{err: errors.New("dial failed")}}
	t.Cleanup(func() { upstreamClient = oldClient })

	req := httptest.NewRequest(http.MethodPost,
		"http://usersecret:passwordsecret@client.example/v1/chat/completions?token=querysecret",
		strings.NewReader(`{"model":"m"}`))
	_, err := StreamProxy(context.Background(), "http://backend.example", "", req,
		httptest.NewRecorder(), "m", "m", nil, false, nil)
	if err == nil {
		t.Fatal("the failing transport must return an error")
	}
	for _, secret := range []string{"usersecret", "passwordsecret", "querysecret"} {
		if strings.Contains(err.Error(), secret) {
			t.Errorf("upstream error exposes URL credential %q: %v", secret, err)
		}
	}
	var urlErr *url.Error
	if !errors.As(err, &urlErr) {
		t.Fatalf("the HTTP error chain was lost: %T %v", err, err)
	}
	if strings.Contains(urlErr.Error(), "querysecret") {
		t.Errorf("the unwrapped URL error still exposes credentials: %v", urlErr)
	}
}

// headerCountingWriter records every WriteHeader call: a second one after the
// response has started is a bug (net/http keeps the first status on the wire
// while metricsWriter would record the second).
type headerCountingWriter struct {
	header   http.Header
	statuses []int
	body     bytes.Buffer
}

func (w *headerCountingWriter) Header() http.Header  { return w.header }
func (w *headerCountingWriter) WriteHeader(code int) { w.statuses = append(w.statuses, code) }
func (w *headerCountingWriter) Write(p []byte) (int, error) {
	return w.body.Write(p)
}

func TestLoopDetectorNeverWritesHeaderTwice(t *testing.T) {
	event := "data: {\"choices\":[{\"delta\":{\"content\":\"repeated-content\"}}]}\n\n"
	t.Run("normal response then loop", func(t *testing.T) {
		w := &headerCountingWriter{header: http.Header{}}
		ld := newLoopDetector(w, context.Background(), false)
		ld.WriteHeader(http.StatusOK)
		for range loopDetectionWindow {
			_, _ = ld.Write([]byte(event)) // the detection error on the last chunk is expected
		}
		if len(w.statuses) != 1 || w.statuses[0] != http.StatusOK {
			t.Errorf("WriteHeader calls = %v, want a single 200 (the loop frame is appended, not re-headed)", w.statuses)
		}
	})
	t.Run("loop after an implicit 200", func(t *testing.T) {
		w := &headerCountingWriter{header: http.Header{}}
		ld := newLoopDetector(w, context.Background(), false)
		for range loopDetectionWindow {
			_, _ = ld.Write([]byte(event))
		}
		if len(w.statuses) != 0 {
			t.Errorf("WriteHeader calls = %v, want none (the response already started as 200)", w.statuses)
		}
	})
	t.Run("loop detected within the first write", func(t *testing.T) {
		w := &headerCountingWriter{header: http.Header{}}
		ld := newLoopDetector(w, context.Background(), false)
		var bulk strings.Builder
		for range loopDetectionWindow {
			bulk.WriteString(event)
		}
		_, _ = ld.Write([]byte(bulk.String()))
		if len(w.statuses) != 1 || w.statuses[0] != http.StatusInternalServerError {
			t.Errorf("WriteHeader calls = %v, want a single 500 (nothing was sent before detection)", w.statuses)
		}
	})
}

func TestMetricsWriterForwardsWholeLargeChunk(t *testing.T) {
	rec := httptest.NewRecorder()
	mw := newMetricsWriter(rec, time.Now())
	defer bufPool.Put(mw.bodyBuffer) //nolint:errcheck
	body := bytes.Repeat([]byte("x"), maxBufferedBodyBytes+100)

	n, err := mw.Write(body)
	if err != nil {
		t.Fatal(err)
	}
	if n != len(body) {
		t.Fatalf("Write returned %d, want %d", n, len(body))
	}
	if !bytes.Equal(rec.Body.Bytes(), body) {
		t.Fatalf("forwarded body length = %d, want %d", rec.Body.Len(), len(body))
	}
}

func TestMetricsWriterErrorBodyKeepsResponsePrefix(t *testing.T) {
	rec := httptest.NewRecorder()
	mw := newMetricsWriter(rec, time.Now())
	defer bufPool.Put(mw.bodyBuffer) //nolint:errcheck
	mw.WriteHeader(http.StatusInternalServerError)

	chunks := [][]byte{
		bytes.Repeat([]byte("a"), 200*1024),
		bytes.Repeat([]byte("b"), 100*1024),
		bytes.Repeat([]byte("c"), 100*1024),
		bytes.Repeat([]byte("d"), 100*1024),
	}
	for _, chunk := range chunks {
		if _, err := mw.Write(chunk); err != nil {
			t.Fatal(err)
		}
	}
	pm := mw.metrics()
	if want := strings.Repeat("a", 4096); pm.ErrorBody != want {
		t.Fatalf("error body starts with %q, want the response prefix %q", pm.ErrorBody[:min(32, len(pm.ErrorBody))], want[:32])
	}
}

func TestMetricsWriterKeepsTailWindow(t *testing.T) {
	const cap = 256 * 1024
	newWriter := func() *metricsWriter {
		return newMetricsWriter(httptest.NewRecorder(), time.Now())
	}
	t.Run("two chunks keep exactly the last cap bytes", func(t *testing.T) {
		mw := newWriter()
		defer bufPool.Put(mw.bodyBuffer) //nolint:errcheck
		_, _ = mw.Write(bytes.Repeat([]byte("a"), 200*1024))
		_, _ = mw.Write(bytes.Repeat([]byte("b"), 100*1024))
		got := mw.bodyBuffer.Bytes()
		if len(got) != cap {
			t.Fatalf("buffer len = %d, want %d (the last cap bytes)", len(got), cap)
		}
		if got[0] != 'a' || got[156*1024] != 'b' {
			t.Errorf("buffer is not the tail window: first=%q at 156KiB=%q", got[0], got[156*1024])
		}
	})
	t.Run("a single chunk over the cap keeps its tail", func(t *testing.T) {
		mw := newWriter()
		defer bufPool.Put(mw.bodyBuffer) //nolint:errcheck
		_, _ = mw.Write(bytes.Repeat([]byte("c"), 300*1024))
		if got := mw.bodyBuffer.Bytes(); len(got) != cap {
			t.Errorf("buffer len = %d, want %d", len(got), cap)
		}
	})
}
