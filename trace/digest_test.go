package trace

import "testing"

func TestDigestOpenAIStream(t *testing.T) {
	raw := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"lo\",\"reasoning_content\":\"thinking\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "Hello thinking" {
		t.Errorf("text = %q, want the deltas joined (content then reasoning)", d.Text)
	}
	if d.FinishReason != "stop" {
		t.Errorf("finish_reason = %q, want stop", d.FinishReason)
	}
	if d.Events["data"] != 3 {
		t.Errorf("events = %v, want data:3 (the [DONE] sentinel is not a frame)", d.Events)
	}
}

func TestDigestAnthropicStream(t *testing.T) {
	raw := []byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":2}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "Hi hm" {
		t.Errorf("text = %q, want body and reasoning separated by a space", d.Text)
	}
	if d.FinishReason != "max_tokens" {
		t.Errorf("finish_reason = %q, want max_tokens", d.FinishReason)
	}
	if d.Events["content_block_delta"] != 2 || d.Events["message_stop"] != 1 {
		t.Errorf("events = %v, want content_block_delta:2 message_stop:1", d.Events)
	}
}

func TestDigestResponsesStream(t *testing.T) {
	raw := []byte("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Once\"}\n\n" +
		"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\" upon\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "Once upon" {
		t.Errorf("text = %q, want \"Once upon\"", d.Text)
	}
	if d.FinishReason != "completed" {
		t.Errorf("finish_reason = %q, want completed", d.FinishReason)
	}
}

// A generation that hit a limit closes the Responses stream with
// `response.incomplete` instead (llama.cpp added it: `max_output_tokens`,
// `context_limit`, `indentation_limit`, `time_limit`), and the answer is intact —
// only the closing frame changed. Reading just `response.completed` left the
// trace's finish-reason cell empty exactly on the streams an operator opens a
// trace for, and the reason inside `incomplete_details` is the useful half.
func TestDigestResponsesIncompleteStream(t *testing.T) {
	raw := []byte("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Half a\"}\n\n" +
		"event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"," +
		"\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "Half a" {
		t.Errorf("text = %q, want the answer the stream did produce", d.Text)
	}
	if d.FinishReason != "max_output_tokens" {
		t.Errorf("finish_reason = %q, want the incomplete reason", d.FinishReason)
	}
	if d.Events["response.incomplete"] != 1 {
		t.Errorf("events = %v, want response.incomplete counted", d.Events)
	}
}

func TestDigestAudioStream(t *testing.T) {
	raw := []byte("event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"delta\":\"AAAA\"}\n\n" +
		"event: transcript.text.delta\ndata: {\"type\":\"transcript.text.delta\",\"delta\":\"hi\"}\n\n" +
		"event: transcript.text.done\ndata: {\"type\":\"transcript.text.done\"}\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "hi" {
		t.Errorf("text = %q, want the transcript only", d.Text)
	}
	if d.AudioDeltas != 1 {
		t.Errorf("audio_deltas = %d, want 1 (base64 PCM counted, never stored)", d.AudioDeltas)
	}
}

// audio.cpp's streaming ASR emits `transcript.text.partial` next to its deltas:
// a WHOLE-TEXT SNAPSHOT, so appending it would duplicate the transcript. It
// belongs in the event histogram and nowhere else.
func TestDigestAudioStreamIgnoresPartialSnapshots(t *testing.T) {
	raw := []byte("event: transcript.text.delta\ndata: {\"type\":\"transcript.text.delta\",\"delta\":\"hi\"}\n\n" +
		"event: transcript.text.partial\ndata: {\"type\":\"transcript.text.partial\",\"text\":\"hi the\"}\n\n" +
		"event: transcript.text.done\ndata: {\"type\":\"transcript.text.done\",\"text\":\"hi there\"}\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "hi" {
		t.Errorf("text = %q, want only the deltas (a snapshot is not an append)", d.Text)
	}
	if d.Events["transcript.text.partial"] != 1 {
		t.Errorf("events = %v, want the partial frame counted", d.Events)
	}
}

// A batch has no deltas: /v1/batches/transcriptions is always SSE and answers
// with one WHOLE transcript per file, so the transcripts are the content the
// digest exists to show. They join with a space, the join the answer and the
// reasoning channels already use.
func TestDigestAudioBatchStream(t *testing.T) {
	raw := []byte("data: {\"type\":\"batch.transcription.result\",\"index\":0,\"filename\":\"a.wav\",\"text\":\"privet\"}\n\n" +
		"data: {\"type\":\"batch.transcription.result\",\"index\":1,\"filename\":\"b.wav\",\"text\":\"poka\"}\n\n" +
		"data: {\"type\":\"batch.transcription.done\",\"result_count\":2,\"timing\":{\"wall_ms\":900,\"audio_duration_ms\":6400,\"rtf\":0.14}}\n\n" +
		"data: [DONE]\n\n")
	d := DigestResponse(raw, "text/event-stream")
	if d.Text != "privet poka" {
		t.Errorf("text = %q, want both transcripts", d.Text)
	}
	if d.Events["batch.transcription.result"] != 2 || d.Events["batch.transcription.done"] != 1 {
		t.Errorf("events = %v, want both batch frames counted", d.Events)
	}
}

func TestDigestJSON(t *testing.T) {
	d := DigestResponse([]byte(`{"choices":[{"message":{"content":"Hi there"},"finish_reason":"stop"}]}`), "application/json")
	if d.Text != "Hi there" || d.FinishReason != "stop" {
		t.Errorf("digest = %+v, want the message content and finish_reason", d)
	}
	if d.Events != nil {
		t.Errorf("events = %v, want none for a JSON response", d.Events)
	}

	d = DigestResponse([]byte(`{"role":"assistant","stop_reason":"end_turn","content":[{"type":"text","text":"A "},{"type":"text","text":"B"}]}`), "application/json")
	if d.Text != "A B" || d.FinishReason != "end_turn" {
		t.Errorf("digest = %+v, want Anthropic content blocks joined", d)
	}
}

func TestDigestBinary(t *testing.T) {
	d := DigestResponse([]byte{0x52, 0x49, 0x46, 0x46}, "audio/wav")
	if d.Text != "" || d.Events != nil {
		t.Errorf("digest = %+v, want nothing parsed out of a binary body", d)
	}
}

func TestDigestUnparseableFramesIgnored(t *testing.T) {
	d := DigestResponse([]byte("data: not json\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"), "text/event-stream")
	if d.Text != "ok" {
		t.Errorf("text = %q, want the frame that did parse", d.Text)
	}
}
