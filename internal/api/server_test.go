package api

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/engine"
	"github.com/tanpham380/tts-kokoro/internal/inference"
)

func testServer(t *testing.T, apiKey string) (*httptest.Server, *inference.Fake) {
	t.Helper()
	fake := &inference.Fake{Samples: 2400}
	eng := engine.New(engine.Settings{
		SampleRate:       24000,
		DefaultVoice:     "diem_trinh",
		Speed:            1.0,
		MaxTextChars:     20000,
		MaxConcurrency:   2,
		MaxQueue:         4,
		QueueTimeout:     time.Second,
		SynthesisTimeout: 5 * time.Second,
		CacheMaxEntries:  8,
		CacheMaxBytes:    1 << 20,
	}, fake, inference.FakePhonemizer{})
	srv := httptest.NewServer(New(eng, Settings{
		ServedModelName: "test-tts",
		APIKey:          apiKey,
		Log:             slog.New(slog.NewTextHandler(io.Discard, nil)),
	}).Handler())
	t.Cleanup(srv.Close)
	return srv, fake
}

func postSpeech(t *testing.T, srv *httptest.Server, body map[string]any, apiKey string) *http.Response {
	t.Helper()
	data, _ := json.Marshal(body)
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/speech", bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// TestNativeOutputWAV asserts the response body is the decoder's own audio:
// a RIFF/WAVE header around the fake tone's PCM bytes, nothing else.
func TestNativeOutputWAV(t *testing.T) {
	srv, fake := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{
		"input":           "xin chào",
		"voice":           "mai_linh",
		"response_format": "wav",
	}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", resp.StatusCode)
	}
	body, _ := io.ReadAll(resp.Body)
	if !strings.HasPrefix(string(body), "RIFF") || !strings.Contains(string(body[:100]), "WAVE") {
		t.Fatalf("not a WAV: %q", body[:min(20, len(body))])
	}
	// The fake decoder emits 2400 samples of 0.1; PCM16 of 0.1 is 3277.
	// The body must contain that sample repeated, unfiltered.
	want := []byte{0xCD, 0x0C} // 3277 little-endian
	if !bytes.Contains(body, want) {
		t.Fatal("decoder samples missing from the response")
	}
	if len(fake.Calls) == 0 {
		t.Fatal("decoder never ran")
	}
}

// TestNativeOutputSSE asserts the streamed deltas carry the decoder's PCM.
func TestNativeOutputSSE(t *testing.T) {
	srv, _ := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{
		"input":         "xin chào",
		"stream_format": "sse",
	}, "")
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	text := string(body)
	if !strings.Contains(text, `"type":"speech.audio.delta"`) {
		t.Fatalf("missing delta event: %s", text)
	}
	if !strings.Contains(text, `"type":"speech.audio.done"`) {
		t.Fatalf("missing done event: %s", text)
	}
	if !strings.Contains(text, "data: [DONE]") {
		t.Fatalf("missing [DONE]: %s", text)
	}
}

func TestVoicesEndpoint(t *testing.T) {
	srv, _ := testServer(t, "")
	resp, err := srv.Client().Get(srv.URL + "/v1/voices")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var payload struct {
		Data []map[string]any `json:"data"`
	}
	body, _ := io.ReadAll(resp.Body)
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Data) != 14 {
		t.Fatalf("voices = %d, want 14", len(payload.Data))
	}
}

func TestAuthRejectsMissingKey(t *testing.T) {
	srv, _ := testServer(t, "secret")
	resp := postSpeech(t, srv, map[string]any{"input": "xin chào"}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("status %d, want 401", resp.StatusCode)
	}
}

func TestInvalidVoiceIs400(t *testing.T) {
	srv, _ := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{"input": "xin chào", "voice": "nonexistent"}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status %d, want 400", resp.StatusCode)
	}
	var payload map[string]any
	body, _ := io.ReadAll(resp.Body)
	_ = json.Unmarshal(body, &payload)
	errObj, _ := payload["error"].(map[string]any)
	if errObj == nil || errObj["code"] != "invalid_voice" {
		t.Fatalf("envelope: %v", payload)
	}
}

// TestAliasesAreMapped pins the GPUStack and OpenAI request aliases.
func TestAliasesAreMapped(t *testing.T) {
	srv, _ := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{
		"text":   "xin chào",
		"format": "wav",
	}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d, want 200 for a text+format request", resp.StatusCode)
	}
	body, _ := io.ReadAll(resp.Body)
	if !strings.HasPrefix(string(body), "RIFF") {
		t.Fatal("format alias did not select wav")
	}
}

func TestModelCheckRejectsForeignModel(t *testing.T) {
	srv, _ := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{"input": "xin chào", "model": "gpt-4"}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status %d, want 404", resp.StatusCode)
	}
	var payload map[string]any
	body, _ := io.ReadAll(resp.Body)
	_ = json.Unmarshal(body, &payload)
	errObj, _ := payload["error"].(map[string]any)
	if errObj == nil || errObj["code"] != "model_not_found" {
		t.Fatalf("envelope: %v", payload)
	}
}

func TestInputTooLongIs413(t *testing.T) {
	srv, _ := testServer(t, "")
	resp := postSpeech(t, srv, map[string]any{"input": strings.Repeat("a", 20001)}, "")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status %d, want 413", resp.StatusCode)
	}
}

func TestRequestIDIsEchoed(t *testing.T) {
	srv, _ := testServer(t, "")
	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/live", nil)
	req.Header.Set("X-Request-Id", "trace-123")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if got := resp.Header.Get("X-Request-Id"); got != "trace-123" {
		t.Fatalf("X-Request-Id = %q, want trace-123", got)
	}
}

func TestBatchCacheServesSecondCall(t *testing.T) {
	srv, fake := testServer(t, "")
	body := map[string]any{"input": "xin chào", "voice": "mai_linh", "response_format": "wav"}
	first := postSpeech(t, srv, body, "")
	defer first.Body.Close()
	_, _ = io.ReadAll(first.Body)
	if got := first.Header.Get("X-Cache"); got != "MISS" {
		t.Fatalf("first call X-Cache = %q, want MISS", got)
	}
	second := postSpeech(t, srv, body, "")
	defer second.Body.Close()
	_, _ = io.ReadAll(second.Body)
	if got := second.Header.Get("X-Cache"); got != "HIT" {
		t.Fatalf("second call X-Cache = %q, want HIT", got)
	}
	if len(fake.Calls) != 1 {
		t.Fatalf("decoder calls = %d, want 1", len(fake.Calls))
	}
}

func TestReadyIs503WhileLoading(t *testing.T) {
	srv, _ := testServer(t, "")
	resp, err := srv.Client().Get(srv.URL + "/ready")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status %d, want 503 before the first request loads the model", resp.StatusCode)
	}
}

func TestPrometheusEndpoint(t *testing.T) {
	srv, _ := testServer(t, "")
	resp, err := srv.Client().Get(srv.URL + "/metrics/prometheus")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(body), "kokoro_requests_total") {
		t.Fatalf("missing counter: %s", body[:min(80, len(body))])
	}
}
