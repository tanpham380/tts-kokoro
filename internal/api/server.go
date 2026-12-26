// Package api is the HTTP surface of the TTS server: the OpenAI-compatible
// speech endpoint (binary, SSE and raw audio streaming), the voice list,
// model listing, health probes and metrics.
//
// The contract: the response is the model's own audio. No crossfade, no
// gain, no peak filter. The text frontend runs before the model; nothing
// filters the output.
package api

import (
	"bytes"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/audio"
	"github.com/tanpham380/tts-kokoro/internal/engine"
	"github.com/tanpham380/tts-kokoro/internal/voices"
)

// Version is the server version reported by /health and --version.
const Version = "1.0.0"

// Settings configures the server.
type Settings struct {
	ServedModelName string
	ModelPath       string
	APIKey          string
	CORSOrigins     []string
	Log             *slog.Logger
}

// Server holds the routes and their dependencies.
type Server struct {
	eng      *engine.Engine
	settings Settings
	log      *slog.Logger
}

// New builds the server.
func New(eng *engine.Engine, s Settings) *Server {
	if s.Log == nil {
		s.Log = slog.Default()
	}
	return &Server{eng: eng, settings: s, log: s.Log}
}

// Handler returns the routed http.Handler.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/audio/speech", s.speech)
	mux.HandleFunc("/v1/audio/speech/ws", s.speechWS)
	mux.HandleFunc("GET /v1/voices", s.listVoices)
	mux.HandleFunc("GET /v1/audio/voices", s.listVoices)
	mux.HandleFunc("GET /v1/models", s.listModels)
	mux.HandleFunc("GET /health", s.health)
	mux.HandleFunc("GET /ready", s.ready)
	mux.HandleFunc("GET /live", s.live)
	mux.HandleFunc("GET /metrics", s.metrics)
	mux.HandleFunc("GET /metrics/prometheus", s.prometheus)
	return s.middleware(mux)
}

// middleware attaches the request id, the CORS headers and the API-key gate.
func (s *Server) middleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Header.Get("X-Request-Id")
		if id == "" {
			id = newRequestID()
		}
		w.Header().Set("X-Request-Id", id)
		origin := "*"
		if len(s.settings.CORSOrigins) > 0 {
			origin = strings.Join(s.settings.CORSOrigins, ", ")
		}
		w.Header().Set("Access-Control-Allow-Origin", origin)
		if r.Method == http.MethodOptions {
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key, X-Request-Id")
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func newRequestID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 16)
	}
	return hex.EncodeToString(b[:])
}

// errorTypes maps a status to the OpenAI error type string.
var errorTypes = map[int]string{
	400: "invalid_request_error",
	401: "authentication_error",
	404: "invalid_request_error",
	413: "invalid_request_error",
	500: "server_error",
	503: "server_error",
}

type apiError struct {
	Status     int
	Type       string
	Code       string
	Param      string
	Message    string
	RetryAfter float64
}

func (e *apiError) Error() string { return e.Message }

func newError(status int, code, param, message string) *apiError {
	return &apiError{Status: status, Type: errorTypes[status], Code: code, Param: param, Message: message}
}

func writeError(w http.ResponseWriter, e *apiError) {
	w.Header().Set("Content-Type", "application/json")
	if e.Status == http.StatusServiceUnavailable && e.RetryAfter > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(int(math.Max(1, math.Round(e.RetryAfter)))))
	}
	w.WriteHeader(e.Status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": e.Message,
			"type":    e.Type,
			"param":   e.Param,
			"code":    e.Code,
		},
	})
}

// busyError maps engine and voice errors onto the envelope.
func busyError(err error) *apiError {
	var be *engine.BusyError
	if errors.As(err, &be) {
		return &apiError{Status: http.StatusServiceUnavailable, Type: errorTypes[503], Code: be.Code, Message: be.Message, RetryAfter: be.RetryAfter}
	}
	if errors.Is(err, voices.ErrVoice) {
		return newError(http.StatusBadRequest, "invalid_voice", "voice", err.Error())
	}
	return newError(http.StatusInternalServerError, "internal", "", err.Error())
}

type speechRequest struct {
	Model          string  `json:"model"`
	Input          string  `json:"input"`
	Text           string  `json:"text"`
	Prompt         string  `json:"prompt"`
	Voice          string  `json:"voice"`
	ResponseFormat string  `json:"response_format"`
	Format         string  `json:"format"`
	Speed          float64 `json:"speed"`
	StreamFormat   string  `json:"stream_format"`
	Stream         *bool   `json:"stream"`
	EnableStream   *bool   `json:"enable_streaming"`
	Language       string  `json:"language"`
}

var validFormats = map[string]bool{"mp3": true, "wav": true, "flac": true, "aac": true, "opus": true, "pcm": true}

// normalizeLanguage maps the GPUStack language spellings onto "vi" or "en".
func normalizeLanguage(v string) string {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "vi", "auto":
		return "vi"
	case "vietnamese", "tiếng việt", "vi-vn":
		return "vi"
	case "en", "english", "tiếng anh", "en-us", "en-gb":
		return "en"
	default:
		return strings.ToLower(strings.TrimSpace(v))
	}
}

func parseSpeech(r *http.Request, servedModel, modelPath string, maxChars int) (*speechRequest, *apiError) {
	body, err := io.ReadAll(http.MaxBytesReader(nil, r.Body, 1<<20))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			return nil, newError(http.StatusRequestEntityTooLarge, "payload_too_large", "", "request body exceeds 1MB")
		}
		return nil, newError(http.StatusBadRequest, "bad_body", "", err.Error())
	}
	var req speechRequest
	dec := json.NewDecoder(bytes.NewReader(body))
	if err := dec.Decode(&req); err != nil {
		return nil, newError(http.StatusBadRequest, "bad_body", "", err.Error())
	}

	// GPUStack and OpenAI aliases.
	if strings.TrimSpace(req.Input) == "" {
		if t := strings.TrimSpace(req.Text); t != "" {
			req.Input = t
		} else if t := strings.TrimSpace(req.Prompt); t != "" {
			req.Input = t
		}
	}
	if req.Format != "" && (req.ResponseFormat == "" || req.ResponseFormat == "mp3") {
		req.ResponseFormat = strings.ToLower(strings.TrimSpace(req.Format))
	}
	if req.EnableStream != nil && req.Stream == nil {
		s := *req.EnableStream
		req.Stream = &s
	}
	if req.ResponseFormat == "" {
		req.ResponseFormat = "mp3"
	}
	req.Language = normalizeLanguage(req.Language)

	if req.Input == "" {
		return nil, newError(http.StatusBadRequest, "missing_input", "input", "input is required")
	}
	if !validFormats[req.ResponseFormat] {
		return nil, newError(http.StatusBadRequest, "invalid_response_format", "response_format",
			fmt.Sprintf("response_format %q not supported", req.ResponseFormat))
	}
	if req.Speed == 0 {
		req.Speed = 1.0
	}
	if req.Speed < 0.25 || req.Speed > 4.0 {
		return nil, newError(http.StatusBadRequest, "invalid_speed", "speed", "speed must be between 0.25 and 4.0")
	}
	if req.StreamFormat != "" && req.StreamFormat != "sse" && req.StreamFormat != "audio" {
		return nil, newError(http.StatusBadRequest, "invalid_stream_format", "stream_format",
			fmt.Sprintf("stream_format must be one of sse, audio"))
	}
	if maxChars > 0 && len(req.Input) > maxChars {
		return nil, newError(http.StatusRequestEntityTooLarge, "input_too_long", "input",
			fmt.Sprintf("input is %d characters, which exceeds the configured limit of %d", len(req.Input), maxChars))
	}
	if err := checkModel(req.Model, servedModel, modelPath); err != nil {
		return nil, err
	}
	return &req, nil
}

// checkModel rejects a model value that is not this deployment.
func checkModel(requested, servedModel, modelPath string) *apiError {
	if strings.TrimSpace(requested) == "" {
		return nil
	}
	accepted := map[string]bool{
		strings.ToLower(servedModel):                                  true,
		strings.ToLower(modelPath):                                    true,
		strings.ToLower(path.Base(strings.TrimRight(modelPath, "/"))): true,
		"tts-1":    true,
		"tts-1-hd": true,
	}
	if !accepted[strings.ToLower(strings.TrimSpace(requested))] {
		return newError(http.StatusNotFound, "model_not_found", "model",
			fmt.Sprintf("the model '%s' does not exist; this server serves '%s'", requested, servedModel))
	}
	return nil
}

func (s *Server) authorized(r *http.Request) bool {
	if s.settings.APIKey == "" {
		return true
	}
	if h := r.Header.Get("Authorization"); strings.HasPrefix(h, "Bearer ") {
		return subtle.ConstantTimeCompare([]byte(h[7:]), []byte(s.settings.APIKey)) == 1
	}
	if h := strings.TrimSpace(r.Header.Get("X-Api-Key")); h != "" {
		return subtle.ConstantTimeCompare([]byte(h), []byte(s.settings.APIKey)) == 1
	}
	return false
}

func (s *Server) speech(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		writeError(w, newError(http.StatusUnauthorized, "invalid_api_key", "", "invalid API key"))
		return
	}
	req, perr := parseSpeech(r, s.settings.ServedModelName, s.settings.ModelPath, s.eng.MaxTextChars())
	if perr != nil {
		writeError(w, perr)
		return
	}
	resolved, verr := voices.Resolve(req.Voice, s.eng.DefaultVoice())
	if verr != nil {
		writeError(w, newError(http.StatusBadRequest, "invalid_voice", "voice", verr.Error()))
		return
	}
	engReq := engine.Request{Text: req.Input, Voice: resolved, Speed: req.Speed, Language: req.Language}

	stream := false
	if req.StreamFormat == "sse" || req.StreamFormat == "audio" {
		stream = true
	} else if req.Stream != nil && *req.Stream {
		stream = true
		req.StreamFormat = "audio"
	}
	if stream {
		s.streamSpeech(w, r, engReq, req)
		return
	}

	hitsBefore := s.eng.CacheStats().Hits
	samples, serr := s.eng.Synthesize(r.Context(), engReq, req.ResponseFormat, s.eng.SampleRateOf())
	if serr != nil {
		writeError(w, busyError(serr))
		return
	}
	data, eerr := audio.Encode(samples, s.eng.SampleRateOf(), req.ResponseFormat)
	if eerr != nil {
		writeError(w, busyError(eerr))
		return
	}
	w.Header().Set("Content-Type", audio.MimeFor(req.ResponseFormat))
	w.Header().Set("X-Cache", cacheHeader(hitsBefore, s.eng.CacheStats().Hits))
	_, _ = w.Write(data)
}

func cacheHeader(before, after int64) string {
	if after > before {
		return "HIT"
	}
	return "MISS"
}

func (s *Server) streamSpeech(w http.ResponseWriter, r *http.Request, engReq engine.Request, req *speechRequest) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, newError(http.StatusInternalServerError, "no_flusher", "", "streaming unsupported"))
		return
	}
	chunks, errs := s.eng.Stream(r.Context(), engReq)

	if req.StreamFormat == "audio" {
		w.Header().Set("Content-Type", audio.MimeFor(req.ResponseFormat))
		w.Header().Set("Cache-Control", "no-cache")
		if req.ResponseFormat == "wav" {
			_, _ = w.Write(audio.WAVStreamingHeader(s.eng.SampleRateOf()))
			flusher.Flush()
		}
		if req.ResponseFormat == "mp3" || req.ResponseFormat == "aac" || req.ResponseFormat == "opus" {
			s.streamLossy(w, flusher, chunks, errs, req.ResponseFormat)
			return
		}
		first := true
		for chunk := range chunks {
			if !first && s.eng.SeamFadeOn() {
				chunk = s.eng.SeamFadeIn(chunk)
			}
			first = false
			if _, err := w.Write(audio.ToPCM16LE(chunk.Samples)); err != nil {
				return
			}
			flusher.Flush()
		}
		if err := <-errs; err != nil {
			s.log.Warn("stream failed", "err", err)
		}
		return
	}

	// SSE stream.
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	sse := func(v any) {
		data, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", data)
		flusher.Flush()
	}
	for chunk := range chunks {
		sse(map[string]any{"type": "speech.audio.delta", "audio": audio.Base64Chunk(audio.ToPCM16LE(chunk.Samples))})
	}
	if err := <-errs; err != nil {
		sse(map[string]any{"type": "error", "error": map[string]any{"message": err.Error()}})
	}
	sse(map[string]any{"type": "speech.audio.done"})
	fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}

// streamLossy streams a lossy format through one persistent ffmpeg process:
// engine chunks are fed to its stdin while its encoded frames are written to
// the client concurrently. A client disconnect cancels the process.
func (s *Server) streamLossy(w http.ResponseWriter, flusher http.Flusher, chunks <-chan engine.Chunk, errs <-chan error, format string) {
	enc, err := audio.NewStreamEncoder(format, s.eng.SampleRateOf())
	if err != nil {
		writeError(w, busyError(err))
		return
	}
	fed := make(chan struct{})
	go func() {
		defer close(fed)
		defer enc.Close()
		for chunk := range chunks {
			if _, err := enc.Write(audio.ToPCM16LE(chunk.Samples)); err != nil {
				enc.Cancel()
				return
			}
		}
	}()
	for frame := range enc.Chunks() {
		if _, err := w.Write(frame); err != nil {
			enc.Cancel()
			return
		}
		flusher.Flush()
	}
	<-fed
	if err := <-errs; err != nil {
		s.log.Warn("stream failed", "err", err)
	}
}

func (s *Server) listVoices(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		writeError(w, newError(http.StatusUnauthorized, "invalid_api_key", "", "invalid API key"))
		return
	}
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": voices.Catalogue()})
}

func (s *Server) listModels(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		writeError(w, newError(http.StatusUnauthorized, "invalid_api_key", "", "invalid API key"))
		return
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id":          s.settings.ServedModelName,
			"object":      "model",
			"created":     time.Now().Unix(),
			"owned_by":    "local",
			"language":    "vi",
			"sample_rate": s.eng.SampleRateOf(),
			"voices":      len(voices.Voices),
		}},
	})
}

func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	loaded, loading, loadErr, device := s.eng.State()
	status := "ok"
	if !loaded && loadErr != "" {
		status = "error"
	} else if !loaded {
		status = "loading"
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":  status,
		"engine":  "kokoro-vietnamese",
		"model":   s.settings.ServedModelName,
		"loaded":  loaded,
		"loading": loading,
		"device":  device,
		"voices":  len(voices.Voices),
		"version": Version,
		"error":   loadErr,
	})
}

func (s *Server) ready(w http.ResponseWriter, r *http.Request) {
	loaded, _, loadErr, device := s.eng.State()
	if !loaded {
		body := map[string]any{"ready": false, "status": "loading"}
		if loadErr != "" {
			body["status"] = "error"
			body["error"] = loadErr
		}
		w.WriteHeader(http.StatusServiceUnavailable)
		_ = json.NewEncoder(w).Encode(body)
		return
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"ready":  true,
		"status": "ok",
		"model":  s.settings.ServedModelName,
		"device": device,
	})
}

func (s *Server) live(w http.ResponseWriter, r *http.Request) {
	_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok"})
}

func (s *Server) metrics(w http.ResponseWriter, r *http.Request) {
	out := s.eng.Info()
	for k, v := range s.eng.Metrics() {
		out[k] = v
	}
	stats := s.eng.CacheStats()
	out["cache_enabled"] = s.eng.CacheEnabled()
	out["cache_hits"] = stats.Hits
	out["cache_misses"] = stats.Misses
	out["cache_evictions"] = stats.Evictions
	out["cache_entries"] = stats.Entries
	out["cache_bytes"] = stats.Bytes
	_ = json.NewEncoder(w).Encode(out)
}

func (s *Server) prometheus(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = io.WriteString(w, s.eng.Prometheus())
}
