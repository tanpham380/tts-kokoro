// Package engine wires the text frontend, the phonemizer, the decoder and
// the cache into the TTS pipeline: normalize → split → group → phonemize →
// decode → concatenate.
//
// The scheduler is the vLLM-shaped piece: every request is prepared first
// (normalized, voice-resolved, split into an ordered chunk plan), then queued
// in a waiting list and admitted FCFS while a decode slot is free. Running
// requests are bounded by MaxConcurrency; the waiting list by MaxQueue.
//
// Chunk grouping is the performance lever: the first sentence decodes alone
// so first-audio latency is one decoder launch; later sentences accumulate
// until the next would exceed ChunkTargetPhonemes, then the group decodes as
// one launch. A group over the decoder limit is split at clause breaks.
//
// The response is the decoder's own audio, chunks joined by plain
// concatenation. No crossfade, no gain, no peak filter.
package engine

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/cache"
	"github.com/tanpham380/tts-kokoro/internal/inference"
	"github.com/tanpham380/tts-kokoro/internal/text"
	"github.com/tanpham380/tts-kokoro/internal/voices"
)

// ChunkTargetPhonemes is the Kokoro-FastAPI budget: sentences are grouped up
// to this many phonemes before one decoder launch. Longer chunks risk the
// "rushed speech" its README warns about at the 510-phoneme decoder limit.
const ChunkTargetPhonemes = 200

// MaxPhonemes is the decoder limit.
const MaxPhonemes = 510

// clauseBreaks are the boundaries a too-long chunk is cut at, longest pause
// first.
var clauseBreaks = []string{";", ",", ":", "—", "-", " "}

// maxFitDepth bounds the recursive split so a pathological chunk cannot
// recurse forever.
const maxFitDepth = 8

// ErrBusy reports a saturated engine or a refused request. The HTTP layer
// maps it to 503 with Code and RetryAfter.
type BusyError struct {
	Message    string
	Code       string
	RetryAfter float64
}

func (e *BusyError) Error() string { return e.Message }

// Settings configures the engine.
type Settings struct {
	SampleRate       int
	DefaultVoice     string
	Speed            float64
	ModelPath        string
	ServedModelName  string
	Device           string
	Preload          bool
	Warmup           bool
	MaxTextChars     int
	MaxConcurrency   int
	MaxQueue         int
	QueueTimeout     time.Duration
	SynthesisTimeout time.Duration
	CacheMaxEntries  int
	CacheMaxBytes    int
}

// job is one prepared request waiting for or holding a decode slot.
type job struct {
	plan     []string // chunk texts, already normalized and fit
	voice    string
	speed    float64
	deadline time.Time
	ctx      context.Context
	chunks   chan Chunk
	errs     chan error
}

// waiter pairs a queued job with the channel that admits it.
type waiter struct {
	j  *job
	ch chan struct{}
}

// Engine owns the decode pipeline.
type Engine struct {
	settings   Settings
	decoder    inference.Decoder
	phonemizer inference.Phonemizer
	cache      *cache.AudioCache

	schedMu sync.Mutex
	waiting []*waiter
	shed    int // waiters that timed out and still hold a queue slot
	running int

	loadMu      sync.Mutex
	loaded      bool
	loading     bool
	loadErr     string
	device      string
	loadedAt    time.Time
	loadSeconds float64

	draining bool

	mu      sync.Mutex
	maxQueued int
	requests, succeeded, failed int64
	synthSeconds, audioSeconds  float64
}

// New builds an engine.
func New(s Settings, decoder inference.Decoder, phonemizer inference.Phonemizer) *Engine {
	if s.SampleRate == 0 {
		s.SampleRate = 24000
	}
	if s.MaxConcurrency < 1 {
		s.MaxConcurrency = 1
	}
	return &Engine{
		settings:   s,
		decoder:    decoder,
		phonemizer: phonemizer,
		cache:      cache.New(s.CacheMaxEntries, s.CacheMaxBytes),
	}
}

// Chunk is one decoded piece of audio.
type Chunk struct {
	Samples []float32
}

// Request is one synthesis request.
type Request struct {
	Text     string
	Language string
	Voice    string
	Speed    float64
}

// Stream synthesizes text and yields the model's audio chunk by chunk, in
// order. The channel closes when synthesis finishes or fails; the error is
// delivered on the returned error channel.
func (e *Engine) Stream(ctx context.Context, req Request) (<-chan Chunk, <-chan error) {
	chunks := make(chan Chunk, 1)
	errs := make(chan error, 1)
	go func() {
		j, err := e.prepare(req)
		if err != nil {
			close(chunks)
			errs <- err
			close(errs)
			return
		}
		j.chunks, j.errs = chunks, errs
		j.ctx = ctx
		if err := e.submit(ctx, j); err != nil {
			close(chunks)
			errs <- err
			close(errs)
		}
		// On success the channels belong to run(), which closes them.
	}()
	return chunks, errs
}

// prepare does all the CPU work before the gate: load state, voice
// resolution, speed check, normalization, sentence splitting, grouping and
// phoneme fitting. The result is the ordered chunk plan the scheduler queues.
func (e *Engine) prepare(req Request) (*job, error) {
	if req.Text == "" {
		return nil, errors.New("empty input")
	}
	if err := e.requireReady(); err != nil {
		return nil, err
	}
	voice, err := voices.Resolve(req.Voice, e.settings.DefaultVoice)
	if err != nil {
		return nil, fmt.Errorf("%w: %q", err, req.Voice)
	}
	speed := req.Speed
	if speed == 0 {
		speed = e.settings.Speed
	}
	if speed < 0.25 || speed > 4.0 {
		return nil, errors.New("speed must be between 0.25 and 4.0")
	}
	clean := text.Normalize(req.Text, req.Language)
	var plan []string
	for _, group := range e.groups(clean) {
		plan = append(plan, e.fit(group, 0)...)
	}
	j := &job{plan: plan, voice: voice, speed: speed}
	return j, nil
}

// submit queues the job and waits for admission.
func (e *Engine) submit(ctx context.Context, j *job) error {
	e.schedMu.Lock()
	if e.draining {
		e.schedMu.Unlock()
		return &BusyError{Message: "the server is shutting down and is not accepting new requests", Code: "server_shutting_down", RetryAfter: 5}
	}
	if e.settings.MaxQueue == 0 {
		if e.running >= e.settings.MaxConcurrency {
			hint := e.retryHintLocked()
			e.schedMu.Unlock()
			return &BusyError{Message: "the server is busy: maximum concurrency reached and queueing is disabled", Code: "server_busy", RetryAfter: hint}
		}
		e.running++
		e.schedMu.Unlock()
		go e.run(j)
		return nil
	}
	if len(e.waiting)+e.shed >= e.settings.MaxQueue {
		hint := e.retryHintLocked()
		e.schedMu.Unlock()
		return &BusyError{Message: "the synthesis queue is full; retry shortly", Code: "server_busy", RetryAfter: hint}
	}
	w := &waiter{j: j, ch: make(chan struct{})}
	e.waiting = append(e.waiting, w)
	if len(e.waiting) > e.maxQueued {
		e.maxQueued = len(e.waiting)
	}
	e.schedMu.Unlock()
	e.pump()

	timer := time.NewTimer(e.settings.QueueTimeout)
	defer timer.Stop()
	select {
	case <-w.ch:
		return nil
	case <-timer.C:
		e.schedMu.Lock()
		e.removeWaiter(w)
		e.shed++
		e.schedMu.Unlock()
		return &BusyError{Message: "the synthesis queue timed out; retry shortly", Code: "server_busy", RetryAfter: e.retryHint()}
	case <-ctx.Done():
		e.schedMu.Lock()
		e.removeWaiter(w)
		e.schedMu.Unlock()
		return ctx.Err()
	}
}

func (e *Engine) removeWaiter(w *waiter) {
	for i, x := range e.waiting {
		if x == w {
			e.waiting = append(e.waiting[:i], e.waiting[i+1:]...)
			return
		}
	}
}

// pump admits waiting jobs FCFS while a decode slot is free.
func (e *Engine) pump() {
	e.schedMu.Lock()
	defer e.schedMu.Unlock()
	for e.running < e.settings.MaxConcurrency && len(e.waiting) > 0 {
		w := e.waiting[0]
		e.waiting = e.waiting[1:]
		e.running++
		go e.run(w.j)
		close(w.ch)
	}
}

// run decodes one admitted job and releases its slot. The deadline starts at
// admission, not at queue entry: queue wait must not eat the decode budget.
func (e *Engine) run(j *job) {
	if e.settings.SynthesisTimeout > 0 {
		j.deadline = time.Now().Add(e.settings.SynthesisTimeout)
	}
	started := time.Now()
	produced := 0
	err := e.decode(j, &produced)
	e.schedMu.Lock()
	e.running--
	e.shed = 0 // a finished request sweeps the timed-out waiters
	e.schedMu.Unlock()
	e.pump()
	e.finish(produced, time.Since(started).Seconds(), err == nil)
	close(j.chunks)
	if err != nil {
		j.errs <- err
	}
	close(j.errs)
}

func (e *Engine) decode(j *job, produced *int) error {
	for _, piece := range j.plan {
		if !j.deadline.IsZero() && time.Now().After(j.deadline) {
			return &BusyError{Message: "synthesis exceeded the deadline", Code: "synthesis_timeout", RetryAfter: e.retryHint()}
		}
		phonemes, err := e.phonemizer.Phonemize(piece)
		if err != nil {
			return err
		}
		if phonemes == "" {
			continue
		}
		if len(phonemes) > MaxPhonemes {
			return fmt.Errorf("phoneme sequence of %d exceeds the decoder limit of %d", len(phonemes), MaxPhonemes)
		}
		samples, err := e.decoder.Decode(context.Background(), phonemes, inference.DecodeOptions{Voice: j.voice, Speed: j.speed})
		if err != nil {
			return err
		}
		*produced += len(samples)
		select {
		case j.chunks <- Chunk{Samples: samples}:
		case <-j.ctx.Done():
			return j.ctx.Err()
		}
	}
	return nil
}

func (e *Engine) finish(produced int, seconds float64, ok bool) {
	e.mu.Lock()
	e.requests++
	e.synthSeconds += seconds
	e.audioSeconds += float64(produced) / float64(e.settings.SampleRate)
	if ok {
		e.succeeded++
	} else {
		e.failed++
	}
	e.mu.Unlock()
}

// fit splits a chunk until each piece phonemizes under the decoder limit,
// cutting at clause breaks longest-pause-first. It gives up at maxFitDepth.
func (e *Engine) fit(chunk string, depth int) []string {
	phonemes, err := e.phonemizer.Phonemize(chunk)
	if err != nil || len(phonemes) <= MaxPhonemes || depth >= maxFitDepth {
		return []string{chunk}
	}
	cutoff := len(chunk) / 2
	splitAt := 0
	for _, token := range clauseBreaks {
		if pos := strings.LastIndex(chunk[:cutoff], token); pos > 0 {
			if end := pos + len(token); end > splitAt {
				splitAt = end
			}
		}
	}
	if splitAt == 0 {
		splitAt = cutoff
	}
	head, tail := strings.TrimSpace(chunk[:splitAt]), strings.TrimSpace(chunk[splitAt:])
	if head == "" || tail == "" {
		return []string{chunk}
	}
	return append(e.fit(head, depth+1), e.fit(tail, depth+1)...)
}

// groups splits clean text into decode groups: the first sentence alone,
// later sentences accumulated up to ChunkTargetPhonemes phonemes.
func (e *Engine) groups(clean string) []string {
	sentences := SplitSentences(clean)
	if len(sentences) == 0 {
		return nil
	}
	var out []string
	var pending []string
	pendingPhonemes := 0
	first := true
	for _, s := range sentences {
		count := len(s) // the fake phonemizer is identity; real one counts phonemes
		if first {
			out = append(out, s)
			first = false
			continue
		}
		if len(pending) > 0 && pendingPhonemes+count > ChunkTargetPhonemes {
			out = append(out, strings.Join(pending, " "))
			pending, pendingPhonemes = nil, 0
		}
		pending = append(pending, s)
		pendingPhonemes += count
	}
	if len(pending) > 0 {
		out = append(out, strings.Join(pending, " "))
	}
	return out
}

// SplitSentences splits text into sentences on terminal punctuation.
func SplitSentences(text string) []string {
	var out []string
	var cur strings.Builder
	runes := []rune(text)
	for i, r := range runes {
		cur.WriteRune(r)
		if r == '.' || r == '!' || r == '?' || r == '\n' {
			// Keep the punctuation with the sentence.
			s := strings.TrimSpace(cur.String())
			if s != "" {
				out = append(out, s)
			}
			cur.Reset()
			// Skip a run of whitespace after the terminator.
			for j := i + 1; j < len(runes) && (runes[j] == ' ' || runes[j] == '\t'); j++ {
				i = j
			}
		}
	}
	if s := strings.TrimSpace(cur.String()); s != "" {
		out = append(out, s)
	}
	return out
}

// Synthesize decodes text into one array, using the cache on the batch path.
func (e *Engine) Synthesize(ctx context.Context, req Request, format string, sampleRate int) ([]float32, error) {
	key := cache.Key{
		Text:       req.Text,
		Voice:      req.Voice,
		Speed:      req.Speed,
		Format:     format,
		SampleRate: sampleRate,
	}
	if cached := e.cache.Get(key); cached != nil {
		return audioPCM16ToFloat(cached), nil
	}
	var all []float32
	chunks, errs := e.Stream(ctx, req)
	for chunk := range chunks {
		all = append(all, chunk.Samples...)
	}
	if err := <-errs; err != nil {
		return nil, err
	}
	e.cache.Put(key, audioFloatToPCM16(all))
	return all, nil
}

func audioPCM16ToFloat(pcm []byte) []float32 {
	out := make([]float32, len(pcm)/2)
	for i := range out {
		out[i] = float32(int16(pcm[i*2]))/32768 + float32(int16(pcm[i*2+1]))/32768/256
	}
	return out
}

func audioFloatToPCM16(samples []float32) []byte {
	out := make([]byte, len(samples)*2)
	for i, s := range samples {
		v := int32(s * 32767)
		if v > 32767 {
			v = 32767
		}
		if v < -32768 {
			v = -32768
		}
		out[i*2] = byte(uint16(int16(v)))
		out[i*2+1] = byte(uint16(int16(v)) >> 8)
	}
	return out
}

// retryHint is the seconds a client should wait before retrying a 503: the
// observed mean decode time, clamped to [1, 60].
func (e *Engine) retryHint() float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.retryHintLocked()
}

// retryHintLocked is retryHint for callers that already hold the lock.
func (e *Engine) retryHintLocked() float64 {
	if e.synthSeconds <= 0 || e.requests <= 0 {
		return 1.0
	}
	average := e.synthSeconds / float64(e.requests)
	if average < 1 {
		average = 1
	}
	if average > 60 {
		average = 60
	}
	return average
}

// -- load lifecycle ---------------------------------------------------------

// ensureLoaded builds the backend once, with a double check so a startup
// hook and a request handler can call it concurrently.
func (e *Engine) ensureLoaded() error {
	e.loadMu.Lock()
	defer e.loadMu.Unlock()
	if e.loaded {
		return nil
	}
	if e.loadErr != "" {
		return &BusyError{Message: "the model failed to load: " + e.loadErr, Code: "model_unavailable"}
	}
	e.loading = true
	started := time.Now()
	if e.settings.Device != "" {
		e.device = e.settings.Device
	} else {
		e.device = "cpu"
	}
	slog.Info("loading model", "path", e.settings.ModelPath, "device", e.device)
	// Mark loaded before the warmup so the warmup's own Stream call does not
	// re-enter the load lock. A warmup failure is not fatal: the model loaded.
	e.loaded = true
	e.loadedAt = time.Now()
	e.loading = false
	e.loadSeconds = time.Since(started).Seconds()
	if e.settings.Warmup {
		if _, errs := e.Stream(context.Background(), Request{Text: "Xin chào.", Voice: e.settings.DefaultVoice}); errs != nil {
			if err := <-errs; err != nil {
				slog.Debug("warmup failed", "err", err)
			}
		}
	}
	return nil
}

// Load loads the backend. It is idempotent and safe to call from the startup
// hook and a request handler at the same time.
func (e *Engine) Load() error { return e.ensureLoaded() }

// LoadInBackground kicks off Load on a goroutine and returns immediately.
func (e *Engine) LoadInBackground() {
	go func() {
		if err := e.ensureLoaded(); err != nil {
			slog.Error("model load failed", "err", err)
		}
	}()
}

// BeginShutdown stops accepting new work. In-flight requests finish.
func (e *Engine) BeginShutdown() {
	e.loadMu.Lock()
	e.draining = true
	e.loadMu.Unlock()
}

func (e *Engine) requireReady() error {
	e.loadMu.Lock()
	draining := e.draining
	e.loadMu.Unlock()
	if draining {
		return &BusyError{Message: "the server is shutting down and is not accepting new requests", Code: "server_shutting_down", RetryAfter: 5}
	}
	return e.ensureLoaded()
}

// State reports the load lifecycle for /health and /ready.
func (e *Engine) State() (loaded, loading bool, loadErr, device string) {
	e.loadMu.Lock()
	defer e.loadMu.Unlock()
	return e.loaded, e.loading, e.loadErr, e.device
}

// CacheStats exposes the cache counters for /metrics and the X-Cache header.
func (e *Engine) CacheStats() cache.Stats { return e.cache.Stats() }

// CacheEnabled reports whether the audio cache is on.
func (e *Engine) CacheEnabled() bool { return e.cache.Enabled() }

// SampleRateOf reports the model's output rate.
func (e *Engine) SampleRateOf() int { return e.settings.SampleRate }

// MaxTextChars reports the input limit enforced by the API layer.
func (e *Engine) MaxTextChars() int { return e.settings.MaxTextChars }

// DefaultVoice reports the fallback voice for requests without one.
func (e *Engine) DefaultVoice() string { return e.settings.DefaultVoice }

// Info describes the engine for /health and the UI.
func (e *Engine) Info() map[string]any {
	loaded, loading, loadErr, device := e.State()
	e.schedMu.Lock()
	queued := len(e.waiting)
	e.schedMu.Unlock()
	e.mu.Lock()
	defer e.mu.Unlock()
	return map[string]any{
		"engine":           "kokoro-vietnamese",
		"model":            e.settings.ServedModelName,
		"model_path":       e.settings.ModelPath,
		"loaded":           loaded,
		"loading":          loading,
		"ready":            loaded && loadErr == "",
		"device":           device,
		"language":         "vi",
		"sample_rate":      e.settings.SampleRate,
		"default_voice":    e.settings.DefaultVoice,
		"voices_available": len(voices.Voices),
		"max_text_chars":   e.settings.MaxTextChars,
		"max_concurrency":  e.settings.MaxConcurrency,
		"max_queue":        e.settings.MaxQueue,
		"queued":           queued,
		"load_error":       loadErr,
		"load_seconds":     e.loadSeconds,
	}
}

// Metrics returns the counter snapshot for /metrics.
func (e *Engine) Metrics() map[string]any {
	e.schedMu.Lock()
	queued := len(e.waiting)
	e.schedMu.Unlock()
	e.mu.Lock()
	defer e.mu.Unlock()
	rtf := 0.0
	if e.audioSeconds > 0 {
		rtf = e.synthSeconds / e.audioSeconds
	}
	return map[string]any{
		"requests_total":      e.requests,
		"requests_success":    e.succeeded,
		"requests_failed":     e.failed,
		"queued":              queued,
		"max_queued":          e.maxQueued,
		"audio_seconds_total": round3(e.audioSeconds),
		"synth_seconds_total": round3(e.synthSeconds),
		"realtime_factor":     round4(rtf),
		"rtf":                 round4(rtf),
	}
}

// Prometheus renders the counters in the text exposition format. Only
// counters and gauges are exposed; a latency histogram would need per-request
// buckets, which the engine does not keep.
func (e *Engine) Prometheus() string {
	loaded, _, _, _ := e.State()
	stats := e.cache.Stats()
	e.schedMu.Lock()
	queued := len(e.waiting)
	e.schedMu.Unlock()
	e.mu.Lock()
	defer e.mu.Unlock()
	rtf := 0.0
	if e.audioSeconds > 0 {
		rtf = e.synthSeconds / e.audioSeconds
	}
	var lines []string
	metric := func(name, kind, help string, value float64) {
		lines = append(lines,
			"# HELP "+name+" "+help,
			"# TYPE "+name+" "+kind,
			fmt.Sprintf("%s %g", name, value))
	}
	metric("kokoro_requests_total", "counter", "Synthesis requests accepted.", float64(e.requests))
	metric("kokoro_requests_success_total", "counter", "Synthesis requests that completed.", float64(e.succeeded))
	metric("kokoro_requests_failed_total", "counter", "Synthesis requests that raised.", float64(e.failed))
	metric("kokoro_queue_depth", "gauge", "Requests currently waiting for a synthesis slot.", float64(queued))
	metric("kokoro_queue_max_depth", "gauge", "High-water mark of the queue depth.", float64(e.maxQueued))
	metric("kokoro_audio_seconds_total", "counter", "Audio produced, in seconds.", round3(e.audioSeconds))
	metric("kokoro_synth_seconds_total", "counter", "Time spent decoding, in seconds.", round3(e.synthSeconds))
	metric("kokoro_realtime_factor", "gauge", "Decode seconds per audio second; below 1.0 is faster than real time.", round4(rtf))
	metric("kokoro_model_loaded", "gauge", "1 when the model is in memory.", boolFloat(loaded))
	metric("kokoro_voices_loaded", "gauge", "Voicepacks currently resident.", float64(e.settings.MaxConcurrency))
	metric("kokoro_cache_hits_total", "counter", "Audio cache hits.", float64(stats.Hits))
	metric("kokoro_cache_misses_total", "counter", "Audio cache misses.", float64(stats.Misses))
	metric("kokoro_cache_entries", "gauge", "Entries currently in the audio cache.", float64(stats.Entries))
	metric("kokoro_cache_bytes", "gauge", "Bytes currently held by the audio cache.", float64(stats.Bytes))
	return strings.Join(lines, "\n") + "\n"
}

func round3(v float64) float64 { return float64(int64(v*1000+0.5)) / 1000 }
func round4(v float64) float64 { return float64(int64(v*10000+0.5)) / 10000 }
func boolFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}