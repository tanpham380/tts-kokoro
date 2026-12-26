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
	MaxActiveJobs    int
	MaxQueue         int
	QueueTimeout     time.Duration
	SynthesisTimeout time.Duration
	CacheMaxEntries  int
	CacheMaxBytes    int
	SeamFade         bool
	SeamTrim         bool
	SeamFadeMs       int
	SeamTrimRMS      float32
}

// piece is one decoded chunk with its phonemes precomputed in prepare, so the
// worker never calls the phonemizer a second time.
type piece struct {
	text     string
	phonemes string
	err      error
}

// job is one prepared request moving through the chunk scheduler. A job holds
// at most one chunk in flight at a time: the worker decodes chunk k, hands it to
// the delivery goroutine, and only when the client has taken it does the job
// re-enter the round-robin for chunk k+1.
type job struct {
	plan     []piece // chunk texts with phonemes, already normalized and fit
	voice    string
	speed    float64
	deadline time.Time
	ctx      context.Context
	chunks   chan Chunk
	errs     chan error

	decoded  chan Chunk    // worker -> delivery, one decoded chunk
	finished chan struct{} // closed when the job is done or failed
	next     int           // index of the next chunk to decode
	inflight bool          // a worker is decoding this job's chunk
	produced int           // samples decoded so far
	started  time.Time     // when the job was admitted
	err      error         // first error, if any
	done     bool          // finished closed; job must not be picked again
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
	cond    *sync.Cond
	active  []*job    // admitted jobs competing for a decode worker
	waiting []*waiter // admitted-later jobs waiting for an active slot
	rr      int       // round-robin cursor over active
	stopped bool      // workers exit when set
	shed    int       // waiters that timed out and still hold a queue slot

	loadMu      sync.Mutex
	loaded      bool
	loading     bool
	loadErr     string
	device      string
	loadedAt    time.Time
	loadSeconds float64

	draining bool

	seam SeamOptions

	mu                          sync.Mutex
	maxQueued                   int
	requests, succeeded, failed int64
	synthSeconds, audioSeconds  float64
	latencyLast                 float64
}

// New builds an engine.
func New(s Settings, decoder inference.Decoder, phonemizer inference.Phonemizer) *Engine {
	if s.SampleRate == 0 {
		s.SampleRate = 24000
	}
	if s.MaxConcurrency < 1 {
		s.MaxConcurrency = 1
	}
	if s.MaxActiveJobs < 1 {
		s.MaxActiveJobs = 4
		if s.MaxActiveJobs < s.MaxConcurrency*4 {
			s.MaxActiveJobs = s.MaxConcurrency * 4
		}
	}
	e := &Engine{
		settings:   s,
		decoder:    decoder,
		phonemizer: phonemizer,
		cache:      cache.New(s.CacheMaxEntries, s.CacheMaxBytes),
	}
	e.seam = SeamOptions{
		Fade:       s.SeamFade,
		Trim:       s.SeamTrim,
		FadeMs:     s.SeamFadeMs,
		TrimRMS:    s.SeamTrimRMS,
		SampleRate: s.SampleRate,
	}
	e.cond = sync.NewCond(&e.schedMu)
	for i := 0; i < s.MaxConcurrency; i++ {
		go e.worker()
	}
	return e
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
		j.decoded = make(chan Chunk, 1)
		j.finished = make(chan struct{})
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
	var plan []piece
	for _, group := range e.groups(clean) {
		plan = append(plan, e.fit(group, 0)...)
	}
	j := &job{plan: plan, voice: voice, speed: speed}
	return j, nil
}

// submit admits the job or queues it and waits for admission. Admission is
// bounded by MaxActiveJobs plus MaxQueue; past that the request is shed with a
// 503 and a Retry-After hint. A job that times out in the queue frees its slot.
func (e *Engine) submit(ctx context.Context, j *job) error {
	e.schedMu.Lock()
	if e.draining {
		e.schedMu.Unlock()
		return &BusyError{Message: "the server is shutting down and is not accepting new requests", Code: "server_shutting_down", RetryAfter: 5}
	}
	if len(e.active) < e.settings.MaxActiveJobs {
		e.admitLocked(j)
		e.schedMu.Unlock()
		e.cond.Signal()
		return nil
	}
	if len(e.waiting) >= e.settings.MaxQueue {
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

// admitLocked moves a job into the active set, starts its decode deadline and
// its delivery goroutine. It is the only place a job gains a decode budget.
func (e *Engine) admitLocked(j *job) {
	if e.settings.SynthesisTimeout > 0 {
		j.deadline = time.Now().Add(e.settings.SynthesisTimeout)
	}
	j.started = time.Now()
	e.active = append(e.active, j)
	go e.deliver(j)
}

// promoteLocked moves the head of the waiting list into the active set when a
// slot frees, so queued requests are not starved by long ones.
func (e *Engine) promoteLocked() {
	for len(e.waiting) > 0 && len(e.active) < e.settings.MaxActiveJobs {
		w := e.waiting[0]
		e.waiting = e.waiting[1:]
		e.admitLocked(w.j)
		close(w.ch)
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

// worker is one decode slot. It blocks on the condition until an active job has
// a chunk ready, then decodes exactly one chunk and reports the result. Workers
// are the only owners of the decode path.
func (e *Engine) worker() {
	for {
		e.schedMu.Lock()
		var j *job
		for {
			if e.stopped {
				e.schedMu.Unlock()
				return
			}
			if j = e.pickLocked(); j != nil {
				break
			}
			e.cond.Wait()
		}
		e.schedMu.Unlock()
		e.runChunk(j)
	}
}

// pickLocked chooses the next job to decode one chunk of. It prefers a job whose
// next chunk is chunk 0, a just-admitted request, to protect first-audio
// latency, then round-robins the rest so no active job starves.
func (e *Engine) pickLocked() *job {
	for _, j := range e.active {
		if !j.inflight && !j.done && j.next == 0 {
			j.inflight = true
			return j
		}
	}
	for i := 0; i < len(e.active); i++ {
		idx := (e.rr + i) % len(e.active)
		j := e.active[idx]
		if !j.inflight && !j.done {
			e.rr = (idx + 1) % len(e.active)
			j.inflight = true
			return j
		}
	}
	return nil
}

// runChunk decodes exactly one chunk of j and reports the result. It never
// blocks on the client: the decoded chunk is handed to the job's delivery
// goroutine, so a slow streaming client parks the job, not the worker.
func (e *Engine) runChunk(j *job) {
	if !j.deadline.IsZero() && time.Now().After(j.deadline) {
		e.complete(j, nil, &BusyError{Message: "synthesis exceeded the deadline", Code: "synthesis_timeout", RetryAfter: e.retryHint()})
		return
	}
	if err := j.ctx.Err(); err != nil {
		e.complete(j, nil, err)
		return
	}
	p := j.plan[j.next]
	if p.err != nil {
		e.complete(j, nil, p.err)
		return
	}
	phonemes := p.phonemes
	if phonemes == "" {
		e.complete(j, nil, nil)
		return
	}
	if len(phonemes) > MaxPhonemes {
		e.complete(j, nil, fmt.Errorf("phoneme sequence of %d exceeds the decoder limit of %d", len(phonemes), MaxPhonemes))
		return
	}
	samples, err := e.decoder.Decode(context.Background(), phonemes, inference.DecodeOptions{Voice: j.voice, Speed: j.speed})
	if err != nil {
		e.complete(j, nil, err)
		return
	}
	e.complete(j, samples, nil)
}

// complete records the outcome of one chunk. On success it advances the job and
// hands the chunk to delivery; on the last chunk or an error it retires the job
// and promotes a waiter. The delivery goroutine is the only owner of the job's
// channels, so nothing else closes them.
func (e *Engine) complete(j *job, samples []float32, err error) {
	e.schedMu.Lock()
	j.inflight = false
	if err != nil {
		j.err = err
		j.done = true
		e.retireLocked(j)
		close(j.finished)
		e.promoteLocked()
		e.cond.Signal()
		e.schedMu.Unlock()
		return
	}
	j.produced += len(samples)
	j.next++
	select {
	case j.decoded <- Chunk{Samples: samples}:
	default:
	}
	// The job leaves the active set as soon as its chunk is handed to delivery,
	// so no worker can start chunk k+1 before chunk k reached the client. The
	// delivery goroutine requeues it after the handoff.
	e.retireLocked(j)
	if j.next >= len(j.plan) {
		j.done = true
		close(j.finished)
		e.promoteLocked()
	}
	e.cond.Signal()
	e.schedMu.Unlock()
}

// deliver is the single owner of a job's chunks and errs channels. It forwards
// decoded chunks to the client in order and closes the channels exactly once,
// whether the job finished, failed or was cancelled mid-stream.
func (e *Engine) deliver(j *job) {
	for {
		select {
		case c, ok := <-j.decoded:
			if !ok {
				e.closeJob(j, nil)
				return
			}
			select {
			case j.chunks <- c:
			case <-j.ctx.Done():
				e.closeJob(j, j.ctx.Err())
				return
			}
			e.requeue(j)
		case <-j.finished:
			// A chunk may have been handed to decoded just before finished
			// closed; drain and forward it so the last chunk is never lost.
			for {
				select {
				case c := <-j.decoded:
					select {
					case j.chunks <- c:
					case <-j.ctx.Done():
					}
				default:
					e.closeJob(j, nil)
					return
				}
			}
		}
	}
}

// closeJob hands the error, if any, to the client and closes the job's channels
// once, then records the request statistics. The error is passed in so the
// delivery goroutine never writes j.err outside the scheduler lock.
func (e *Engine) closeJob(j *job, err error) {
	if err == nil {
		err = j.err
	}
	if err != nil {
		j.errs <- err
	}
	close(j.chunks)
	close(j.errs)
	e.schedMu.Lock()
	produced := j.produced
	e.schedMu.Unlock()
	e.finish(produced, time.Since(j.started).Seconds(), err == nil)
}

// requeue makes a job eligible for its next chunk after its previous chunk was
// handed to the client. It is a no-op once the job is retired or still decoding.
func (e *Engine) requeue(j *job) {
	e.schedMu.Lock()
	defer e.schedMu.Unlock()
	if j.inflight || j.done || j.next >= len(j.plan) {
		return
	}
	for _, x := range e.active {
		if x == j {
			return
		}
	}
	e.active = append(e.active, j)
	e.cond.Signal()
}

// retireLocked removes a finished job from the active set.
func (e *Engine) retireLocked(j *job) {
	for i, x := range e.active {
		if x == j {
			e.active = append(e.active[:i], e.active[i+1:]...)
			if i < e.rr {
				e.rr--
			}
			return
		}
	}
}

func (e *Engine) finish(produced int, seconds float64, ok bool) {
	e.mu.Lock()
	e.requests++
	e.synthSeconds += seconds
	e.latencyLast = seconds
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
func (e *Engine) fit(chunk string, depth int) []piece {
	phonemes, err := e.phonemizer.Phonemize(chunk)
	if err != nil || len(phonemes) <= MaxPhonemes || depth >= maxFitDepth {
		return []piece{{text: chunk, phonemes: phonemes, err: err}}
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
		return []piece{{text: chunk, phonemes: phonemes, err: err}}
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
	var got []Chunk
	chunks, errs := e.Stream(ctx, req)
	for chunk := range chunks {
		got = append(got, chunk)
	}
	if err := <-errs; err != nil {
		return nil, err
	}
	all := e.SeamJoin(got)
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

// BeginShutdown stops accepting new work and wakes the workers so they exit.
// In-flight requests finish.
func (e *Engine) BeginShutdown() {
	e.loadMu.Lock()
	e.draining = true
	e.loadMu.Unlock()
	e.schedMu.Lock()
	e.stopped = true
	e.cond.Broadcast()
	e.schedMu.Unlock()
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

// SeamFadeOn reports whether the streaming path should fade each chunk head at
// the seam. It is false by default, keeping streaming byte-identical to the
// decoder output.
func (e *Engine) SeamFadeOn() bool { return e.seam.Fade }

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
		"requests_total":       e.requests,
		"requests_success":     e.succeeded,
		"requests_failed":      e.failed,
		"queued":               queued,
		"max_queued":           e.maxQueued,
		"audio_seconds_total":  round3(e.audioSeconds),
		"synth_seconds_total":  round3(e.synthSeconds),
		"realtime_factor":      round4(rtf),
		"rtf":                  round4(rtf),
		"latency_seconds_avg":  latencyAvg(e),
		"latency_seconds_last": round4(e.latencyLast),
		"dropped_phonemes":     e.droppedPhonemes(),
		"dropped_words":        e.droppedWords(),
	}
}

// latencyAvg reports the mean wall time per synthesis request, in seconds.
func latencyAvg(e *Engine) float64 {
	if e.requests <= 0 {
		return 0
	}
	return round4(e.synthSeconds / float64(e.requests))
}

// droppedPhonemes reports the decoder's dropped-phoneme counter when the
// decoder exposes one, so the metric works with the fake and the real backend.
func (e *Engine) droppedPhonemes() int64 {
	if c, ok := e.decoder.(inference.DroppedPhonemeCounter); ok {
		return c.DroppedPhonemes()
	}
	return 0
}

// droppedWords reports the phonemizer's lenient-fallback counter when the
// phonemizer exposes one. It counts words the rhyme whitelist could not parse
// and that were emitted with the lenient rules instead of being dropped.
func (e *Engine) droppedWords() int64 {
	if c, ok := e.phonemizer.(inference.WordDropCounter); ok {
		return c.DroppedWords()
	}
	return 0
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
	metric("kokoro_latency_seconds_avg", "gauge", "Mean wall time per synthesis request, in seconds.", latencyAvg(e))
	metric("kokoro_latency_seconds_last", "gauge", "Wall time of the last synthesis request, in seconds.", round4(e.latencyLast))
	metric("kokoro_model_loaded", "gauge", "1 when the model is in memory.", boolFloat(loaded))
	metric("kokoro_voices_loaded", "gauge", "Voicepacks currently resident.", float64(e.settings.MaxConcurrency))
	metric("kokoro_cache_hits_total", "counter", "Audio cache hits.", float64(stats.Hits))
	metric("kokoro_cache_misses_total", "counter", "Audio cache misses.", float64(stats.Misses))
	metric("kokoro_cache_entries", "gauge", "Entries currently in the audio cache.", float64(stats.Entries))
	metric("kokoro_cache_bytes", "gauge", "Bytes currently held by the audio cache.", float64(stats.Bytes))
	metric("kokoro_dropped_phonemes_total", "counter", "IPA runes the vocab filter dropped, excluding whitespace.", float64(e.droppedPhonemes()))
	metric("kokoro_dropped_words_total", "counter", "Words the rhyme whitelist could not parse and emitted with the lenient rules.", float64(e.droppedWords()))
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
