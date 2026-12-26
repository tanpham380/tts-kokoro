package engine

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/inference"
)

func testEngine(t *testing.T) *Engine {
	t.Helper()
	return New(Settings{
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
	}, &inference.Fake{}, inference.FakePhonemizer{})
}

func TestGroupsFirstSentenceAloneThenBatches(t *testing.T) {
	e := testEngine(t)
	// Five short sentences: first alone, the rest grouped (all fit under 200).
	got := e.groups("a. b. c. d. e.")
	if len(got) != 2 {
		t.Fatalf("got %d groups: %v", len(got), got)
	}
	if got[0] != "a." {
		t.Errorf("first group = %q, want the first sentence alone", got[0])
	}
	if got[1] != "b. c. d. e." {
		t.Errorf("second group = %q", got[1])
	}
}

func TestGroupsRespectThePhonemeTarget(t *testing.T) {
	e := testEngine(t)
	// Sentences of 60 chars each: first alone, then groups of 3 (180 <= 200,
	// a 4th would make 240 > 200).
	sents := make([]string, 0)
	for i := 0; i < 10; i++ {
		sents = append(sents, repeat("x", 60))
	}
	text := ""
	for i, s := range sents {
		if i > 0 {
			text += " "
		}
		text += s + "."
	}
	got := e.groups(text)
	// First sentence alone, then three groups of three (9 sentences left).
	if len(got) != 4 {
		t.Fatalf("got %d groups: %v", len(got), got)
	}
	if len(got[1:]) != 3 {
		t.Fatalf("expected 3 grouped launches, got %d", len(got)-1)
	}
}

func repeat(s string, n int) string {
	out := make([]byte, 0, len(s)*n)
	for i := 0; i < n; i++ {
		out = append(out, s...)
	}
	return string(out)
}

func TestStreamYieldsChunksInOrder(t *testing.T) {
	e := testEngine(t)
	fake := &inference.Fake{Samples: 2400}
	e.decoder = fake
	chunks, errs := e.Stream(context.Background(), Request{Text: "xin chào. thế giới.", Voice: "mai_linh"})
	var total int
	for c := range chunks {
		total += len(c.Samples)
	}
	if err := <-errs; err != nil {
		t.Fatal(err)
	}
	// Two sentences: first alone + one group = two decodes.
	if len(fake.Calls) != 2 {
		t.Fatalf("decoder calls = %d, want 2", len(fake.Calls))
	}
	if total != 4800 {
		t.Fatalf("total samples = %d, want 4800", total)
	}
}

func TestSynthesizeCaches(t *testing.T) {
	e := testEngine(t)
	fake := &inference.Fake{Samples: 2400}
	e.decoder = fake
	req := Request{Text: "xin chào", Voice: "mai_linh", Speed: 1.0}
	if _, err := e.Synthesize(context.Background(), req, "wav", 24000); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Synthesize(context.Background(), req, "wav", 24000); err != nil {
		t.Fatal(err)
	}
	// The second call is a cache hit: one decode total.
	if len(fake.Calls) != 1 {
		t.Fatalf("decoder calls = %d, want 1 (cache hit)", len(fake.Calls))
	}
	stats := e.cache.Stats()
	if stats.Hits != 1 {
		t.Fatalf("cache hits = %d", stats.Hits)
	}
}

func TestBackpressureShedsWhenQueueFull(t *testing.T) {
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		MaxConcurrency: 1,
		MaxQueue:       1,
		QueueTimeout:   50 * time.Millisecond,
	}, &inference.Fake{}, inference.FakePhonemizer{})
	// Block the single slot.
	block := make(chan struct{})
	e.decoder = &blockingDecoder{release: block}
	done := make(chan error, 1)
	go func() {
		_, errs := e.Stream(context.Background(), Request{Text: "a"})
		done <- <-errs
	}()
	time.Sleep(20 * time.Millisecond)
	// One more fits in the queue; the next exceeds it. The second request
	// must still be waiting when the third arrives, so it runs in its own
	// goroutine and we give it a moment to enter the queue.
	go func() {
		_, errs := e.Stream(context.Background(), Request{Text: "b"})
		<-errs
	}()
	time.Sleep(20 * time.Millisecond)
	_, errs2 := e.Stream(context.Background(), Request{Text: "c"})
	select {
	case err := <-errs2:
		if err == nil {
			t.Fatal("expected a busy error")
		}
	case <-time.After(100 * time.Millisecond):
		t.Fatal("expected the third request to fail fast")
	}
	close(block)
	<-done
}

type blockingDecoder struct{ release chan struct{} }

func (b *blockingDecoder) Decode(_ context.Context, _ string, _ inference.DecodeOptions) ([]float32, error) {
	<-b.release
	return make([]float32, 2400), nil
}

func TestSplitSentences(t *testing.T) {
	got := SplitSentences("Xin chào. Thế giới! Bạn có khỏe?")
	if len(got) != 3 {
		t.Fatalf("got %v", got)
	}
	if got[0] != "Xin chào." {
		t.Errorf("got %q", got[0])
	}
}

// TestFitSplitsOverLimitAtClauseBreaks pins the ported _fit_phonemes: a group
// over the decoder limit is split at clause breaks, not rejected.
func TestFitSplitsOverLimitAtClauseBreaks(t *testing.T) {
	e := testEngine(t)
	// One sentence of 600 chars with commas every 100 chars: over the 510
	// limit, so fit must cut it into pieces under it.
	parts := make([]string, 0, 6)
	for i := 0; i < 6; i++ {
		parts = append(parts, repeat("y", 100))
	}
	chunk := ""
	for i, p := range parts {
		if i > 0 {
			chunk += ", "
		}
		chunk += p
	}
	got := e.fit(chunk, 0)
	if len(got) < 2 {
		t.Fatalf("fit returned %d pieces for a 600-char chunk", len(got))
	}
	for _, piece := range got {
		if len(piece.text) > MaxPhonemes {
			t.Errorf("piece of %d chars still over the limit", len(piece.text))
		}
	}
	// The stream must decode every piece instead of failing.
	fake := &inference.Fake{Samples: 2400}
	e.decoder = fake
	chunks, errs := e.Stream(context.Background(), Request{Text: chunk})
	n := 0
	for range chunks {
		n++
	}
	if err := <-errs; err != nil {
		t.Fatalf("stream failed: %v", err)
	}
	if n != len(got) {
		t.Fatalf("decoded %d chunks, want %d", n, len(got))
	}
}

// TestDrainingRefusesNewWork pins the shutdown gate: after BeginShutdown a
// new request fails with server_shutting_down.
func TestDrainingRefusesNewWork(t *testing.T) {
	e := testEngine(t)
	e.BeginShutdown()
	_, errs := e.Stream(context.Background(), Request{Text: "xin chào"})
	err := <-errs
	if err == nil {
		t.Fatal("expected a busy error while draining")
	}
	var be *BusyError
	if !errors.As(err, &be) || be.Code != "server_shutting_down" {
		t.Fatalf("got %v (%T)", err, err)
	}
}
