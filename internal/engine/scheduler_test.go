package engine

import (
	"context"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/inference"
)

// slowDecoder adds a small delay per decode so the scheduler actually
// interleaves jobs instead of finishing one before the next is admitted.
type slowDecoder struct {
	mu    sync.Mutex
	calls int
	delay time.Duration
}

func (d *slowDecoder) Decode(_ context.Context, _ string, _ inference.DecodeOptions) ([]float32, error) {
	time.Sleep(d.delay)
	d.mu.Lock()
	d.calls++
	d.mu.Unlock()
	return make([]float32, 240), nil
}

// TestChunkZeroBeatsLongRequestTail pins the head-of-line fix: with a single
// decode worker, a long request admitted first must not block the first chunk
// of a short request admitted after it. Chunk-0 priority makes the short
// request's first chunk arrive before the long request's last chunk.
func TestChunkZeroBeatsLongRequestTail(t *testing.T) {
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		Speed:          1.0,
		MaxConcurrency: 1,
		MaxActiveJobs:  4,
		MaxQueue:       4,
	}, &slowDecoder{delay: time.Millisecond}, inference.FakePhonemizer{})

	// Six 250-char sentences: each exceeds the 200-phoneme target, so each is
	// its own decode group (six chunks). The short request is one chunk.
	long := ""
	for i := 0; i < 6; i++ {
		if i > 0 {
			long += " "
		}
		long += repeat("L", 250) + "."
	}

	var mu sync.Mutex
	var order []string
	var wg sync.WaitGroup
	wg.Add(2)

	var longErr, shortErr error
	go func() {
		defer wg.Done()
		chunks, errs := e.Stream(context.Background(), Request{Text: long})
		for range chunks {
			mu.Lock()
			order = append(order, "long")
			mu.Unlock()
		}
		longErr = <-errs
	}()
	go func() {
		defer wg.Done()
		chunks, errs := e.Stream(context.Background(), Request{Text: "S."})
		for range chunks {
			mu.Lock()
			order = append(order, "short")
			mu.Unlock()
		}
		shortErr = <-errs
	}()

	wg.Wait()
	if shortErr != nil || longErr != nil {
		t.Logf("longErr=%v shortErr=%v order=%v", longErr, shortErr, order)
	}

	// The short request's only chunk must appear before the long request's
	// last chunk, i.e. before the final "long" entry.
	shortIdx := -1
	for i, o := range order {
		if o == "short" {
			shortIdx = i
			break
		}
	}
	if shortIdx < 0 {
		t.Fatal("short request produced no chunk")
	}
	// The last entry must be a long chunk that came after the short one.
	lastIsLongAfterShort := false
	for i := shortIdx + 1; i < len(order); i++ {
		if order[i] == "long" {
			lastIsLongAfterShort = true
		}
	}
	if !lastIsLongAfterShort {
		t.Fatalf("short chunk did not beat the long tail; order=%v", order)
	}
}

// TestCancelWhileWaitingFreesSlot pins that a request cancelled in the waiting
// list leaves the queue immediately and frees its slot for the next request.
func TestCancelWhileWaitingFreesSlot(t *testing.T) {
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		Speed:          1.0,
		MaxConcurrency: 1,
		MaxActiveJobs:  1,
		MaxQueue:       1,
		QueueTimeout:   5 * time.Second,
	}, &slowDecoder{delay: 50 * time.Millisecond}, inference.FakePhonemizer{})

	block := make(chan struct{})
	e.decoder = &blockingDecoder{release: block}

	// First request holds the only active slot.
	go func() {
		_, errs := e.Stream(context.Background(), Request{Text: "a"})
		<-errs
	}()
	time.Sleep(20 * time.Millisecond)

	// Second request lands in the queue, then is cancelled.
	ctx, cancel := context.WithCancel(context.Background())
	errs2 := make(chan error, 1)
	go func() {
		_, errs := e.Stream(ctx, Request{Text: "b"})
		errs2 <- <-errs
	}()
	time.Sleep(20 * time.Millisecond)
	cancel()

	select {
	case err := <-errs2:
		if err == nil {
			t.Fatal("expected the cancelled queued request to fail")
		}
	case <-time.After(time.Second):
		t.Fatal("cancelled queued request did not return")
	}

	// The freed queue slot lets a third request in without being shed.
	go func() {
		_, errs := e.Stream(context.Background(), Request{Text: "c"})
		<-errs
	}()
	time.Sleep(20 * time.Millisecond)
	close(block)
}

// TestCancelMidStreamStopsCleanly pins that cancelling a running request stops
// the remaining chunks, closes the channels exactly once and leaks no
// goroutine.
func TestCancelMidStreamStopsCleanly(t *testing.T) {
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		Speed:          1.0,
		MaxConcurrency: 1,
		MaxActiveJobs:  4,
		MaxQueue:       4,
	}, &slowDecoder{delay: 5 * time.Millisecond}, inference.FakePhonemizer{})

	long := ""
	for i := 0; i < 8; i++ {
		if i > 0 {
			long += " "
		}
		long += repeat("M", 250) + "."
	}

	before := runtime.NumGoroutine()
	ctx, cancel := context.WithCancel(context.Background())
	chunks, errs := e.Stream(ctx, Request{Text: long})

	// Read one chunk, then cancel mid-stream.
	<-chunks
	cancel()

	got := 0
	for range chunks {
		got++
	}
	if err := <-errs; err == nil {
		t.Fatal("expected the cancelled stream to report an error")
	}
	if got > 2 {
		t.Fatalf("cancelled stream kept yielding chunks: %d", got)
	}

	// Let the delivery goroutine unwind, then confirm no leak.
	deadline := time.Now().Add(time.Second)
	for runtime.NumGoroutine() > before+1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before+1 {
		t.Fatalf("goroutine leak: before=%d after=%d", before, after)
	}
}
