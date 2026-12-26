package inference

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeBatchRunner records the shape of every graph call and charges a fixed
// launch cost plus a per-row cost, the shape of GPU work: the launch dominates
// and the rows are cheap. It implements both SessionRunner and
// BatchSessionRunner, like the real onnx session does.
type fakeBatchRunner struct {
	capacity int
	launch   time.Duration
	perRow   time.Duration

	graphMu sync.Mutex // the graph runs one call at a time, like a GPU session
	mu      sync.Mutex
	calls   [][]int // padded width of each row, per graph call
	n       atomic.Int64
	rows    atomic.Int64
}

func (f *fakeBatchRunner) BatchSize() int { return f.capacity }

func (f *fakeBatchRunner) Run(inputIDs []int64, refS []float32, speed float32) ([]float32, error) {
	out, err := f.RunBatch([][]int64{inputIDs}, [][]float32{refS}, []float32{speed})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

func (f *fakeBatchRunner) RunBatch(ids [][]int64, refS [][]float32, speeds []float32) ([][]float32, error) {
	f.n.Add(1)
	f.rows.Add(int64(len(ids)))
	widths := make([]int, len(ids))
	for i, row := range ids {
		widths[i] = len(row)
	}
	f.mu.Lock()
	f.calls = append(f.calls, widths)
	f.mu.Unlock()
	f.graphMu.Lock()
	defer f.graphMu.Unlock()
	time.Sleep(f.launch + f.perRow*time.Duration(len(ids)))
	// Mirror the real session: every row comes back trimmed of the padding
	// the bucket introduced.
	out := make([][]float32, len(ids))
	for i := range out {
		out[i] = make([]float32, 10)
	}
	return out, nil
}

func (f *fakeBatchRunner) callCount() int { return int(f.n.Load()) }

// batchTestBackend builds a backend around runner: a five-rune vocab and one
// voice with four style rows.
func batchTestBackend(runner SessionRunner) *ONNXBackend {
	vocab := map[rune]int64{}
	for i, r := range "aeiou" {
		vocab[r] = int64(i + 1)
	}
	pack := make([]float32, 4*StyleDim)
	return NewONNXBackend(vocab, map[string][]float32{"v": pack}, map[string]int{"v": 4}, runner)
}

func TestBatchBucket(t *testing.T) {
	cases := []struct{ n, want int }{
		{1, 0}, {128, 0}, {129, 1}, {256, 1}, {257, 2}, {384, 2}, {385, 3}, {512, 3}, {600, 3},
	}
	for _, c := range cases {
		if got := batchBucket(c.n); got != c.want {
			t.Errorf("batchBucket(%d) = %d, want %d", c.n, got, c.want)
		}
	}
}

// TestBatchDecoderGroups runs eight concurrent decodes through maxSize 4 and
// checks the group shape: every call carries at most four rows, all rows of
// one call share one padded width, and all eight rows come back.
func TestBatchDecoderGroups(t *testing.T) {
	runner := &fakeBatchRunner{capacity: 64, launch: time.Millisecond, perRow: 0}
	dec := NewBatchDecoder(batchTestBackend(runner), runner, 4)
	defer dec.Close()

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, err := dec.Decode(context.Background(), strings.Repeat("a", 100), DecodeOptions{Voice: "v", Speed: 1})
			if err == nil && len(out) != 10 {
				err = fmt.Errorf("row has %d samples, want 10", len(out))
			}
			errs <- err
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	if got := runner.rows.Load(); got != 8 {
		t.Fatalf("runner saw %d rows, want 8", got)
	}
	if runner.callCount() < 2 {
		t.Fatalf("8 rows through maxSize 4 made %d calls, want at least 2", runner.callCount())
	}
	runner.mu.Lock()
	defer runner.mu.Unlock()
	for i, call := range runner.calls {
		if len(call) > 4 {
			t.Errorf("call %d carries %d rows, want at most 4", i, len(call))
		}
		for _, w := range call {
			if w != 128 { // 100 phonemes + BOS/EOS = 102, padded to the 128 bucket
				t.Errorf("call %d row width %d, want the 128 bucket bound", i, w)
			}
		}
	}
}

// TestBatchDecoderAutoFallback checks a graph whose capacity is 1 forces the
// single-row path even when the config asks for more.
func TestBatchDecoderAutoFallback(t *testing.T) {
	runner := &fakeBatchRunner{capacity: 1, launch: 0, perRow: 0}
	dec := NewBatchDecoder(batchTestBackend(runner), runner, 8)
	defer dec.Close()
	if dec.maxSize != 1 {
		t.Fatalf("maxSize = %d, want 1 after auto-fallback", dec.maxSize)
	}
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := dec.Decode(context.Background(), "aaa", DecodeOptions{Voice: "v"}); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if runner.callCount() != 4 {
		t.Errorf("4 decodes made %d calls, want 4 (one row each)", runner.callCount())
	}
	runner.mu.Lock()
	defer runner.mu.Unlock()
	for i, call := range runner.calls {
		if len(call) != 1 {
			t.Errorf("call %d carries %d rows, want 1", i, len(call))
		}
	}
}

// TestBatchDecoderCancel checks a cancelled wait returns the context error
// while the group still finishes for whoever is left.
func TestBatchDecoderCancel(t *testing.T) {
	runner := &fakeBatchRunner{capacity: 64, launch: 300 * time.Millisecond, perRow: 0}
	dec := NewBatchDecoder(batchTestBackend(runner), runner, 4)
	defer dec.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := dec.Decode(ctx, "aaa", DecodeOptions{Voice: "v"}); err != context.DeadlineExceeded {
		t.Fatalf("cancel error = %v, want context.DeadlineExceeded", err)
	}
}

// TestBatchDecoderCloseDrains checks Close lets queued requests finish instead
// of dropping them.
func TestBatchDecoderCloseDrains(t *testing.T) {
	runner := &fakeBatchRunner{capacity: 64, launch: 50 * time.Millisecond, perRow: 0}
	dec := NewBatchDecoder(batchTestBackend(runner), runner, 4)
	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := dec.Decode(context.Background(), "aaa", DecodeOptions{Voice: "v"}); err != nil {
				t.Error(err)
			}
		}()
	}
	// Wait until the loop has taken the first request, then close: the other
	// two are queued and must survive the drain.
	deadline := time.Now().Add(2 * time.Second)
	for runner.callCount() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	dec.Close()
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("queued requests did not finish after Close")
	}
	if runner.rows.Load() != 3 {
		t.Errorf("runner saw %d rows, want 3", runner.rows.Load())
	}
}

// BenchmarkBatchDecoder compares the batch layer at maxSize 1, 4 and 8 under
// 32 concurrent decodes. The fake runner charges 5ms per graph launch plus
// 0.5ms per row, so wall time tracks the number of launches: 32, 8 and 4.
func BenchmarkBatchDecoder(b *testing.B) {
	const workers = 32
	for _, maxSize := range []int{1, 4, 8} {
		b.Run(fmt.Sprintf("max%d", maxSize), func(b *testing.B) {
			runner := &fakeBatchRunner{capacity: 64, launch: 5 * time.Millisecond, perRow: time.Millisecond / 2}
			dec := NewBatchDecoder(batchTestBackend(runner), runner, maxSize)
			defer dec.Close()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				before := runner.n.Load()
				var wg sync.WaitGroup
				for w := 0; w < workers; w++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						if _, err := dec.Decode(context.Background(), strings.Repeat("a", 100), DecodeOptions{Voice: "v", Speed: 1}); err != nil {
							b.Error(err)
						}
					}()
				}
				wg.Wait()
				b.ReportMetric(float64(runner.n.Load()-before), "launches")
			}
		})
	}
}
