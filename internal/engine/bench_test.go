package engine

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/inference"
)

// latencyDecoder simulates model latency: each decode sleeps delay, so the
// scheduler's queueing and interleaving behaviour is observable without ONNX.
type latencyDecoder struct {
	delay time.Duration
}

func (d *latencyDecoder) Decode(_ context.Context, _ string, _ inference.DecodeOptions) ([]float32, error) {
	time.Sleep(d.delay)
	return make([]float32, 2400), nil
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(p * float64(len(sorted)))
	if i >= len(sorted) {
		i = len(sorted) - 1
	}
	return sorted[i]
}

// simStats collects the latency and shedding numbers for one concurrency level.
type simStats struct {
	ttfa       []float64
	intercank  []float64
	sheds      int
	decodes    int
	chunk0Hit  int
	chunkTotal int
}

// runSim issues conc goroutines of mixed traffic (70% short, 30% long) and
// records first-audio latency, inter-chunk latency and sheds.
func runSim(t *testing.T, conc int, delay time.Duration, n int) simStats {
	t.Helper()
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		Speed:          1.0,
		MaxConcurrency: conc,
		MaxActiveJobs:  conc * 4,
		MaxQueue:       conc * 2,
		QueueTimeout:   2 * time.Second,
	}, &latencyDecoder{delay: delay}, inference.FakePhonemizer{})

	var mu sync.Mutex
	st := simStats{}

	shortText := "Xin chào. Cảm ơn."
	longText := ""
	for i := 0; i < 20; i++ {
		if i > 0 {
			longText += " "
		}
		longText += fmt.Sprintf("Câu số %d dài hơn một chút để nhóm phải tách.", i)
	}

	var wg sync.WaitGroup
	for g := 0; g < conc; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for r := 0; r < n/conc+1; r++ {
				text := shortText
				if (g+r)%10 < 3 {
					text = longText
				}
				start := time.Now()
				chunks, errs := e.Stream(context.Background(), Request{Text: text})
				first := true
				prev := start
				for range chunks {
					now := time.Now()
					mu.Lock()
					if first {
						st.ttfa = append(st.ttfa, now.Sub(start).Seconds())
						first = false
					} else {
						st.intercank = append(st.intercank, now.Sub(prev).Seconds())
					}
					mu.Unlock()
					prev = now
				}
				if err := <-errs; err != nil {
					var be *BusyError
					if errors.As(err, &be) && be.Code == "server_busy" {
						mu.Lock()
						st.sheds++
						mu.Unlock()
					}
				}
			}
		}(g)
	}
	wg.Wait()
	return st
}

// TestLoadSimulation prints the latency and shedding report per concurrency
// level. It is the measurement that decides whether pool.go and chunkcache.go
// are worth wiring.
func TestLoadSimulation(t *testing.T) {
	if testing.Short() {
		t.Skip("load simulation is slow")
	}
	delay := 2 * time.Millisecond
	for _, conc := range []int{1, 5, 20, 50} {
		st := runSim(t, conc, delay, 60)
		sort.Float64s(st.ttfa)
		sort.Float64s(st.intercank)
		t.Logf("conc=%2d ttfa p50=%.1fms p95=%.1fms p99=%.1fms | inter p95=%.1fms p99=%.1fms | sheds=%d decodes=%d",
			conc,
			percentile(st.ttfa, 0.50)*1000, percentile(st.ttfa, 0.95)*1000, percentile(st.ttfa, 0.99)*1000,
			percentile(st.intercank, 0.95)*1000, percentile(st.intercank, 0.99)*1000,
			st.sheds, len(st.ttfa))
	}
}

// BenchmarkDecodeAlloc measures allocation per decode so the pool decision has
// a number: run with -benchmem.
func BenchmarkDecodeAlloc(b *testing.B) {
	e := New(Settings{
		SampleRate:     24000,
		DefaultVoice:   "diem_trinh",
		Speed:          1.0,
		MaxConcurrency: 4,
		MaxActiveJobs:  16,
		MaxQueue:       32,
	}, &inference.Fake{Samples: 2400}, inference.FakePhonemizer{})
	req := Request{Text: "Xin chào. Cảm ơn. Hẹn gặp lại."}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		chunks, errs := e.Stream(context.Background(), req)
		for range chunks {
		}
		<-errs
	}
}
