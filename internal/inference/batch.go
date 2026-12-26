package inference

import (
	"context"
	"sync"
)

// BatchSessionRunner runs several equal-length padded rows in one graph call.
// The real implementation lives in cmd/server/onnx_runtime.go behind the onnx
// tag; tests inject a fake.
type BatchSessionRunner interface {
	// BatchSize reports the graph's batch capacity. A capacity of 1 means the
	// graph is static batch-1 and the batch layer must run every row alone.
	BatchSize() int
	// RunBatch runs rows of equal padded length in one call. Each returned
	// waveform is exactly what the unbatched graph would produce for that
	// row: the runner trims the padding the group introduced.
	RunBatch(inputIDs [][]int64, refS [][]float32, speeds []float32) ([][]float32, error)
}

// batchBucketBounds are the four length buckets, in padded tokens. A row is
// padded to its bucket's bound before the graph call, so rows of similar
// length share one launch and short rows never pay for long ones.
var batchBucketBounds = [4]int{128, 256, 384, 512}

// batchBucket returns the bucket index a padded length falls into.
func batchBucket(n int) int {
	for i, b := range batchBucketBounds {
		if n <= b {
			return i
		}
	}
	return len(batchBucketBounds) - 1
}

// batchReq is one queued decode waiting for its group.
type batchReq struct {
	ids   []int64
	refS  []float32
	speed float32
	ch    chan batchRes
}

type batchRes struct {
	samples []float32
	err     error
}

// BatchDecoder groups concurrent Decode calls into length-bucketed batches so
// a GPU runs one launch per group instead of one per request. With
// BatchMaxSize=1, or a runner whose graph is static batch-1, every Decode runs
// synchronously through the single-row path: no queue, no goroutine, zero
// overhead on CPU.
type BatchDecoder struct {
	backend *ONNXBackend
	batch   BatchSessionRunner
	maxSize int

	in        chan *batchReq
	done      chan struct{}
	closeOnce sync.Once
}

// NewBatchDecoder wraps a backend. maxSize below 2, or a nil or
// capacity-1 runner, selects the zero-overhead single-row path.
func NewBatchDecoder(backend *ONNXBackend, batch BatchSessionRunner, maxSize int) *BatchDecoder {
	if batch != nil && batch.BatchSize() < maxSize {
		maxSize = batch.BatchSize() // auto-fallback: never ask for more than the graph holds
	}
	if maxSize < 1 {
		maxSize = 1
	}
	b := &BatchDecoder{backend: backend, batch: batch, maxSize: maxSize, in: make(chan *batchReq), done: make(chan struct{})}
	if maxSize > 1 && batch != nil {
		go b.loop()
	}
	return b
}

// Decode implements Decoder. It maps the phonemes to a padded row, then runs
// it alone or hands it to the batch loop.
func (b *BatchDecoder) Decode(ctx context.Context, phonemes string, opts DecodeOptions) ([]float32, error) {
	ids, err := b.backend.PhonemesToInputIDs(phonemes)
	if err != nil {
		return nil, err
	}
	refS, err := b.backend.SelectVoiceStyle(opts.Voice, phonemes)
	if err != nil {
		return nil, err
	}
	if b.maxSize <= 1 || b.batch == nil {
		return b.runOne(ids, refS, float32(opts.Speed))
	}
	req := &batchReq{ids: ids, refS: refS, speed: float32(opts.Speed), ch: make(chan batchRes, 1)}
	select {
	case b.in <- req:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	select {
	case res := <-req.ch:
		return res.samples, res.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// runOne is the zero-overhead path: one row, one graph call, no queue.
func (b *BatchDecoder) runOne(ids []int64, refS []float32, speed float32) ([]float32, error) {
	if b.batch != nil {
		out, err := b.batch.RunBatch([][]int64{ids}, [][]float32{refS}, []float32{speed})
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}
	return b.backend.session.Run(ids, refS, speed)
}

// loop is the batch goroutine: it takes one request, drains every request
// already waiting up to maxSize, then runs the group.
func (b *BatchDecoder) loop() {
	for {
		select {
		case <-b.done:
			b.drain()
			return
		case req := <-b.in:
			b.runGroup(b.gather(req))
		}
	}
}

// gather collects req plus whatever is already queued, up to maxSize.
func (b *BatchDecoder) gather(req *batchReq) []*batchReq {
	group := []*batchReq{req}
drain:
	for len(group) < b.maxSize {
		select {
		case r := <-b.in:
			group = append(group, r)
		default:
			break drain
		}
	}
	return group
}

// drain runs whatever is still queued after Close, one group at a time.
func (b *BatchDecoder) drain() {
	for {
		select {
		case r := <-b.in:
			b.runGroup(b.gather(r))
		default:
			return
		}
	}
}

// runGroup splits the group into length buckets, pads each row to its
// bucket's bound and runs one graph call per bucket.
func (b *BatchDecoder) runGroup(group []*batchReq) {
	type bucket struct {
		rows   []*batchReq
		ids    [][]int64
		refS   [][]float32
		speeds []float32
	}
	buckets := make(map[int]*bucket, len(batchBucketBounds))
	for _, req := range group {
		bi := batchBucket(len(req.ids))
		bk := buckets[bi]
		if bk == nil {
			bk = &bucket{}
			buckets[bi] = bk
		}
		bk.rows = append(bk.rows, req)
		padded := make([]int64, batchBucketBounds[bi])
		copy(padded, req.ids)
		bk.ids = append(bk.ids, padded)
		bk.refS = append(bk.refS, req.refS)
		bk.speeds = append(bk.speeds, req.speed)
	}
	for _, bk := range buckets {
		out, err := b.batch.RunBatch(bk.ids, bk.refS, bk.speeds)
		if err != nil {
			for _, req := range bk.rows {
				req.ch <- batchRes{err: err}
			}
			continue
		}
		for i, req := range bk.rows {
			req.ch <- batchRes{samples: out[i]}
		}
	}
}

// Close stops the batch loop after draining whatever is already queued. It is
// safe to call once; later Decode calls fall back to their context deadline.
func (b *BatchDecoder) Close() { b.closeOnce.Do(func() { close(b.done) }) }
