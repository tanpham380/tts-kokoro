package engine

import "sync"

// Pool is a pre-allocated sample arena with a free list, the vLLM paged-memory
// idea minus the paging indirection: a TTS launch consumes one contiguous
// segment and never partially consumes it, so the free list is a stack, not a
// doubly-linked queue.
//
// Steady-state decoding allocates nothing: each launch takes a segment off the
// free list, and the engine copies the segment into its output buffer before
// returning it. The copy is the same one the concatenation step already pays.
type Pool struct {
	mu    sync.Mutex
	arena []float32
	// free is a stack of [offset, length) segments ready for reuse.
	free [][2]int
	// handedOut counts segments currently allocated, for the growth test.
	handedOut int
}

// NewPool pre-allocates an arena of n float32 samples.
func NewPool(n int) *Pool {
	return &Pool{arena: make([]float32, n)}
}

// Len reports the arena size.
func (p *Pool) Len() int { return len(p.arena) }

// Segment is one allocated region of the arena. It owns its range so Free can
// return it without scanning.
type Segment struct {
	Samples []float32
	rng     [2]int
	pool    *Pool
}

// Alloc returns a segment of n samples, or false when the arena cannot satisfy
// n without overlap. It reuses the most recent freed segment that is at least
// n wide, splitting and pushing back the remainder; otherwise it carves from
// the end of the arena.
func (p *Pool) Alloc(n int) (Segment, bool) {
	if n <= 0 {
		return Segment{}, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := len(p.free) - 1; i >= 0; i-- {
		seg := p.free[i]
		if seg[1]-seg[0] < n {
			continue
		}
		p.free = append(p.free[:i], p.free[i+1:]...)
		if seg[1]-seg[0] > n {
			p.free = append(p.free, [2]int{seg[0] + n, seg[1]})
			seg = [2]int{seg[0], seg[0] + n}
		}
		p.handedOut++
		return Segment{Samples: p.arena[seg[0]:seg[1]:seg[1]], rng: seg, pool: p}, true
	}
	end := len(p.arena)
	if end < n {
		return Segment{}, false
	}
	seg := [2]int{end - n, end}
	p.handedOut++
	return Segment{Samples: p.arena[seg[0]:seg[1]:seg[1]], rng: seg, pool: p}, true
}

// Free returns the segment to the free list.
func (s Segment) Free() {
	if s.pool == nil || len(s.Samples) == 0 {
		return
	}
	p := s.pool
	p.mu.Lock()
	p.handedOut--
	p.free = append(p.free, s.rng)
	p.mu.Unlock()
}

// HandedOut reports how many segments are currently allocated.
func (p *Pool) HandedOut() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.handedOut
}
