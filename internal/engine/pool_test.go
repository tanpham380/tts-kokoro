package engine

import "testing"

func TestPoolAllocFreeReuse(t *testing.T) {
	p := NewPool(100)
	seg, ok := p.Alloc(10)
	if !ok {
		t.Fatal("alloc failed")
	}
	if len(seg.Samples) != 10 {
		t.Fatalf("segment width = %d", len(seg.Samples))
	}
	if p.HandedOut() != 1 {
		t.Fatalf("handed out = %d", p.HandedOut())
	}
	seg.Free()
	if p.HandedOut() != 0 {
		t.Fatalf("after free handed out = %d", p.HandedOut())
	}
	// The next alloc reuses the freed segment.
	seg2, ok := p.Alloc(10)
	if !ok {
		t.Fatal("second alloc failed")
	}
	if &seg2.Samples[0] != &seg.Samples[0] {
		t.Fatal("freed segment was not reused")
	}
}

func TestPoolSplitsOversizedFreeSegment(t *testing.T) {
	p := NewPool(100)
	seg, _ := p.Alloc(50)
	seg.Free()
	// Alloc 20 from the freed 50: the remainder 30 goes back on the free list.
	small, ok := p.Alloc(20)
	if !ok {
		t.Fatal("alloc failed")
	}
	if len(small.Samples) != 20 {
		t.Fatalf("width = %d", len(small.Samples))
	}
	small.Free()
	// The 30-wide remainder must still be allocatable.
	rest, ok := p.Alloc(30)
	if !ok {
		t.Fatal("remainder alloc failed")
	}
	if len(rest.Samples) != 30 {
		t.Fatalf("remainder width = %d", len(rest.Samples))
	}
}

func TestPoolOutputIndependentOfArena(t *testing.T) {
	p := NewPool(10)
	seg, _ := p.Alloc(4)
	for i := range seg.Samples {
		seg.Samples[i] = 1
	}
	// Copy out, then free and overwrite the arena; the copy must not change.
	out := make([]float32, len(seg.Samples))
	copy(out, seg.Samples)
	seg.Free()
	seg2, _ := p.Alloc(4)
	for i := range seg2.Samples {
		seg2.Samples[i] = 9
	}
	for i := range out {
		if out[i] != 1 {
			t.Fatalf("copy changed after arena reuse: %v", out)
		}
	}
}

func TestPoolRejectsOversizedAlloc(t *testing.T) {
	p := NewPool(4)
	if _, ok := p.Alloc(5); ok {
		t.Fatal("expected alloc to fail when the arena is too small")
	}
}
