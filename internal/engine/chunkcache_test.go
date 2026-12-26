package engine

import "testing"

func TestChunkCacheHitMiss(t *testing.T) {
	c := NewChunkCache(8)
	key := ChunkKey("v", 1.0, "abc")
	if _, ok := c.Get(key); ok {
		t.Fatal("unexpected hit on an empty cache")
	}
	c.Put(key, []float32{1, 2, 3})
	got, ok := c.Get(key)
	if !ok {
		t.Fatal("expected a hit after Put")
	}
	if len(got) != 3 || got[0] != 1 {
		t.Fatalf("got %v", got)
	}
	// A different voice or speed must miss.
	if _, ok := c.Get(ChunkKey("w", 1.0, "abc")); ok {
		t.Fatal("different voice collided")
	}
	if _, ok := c.Get(ChunkKey("v", 2.0, "abc")); ok {
		t.Fatal("different speed collided")
	}
}

func TestChunkCacheEvictsLRU(t *testing.T) {
	c := NewChunkCache(2)
	c.Put(ChunkKey("v", 1, "a"), []float32{1})
	c.Put(ChunkKey("v", 1, "b"), []float32{2})
	c.Put(ChunkKey("v", 1, "c"), []float32{3}) // evicts "a"
	if c.Len() != 2 {
		t.Fatalf("len = %d, want 2", c.Len())
	}
	if _, ok := c.Get(ChunkKey("v", 1, "a")); ok {
		t.Fatal("oldest entry should have been evicted")
	}
	if _, ok := c.Get(ChunkKey("v", 1, "c")); !ok {
		t.Fatal("newest entry should remain")
	}
}

func TestChunkCachePinnedNotEvicted(t *testing.T) {
	c := NewChunkCache(1)
	k := ChunkKey("v", 1, "a")
	c.Put(k, []float32{1})
	c.Acquire(k) // pin
	c.Put(ChunkKey("v", 1, "b"), []float32{2})
	if _, ok := c.Get(k); !ok {
		t.Fatal("pinned entry was evicted")
	}
	c.Release(k)
}

func TestChunkKeyStable(t *testing.T) {
	if ChunkKey("v", 1.5, "abc") != ChunkKey("v", 1.5, "abc") {
		t.Fatal("same inputs produced different keys")
	}
	if ChunkKey("v", 1.5, "abc") == ChunkKey("v", 1.5, "abd") {
		t.Fatal("different phonemes collided")
	}
}
