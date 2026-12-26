package engine

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"sync"
)

// ChunkCache stores decoded chunks keyed by the exact bytes that produced
// them: voice, speed and phonemes. It sits under the encoded-audio cache. The
// audio cache short-circuits a whole request; this one short-circuits only the
// decoder launch, so encoding still runs and streaming and first-audio latency
// are unaffected.
//
// Eviction is LRU over entries with refcount zero. A chunk that a decode is
// currently emitting (refcount > 0) is never evicted.
type ChunkCache struct {
	mu       sync.Mutex
	entries  map[string]*chunkEntry
	order    []string // LRU, most recently used last
	maxEntry int
}

type chunkEntry struct {
	hash     string
	samples  []float32
	refcount int
}

// NewChunkCache builds a cache holding at most maxEntries decoded chunks.
// maxEntry <= 0 means unbounded.
func NewChunkCache(maxEntry int) *ChunkCache {
	return &ChunkCache{entries: map[string]*chunkEntry{}, maxEntry: maxEntry}
}

// ChunkKey is the cache key for one decoded chunk: voice, speed and phonemes,
// hashed together so a different voice or speed never collides.
func ChunkKey(voice string, speed float64, phonemes string) string {
	h := sha256.New()
	h.Write([]byte(voice))
	h.Write([]byte{0})
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], math.Float64bits(speed))
	h.Write(b[:])
	h.Write([]byte{0})
	h.Write([]byte(phonemes))
	return string(h.Sum(nil))
}

// Get returns the cached samples for a key and marks the entry recently used.
// The caller owns the returned slice.
func (c *ChunkCache) Get(hash string) ([]float32, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.entries[hash]
	if !ok {
		return nil, false
	}
	c.touch(hash)
	out := make([]float32, len(e.samples))
	copy(out, e.samples)
	return out, true
}

// Put stores a decoded chunk. It replaces any existing entry for the key.
func (c *ChunkCache) Put(hash string, samples []float32) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, ok := c.entries[hash]; ok {
		c.removeLocked(hash)
	}
	e := &chunkEntry{hash: hash, samples: samples}
	c.entries[hash] = e
	c.order = append(c.order, hash)
	c.evictLocked()
}

// Ref returns the current refcount of a key, for tests and metrics.
func (c *ChunkCache) Ref(hash string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.entries[hash]; ok {
		return e.refcount
	}
	return 0
}

// Acquire pins a key so eviction skips it; Release unpins it.
func (c *ChunkCache) Acquire(hash string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.entries[hash]; ok {
		e.refcount++
	}
}

// Release unpins a key.
func (c *ChunkCache) Release(hash string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.entries[hash]; ok && e.refcount > 0 {
		e.refcount--
	}
}

// Len reports the number of cached chunks.
func (c *ChunkCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}

func (c *ChunkCache) touch(hash string) {
	for i, h := range c.order {
		if h == hash {
			c.order = append(c.order[:i], c.order[i+1:]...)
			break
		}
	}
	c.order = append(c.order, hash)
}

func (c *ChunkCache) removeLocked(hash string) {
	delete(c.entries, hash)
	for i, h := range c.order {
		if h == hash {
			c.order = append(c.order[:i], c.order[i+1:]...)
			break
		}
	}
}

func (c *ChunkCache) evictLocked() {
	if c.maxEntry <= 0 {
		return
	}
	for len(c.entries) > c.maxEntry && len(c.order) > 0 {
		// Evict the least recently used entry that is not pinned.
		for len(c.order) > 0 {
			hash := c.order[0]
			c.order = c.order[1:]
			if e, ok := c.entries[hash]; ok && e.refcount == 0 {
				delete(c.entries, hash)
				break
			}
		}
	}
}
