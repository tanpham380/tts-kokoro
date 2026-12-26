// Package cache is a bounded LRU cache for synthesized audio. Repeated text
// is common in production — IVR lines, prompts, fixed announcements — and a
// hit skips the decode entirely.
//
// Two properties matter: it is bounded on both entry count and total bytes,
// and its key includes everything that changes the audio (text, voice,
// speed, format, sample rate). The cache is process-local and thread-safe.
package cache

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"
)

// Key is everything that changes the synthesized bytes.
type Key struct {
	Text       string
	Voice      string
	Speed      float64
	Format     string
	SampleRate int
}

// Digest is a stable short key.
func (k Key) Digest() string {
	payload := fmt.Sprintf("%s\x1f%s\x1f%.4f\x1f%s\x1f%d", k.Text, k.Voice, k.Speed, k.Format, k.SampleRate)
	sum := sha256.Sum256([]byte(payload))
	return hex.EncodeToString(sum[:16])
}

// Stats reports cache counters.
type Stats struct {
	Hits      int64 `json:"hits"`
	Misses    int64 `json:"misses"`
	Evictions int64 `json:"evictions"`
	Entries   int   `json:"entries"`
	Bytes     int   `json:"bytes"`
}

type entry struct {
	key  string
	data []byte
}

// AudioCache is a bounded LRU on entries and bytes.
type AudioCache struct {
	mu                      sync.Mutex
	maxEntries              int
	maxBytes                int
	items                   map[string]*list.Element
	lru                     *list.List
	bytes                   int
	hits, misses, evictions int64
}

// New builds a cache. A max of 0 disables that axis.
func New(maxEntries, maxBytes int) *AudioCache {
	return &AudioCache{
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
		items:      map[string]*list.Element{},
		lru:        list.New(),
	}
}

// Get returns the cached bytes for key, or nil.
func (c *AudioCache) Get(k Key) []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	digest := k.Digest()
	if el, ok := c.items[digest]; ok {
		c.lru.MoveToFront(el)
		c.hits++
		return el.Value.(*entry).data
	}
	c.misses++
	return nil
}

// Put stores bytes under key, evicting least-recently-used entries until both
// bounds fit.
func (c *AudioCache) Put(k Key, data []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	digest := k.Digest()
	if el, ok := c.items[digest]; ok {
		c.bytes -= len(el.Value.(*entry).data)
		el.Value.(*entry).data = data
		c.bytes += len(data)
		c.lru.MoveToFront(el)
		return
	}
	e := &entry{key: digest, data: data}
	el := c.lru.PushFront(e)
	c.items[digest] = el
	c.bytes += len(data)
	for (c.maxEntries > 0 && c.lru.Len() > c.maxEntries) ||
		(c.maxBytes > 0 && c.bytes > c.maxBytes) {
		oldest := c.lru.Back()
		if oldest == nil {
			break
		}
		c.lru.Remove(oldest)
		delete(c.items, oldest.Value.(*entry).key)
		c.bytes -= len(oldest.Value.(*entry).data)
		c.evictions++
	}
}

// Clear empties the cache.
func (c *AudioCache) Clear() {
	c.mu.Lock()
	c.items = map[string]*list.Element{}
	c.lru.Init()
	c.bytes = 0
	c.mu.Unlock()
}

// Enabled reports whether the cache stores anything at all.
func (c *AudioCache) Enabled() bool { return c.maxEntries > 0 || c.maxBytes > 0 }

// Stats returns a snapshot.
func (c *AudioCache) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return Stats{
		Hits:      c.hits,
		Misses:    c.misses,
		Evictions: c.evictions,
		Entries:   c.lru.Len(),
		Bytes:     c.bytes,
	}
}
