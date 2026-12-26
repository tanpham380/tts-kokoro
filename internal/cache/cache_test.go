package cache

import "testing"

func TestPutGet(t *testing.T) {
	c := New(4, 1024)
	k := Key{Text: "xin chào", Voice: "mai_linh", Speed: 1.0, Format: "wav", SampleRate: 24000}
	if got := c.Get(k); got != nil {
		t.Fatal("expected a miss")
	}
	c.Put(k, []byte("hello"))
	if got := c.Get(k); string(got) != "hello" {
		t.Fatalf("got %q", got)
	}
	stats := c.Stats()
	if stats.Hits != 1 || stats.Misses != 1 {
		t.Fatalf("stats = %+v", stats)
	}
}

func TestKeyCoversEverything(t *testing.T) {
	base := Key{Text: "a", Voice: "v", Speed: 1.0, Format: "wav", SampleRate: 24000}
	other := Key{Text: "b", Voice: "v", Speed: 1.0, Format: "wav", SampleRate: 24000}
	if base.Digest() == other.Digest() {
		t.Fatal("different text must produce different keys")
	}
	other.Speed = 2.0
	if base.Digest() == other.Digest() {
		t.Fatal("different speed must produce different keys")
	}
	other = Key{Text: "a", Voice: "v", Speed: 1.0, Format: "mp3", SampleRate: 24000}
	if base.Digest() == other.Digest() {
		t.Fatal("different format must produce different keys")
	}
}

func TestEvictsOnEntryCap(t *testing.T) {
	c := New(2, 0)
	k1 := Key{Text: "1", Format: "wav", SampleRate: 24000}
	k2 := Key{Text: "2", Format: "wav", SampleRate: 24000}
	k3 := Key{Text: "3", Format: "wav", SampleRate: 24000}
	c.Put(k1, []byte("a"))
	c.Put(k2, []byte("b"))
	c.Put(k3, []byte("c")) // evicts k1
	if got := c.Get(k1); got != nil {
		t.Fatal("k1 should have been evicted")
	}
	if got := c.Get(k3); string(got) != "c" {
		t.Fatal("k3 missing")
	}
	if c.Stats().Evictions != 1 {
		t.Fatalf("evictions = %d", c.Stats().Evictions)
	}
}

func TestEvictsOnByteCap(t *testing.T) {
	c := New(0, 10)
	k1 := Key{Text: "1", Format: "wav", SampleRate: 24000}
	k2 := Key{Text: "2", Format: "wav", SampleRate: 24000}
	c.Put(k1, []byte("0123456789")) // 10 bytes, fits
	c.Put(k2, []byte("abc"))        // 13 bytes total, evicts k1
	if got := c.Get(k1); got != nil {
		t.Fatal("k1 should have been evicted")
	}
}
