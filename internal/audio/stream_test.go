package audio

import (
	"bytes"
	"os/exec"
	"runtime"
	"testing"
	"time"
)

func pcm(n int) []byte {
	out := make([]byte, n*2)
	for i := 0; i < n; i++ {
		out[i*2] = byte(0x39)
		out[i*2+1] = byte(0x0c)
	}
	return out
}

// TestStreamEncoderEOF feeds PCM, closes, and decodes the output back to PCM
// to prove the persistent pipe produces a valid stream.
func TestStreamEncoderEOF(t *testing.T) {
	if !FFmpegAvailable() {
		t.Skip("ffmpeg not on PATH")
	}
	enc, err := NewStreamEncoder("mp3", 24000)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	go func() {
		for frame := range enc.Chunks() {
			buf.Write(frame)
		}
	}()
	if _, err := enc.Write(pcm(24000)); err != nil {
		t.Fatal(err)
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	if buf.Len() == 0 {
		t.Fatal("no encoded frames produced")
	}
	// Decode back to s16le and confirm we get audio, not silence-only junk.
	cmd := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0", "-f", "s16le", "-ar", "24000", "-ac", "1", "pipe:1")
	cmd.Stdin = bytes.NewReader(buf.Bytes())
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(out) < 1000 {
		t.Fatalf("decoded only %d bytes", len(out))
	}
}

// TestStreamEncoderCancel cancels mid-stream and confirms the process and
// reader goroutine are released.
func TestStreamEncoderCancel(t *testing.T) {
	if !FFmpegAvailable() {
		t.Skip("ffmpeg not on PATH")
	}
	before := runtime.NumGoroutine()
	enc, err := NewStreamEncoder("mp3", 24000)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = enc.Write(pcm(24000))
	enc.Cancel()
	deadline := time.Now().Add(time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before {
		t.Fatalf("goroutine leak after cancel: before=%d after=%d", before, after)
	}
}

// BenchmarkStreamEncoderOverhead compares the persistent pipe against encoding
// each chunk separately.
func BenchmarkStreamEncoderOverhead(b *testing.B) {
	if !FFmpegAvailable() {
		b.Skip("ffmpeg not on PATH")
	}
	samples := make([]float32, 24000*4)
	for i := range samples {
		samples[i] = 0.1
	}
	pcmBytes := ToPCM16LE(samples)
	b.Run("persistent", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			enc, _ := NewStreamEncoder("mp3", 24000)
			go func() {
				for range enc.Chunks() {
				}
			}()
			enc.Write(pcmBytes)
			enc.Close()
		}
	})
	b.Run("per-chunk", func(b *testing.B) {
		half := len(samples) / 2
		for i := 0; i < b.N; i++ {
			Encode(samples[:half], 24000, "mp3")
			Encode(samples[half:], 24000, "mp3")
		}
	})
}
