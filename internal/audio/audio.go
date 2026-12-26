// Package audio holds the PCM pipeline: float32 to the wire formats, the
// streaming WAV header, and the ffmpeg shell-out for lossy codecs.
package audio

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"sync"
)

// ErrEncode reports a format the server cannot produce.
var ErrEncode = errors.New("unsupported audio format")

// ToPCM16LE converts float32 samples to 16-bit little-endian PCM. It clamps
// rather than wraps: wrapping turns a slightly loud sample into an audible
// click.
func ToPCM16LE(samples []float32) []byte {
	out := make([]byte, len(samples)*2)
	for i, s := range samples {
		v := int32(math.Round(float64(s) * 32767))
		if v > 32767 {
			v = 32767
		}
		if v < -32768 {
			v = -32768
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(v)))
	}
	return out
}

// PCM16LEToFloat32 converts 16-bit little-endian PCM back to float32.
func PCM16LEToFloat32(data []byte) []float32 {
	out := make([]float32, len(data)/2)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(data[i*2:]))) / 32768
	}
	return out
}

// FormatMimes is the Content-Type per format. pcm is deliberately
// audio/pcm: OpenAI returns the same headerless S16LE bytes for that value.
var FormatMimes = map[string]string{
	"mp3":  "audio/mpeg",
	"opus": "audio/ogg",
	"aac":  "audio/aac",
	"flac": "audio/flac",
	"wav":  "audio/wav",
	"pcm":  "audio/pcm",
}

// MimeFor reports the Content-Type for a format.
func MimeFor(format string) string {
	if m, ok := FormatMimes[format]; ok {
		return m
	}
	return "application/octet-stream"
}

// FFMPEGOutputArgs are the extra ffmpeg output flags per container. mp3 and
// aac are pinned to 128k; opus to 64k muxed as OGG so a player can start
// before the stream ends.
var FFMPEGOutputArgs = map[string][]string{
	"mp3":  {"-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"},
	"aac":  {"-c:a", "aac", "-b:a", "128k", "-f", "adts"},
	"opus": {"-c:a", "libopus", "-b:a", "64k", "-f", "ogg"},
	"flac": {"-f", "flac"},
}

// FFmpegAvailable reports whether ffmpeg is on PATH.
func FFmpegAvailable() bool {
	_, err := exec.LookPath("ffmpeg")
	return err == nil
}

// Encode converts float32 mono samples at sampleRate into the requested
// container. wav is written in-process; flac, mp3, aac and opus shell out to
// ffmpeg reading raw S16LE; pcm passes through untouched.
func Encode(samples []float32, sampleRate int, format string) ([]byte, error) {
	pcm := ToPCM16LE(samples)
	switch format {
	case "pcm":
		return pcm, nil
	case "wav":
		return WAV(pcm, sampleRate), nil
	case "flac", "mp3", "aac", "opus":
		return ffmpegEncode(pcm, sampleRate, format)
	default:
		return nil, fmt.Errorf("%w: %q", ErrEncode, format)
	}
}

// WAV writes a canonical RIFF/WAVE header around 16-bit PCM.
func WAV(pcm []byte, sampleRate int) []byte {
	var out bytes.Buffer
	dataSize := len(pcm)
	out.WriteString("RIFF")
	var sz [4]byte
	binary.LittleEndian.PutUint32(sz[:], uint32(36+dataSize))
	out.Write(sz[:])
	out.WriteString("WAVEfmt ")
	binary.LittleEndian.PutUint32(sz[:], 16)
	out.Write(sz[:])
	binary.LittleEndian.PutUint16(sz[:2], 1) // PCM
	out.Write(sz[:2])
	binary.LittleEndian.PutUint16(sz[:2], 1) // mono
	out.Write(sz[:2])
	binary.LittleEndian.PutUint32(sz[:], uint32(sampleRate))
	out.Write(sz[:])
	binary.LittleEndian.PutUint32(sz[:], uint32(sampleRate*2)) // byte rate
	out.Write(sz[:])
	binary.LittleEndian.PutUint16(sz[:2], 2) // block align
	out.Write(sz[:2])
	binary.LittleEndian.PutUint16(sz[:2], 16) // bits
	out.Write(sz[:2])
	out.WriteString("data")
	binary.LittleEndian.PutUint32(sz[:], uint32(dataSize))
	out.Write(sz[:])
	out.Write(pcm)
	return out.Bytes()
}

// WAVStreamingHeader writes a WAV header with the 0xFFFFFFFF size sentinel,
// the shape streaming clients expect when the total length is unknown.
func WAVStreamingHeader(sampleRate int) []byte {
	var out bytes.Buffer
	out.WriteString("RIFF")
	out.Write([]byte{0xFF, 0xFF, 0xFF, 0xFF})
	out.WriteString("WAVEfmt ")
	var sz [4]byte
	binary.LittleEndian.PutUint32(sz[:], 16)
	out.Write(sz[:])
	binary.LittleEndian.PutUint16(sz[:2], 1)
	out.Write(sz[:2])
	binary.LittleEndian.PutUint16(sz[:2], 1)
	out.Write(sz[:2])
	binary.LittleEndian.PutUint32(sz[:], uint32(sampleRate))
	out.Write(sz[:])
	binary.LittleEndian.PutUint32(sz[:], uint32(sampleRate*2))
	out.Write(sz[:])
	binary.LittleEndian.PutUint16(sz[:2], 2)
	out.Write(sz[:2])
	binary.LittleEndian.PutUint16(sz[:2], 16)
	out.Write(sz[:2])
	out.WriteString("data")
	out.Write([]byte{0xFF, 0xFF, 0xFF, 0xFF})
	return out.Bytes()
}

func ffmpegEncode(pcm []byte, sampleRate int, format string) ([]byte, error) {
	if !FFmpegAvailable() {
		return nil, fmt.Errorf("%w: response_format=%q needs ffmpeg, which is not on PATH; use wav, flac or pcm, or install ffmpeg", ErrEncode, format)
	}
	args := []string{"-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", fmt.Sprint(sampleRate), "-ac", "1", "-i", "pipe:0"}
	args = append(args, FFMPEGOutputArgs[format]...)
	args = append(args, "pipe:1")
	cmd := exec.Command("ffmpeg", args...)
	cmd.Stdin = bytes.NewReader(pcm)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("%w: ffmpeg %s: %v", ErrEncode, format, err)
	}
	return out.Bytes(), nil
}

// StreamEncoder is one persistent ffmpeg process per stream. It reads raw
// s16le mono PCM on stdin and emits encoded frames on stdout continuously, so
// a lossy stream costs a single process instead of one per chunk.
type StreamEncoder struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	chunks chan []byte
	done   chan error
	cancel chan struct{}
	// once guards the kill-and-wait teardown, shared by Close and Cancel so
	// the process is reaped exactly once. cancelOnce guards closing the cancel
	// channel separately, so Cancel always unblocks the reader even when Close
	// already ran and is waiting on a full chunks channel.
	once       sync.Once
	cancelOnce sync.Once
}

// NewStreamEncoder starts ffmpeg for the format at the given sample rate.
func NewStreamEncoder(format string, sampleRate int) (*StreamEncoder, error) {
	args := []string{"-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", fmt.Sprint(sampleRate), "-ac", "1", "-i", "pipe:0"}
	args = append(args, FFMPEGOutputArgs[format]...)
	args = append(args, "pipe:1")
	cmd := exec.Command("ffmpeg", args...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	e := &StreamEncoder{
		cmd:    cmd,
		stdin:  stdin,
		chunks: make(chan []byte, 8),
		done:   make(chan error, 1),
		cancel: make(chan struct{}),
	}
	go func() {
		buf := make([]byte, 32*1024)
		for {
			n, err := stdout.Read(buf)
			if n > 0 {
				cp := make([]byte, n)
				copy(cp, buf[:n])
				select {
				case e.chunks <- cp:
				case <-e.cancel:
				}
			}
			if err != nil {
				break
			}
		}
		close(e.chunks)
		e.done <- cmd.Wait()
	}()
	return e, nil
}

// Write feeds raw s16le PCM to the encoder.
func (e *StreamEncoder) Write(p []byte) (int, error) { return e.stdin.Write(p) }

// Chunks returns the encoded output frames.
func (e *StreamEncoder) Chunks() <-chan []byte { return e.chunks }

// Close closes stdin so ffmpeg flushes its last frames, then waits for the
// process. It is safe to call once.
func (e *StreamEncoder) Close() error {
	var err error
	e.once.Do(func() {
		_ = e.stdin.Close()
		err = <-e.done
	})
	return err
}

// Cancel kills the process and releases the reader goroutine without waiting
// for a clean flush; used on client disconnect. It always closes the cancel
// channel, even if Close already ran, so the reader never stays blocked on a
// full chunks channel.
func (e *StreamEncoder) Cancel() {
	e.cancelOnce.Do(func() { close(e.cancel) })
	e.once.Do(func() {
		_ = e.cmd.Process.Kill()
		<-e.done
	})
}

// Base64Chunk encodes one SSE audio delta payload.
func Base64Chunk(data []byte) string {
	const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	var out []byte
	for i := 0; i < len(data); i += 3 {
		var b0, b1, b2 byte
		b0 = data[i]
		has1 := i+1 < len(data)
		has2 := i+2 < len(data)
		if has1 {
			b1 = data[i+1]
		}
		if has2 {
			b2 = data[i+2]
		}
		out = append(out, alphabet[b0>>2])
		out = append(out, alphabet[(b0&0x03)<<4|b1>>4])
		if has1 {
			out = append(out, alphabet[(b1&0x0F)<<2|b2>>6])
		} else {
			out = append(out, '=')
		}
		if has2 {
			out = append(out, alphabet[b2&0x3F])
		} else {
			out = append(out, '=')
		}
	}
	return string(out)
}
