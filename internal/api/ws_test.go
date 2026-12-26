package api

import (
	"bufio"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/audio"
)

// wsTestClient is a minimal RFC 6455 client for the tests: it masks its writes
// and reads unmasked server frames.
type wsTestClient struct{ c *wsConn }

func dialWS(t *testing.T, srv *httptest.Server, path string) (*wsTestClient, int) {
	t.Helper()
	host := strings.TrimPrefix(srv.URL, "http://")
	conn, err := net.Dial("tcp", host)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	var key [16]byte
	if _, err := rand.Read(key[:]); err != nil {
		t.Fatal(err)
	}
	req := "GET " + path + " HTTP/1.1\r\n" +
		"Host: " + host + "\r\n" +
		"Upgrade: websocket\r\n" +
		"Connection: Upgrade\r\n" +
		"Sec-WebSocket-Key: " + base64.StdEncoding.EncodeToString(key[:]) + "\r\n" +
		"Sec-WebSocket-Version: 13\r\n\r\n"
	if _, err := conn.Write([]byte(req)); err != nil {
		t.Fatal(err)
	}
	br := bufio.NewReader(conn)
	status, err := br.ReadString('\n')
	if err != nil {
		t.Fatal(err)
	}
	code := 0
	if len(status) >= 12 {
		fmt.Sscanf(status[9:12], "%d", &code)
	}
	for {
		line, err := br.ReadString('\n')
		if err != nil || line == "\r\n" {
			break
		}
	}
	c := &wsConn{conn: conn, br: br, client: true, maxMsg: 1 << 20}
	return &wsTestClient{c: c}, code
}

func (c *wsTestClient) send(t *testing.T, v any) {
	t.Helper()
	data, _ := json.Marshal(v)
	if err := c.c.WriteText(data); err != nil {
		t.Fatal(err)
	}
}

// recv reads one message with a deadline.
func (c *wsTestClient) recv(t *testing.T) map[string]any {
	t.Helper()
	_ = c.c.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	op, data, err := c.c.ReadMessage()
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if op == wsClose {
		t.Fatal("unexpected close frame")
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatalf("bad json %q: %v", data, err)
	}
	return m
}

func (c *wsTestClient) expect(t *testing.T, typ string) map[string]any {
	t.Helper()
	m := c.recv(t)
	if m["type"] != typ {
		t.Fatalf("want type %q, got %v", typ, m)
	}
	return m
}

func (c *wsTestClient) audio(t *testing.T, m map[string]any) []byte {
	t.Helper()
	s, _ := m["audio"].(string)
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// collect reads deltas until speech.audio.done and returns the concatenated
// audio bytes.
func (c *wsTestClient) collect(t *testing.T) []byte {
	t.Helper()
	var out []byte
	for {
		m := c.recv(t)
		switch m["type"] {
		case "speech.audio.delta":
			out = append(out, c.audio(t, m)...)
		case "speech.audio.done":
			return out
		case "error":
			t.Fatalf("error event: %v", m["error"])
		default:
			t.Fatalf("unexpected message %v", m)
		}
	}
}

// waitDone reads until speech.audio.done, skipping any delta that was already
// in flight when the client cancelled.
func (c *wsTestClient) waitDone(t *testing.T) {
	t.Helper()
	for {
		m := c.recv(t)
		switch m["type"] {
		case "speech.audio.done":
			return
		case "error":
			t.Fatalf("error event: %v", m["error"])
		}
	}
}

// pcmTone is the fake decoder's output: 2400 samples of 0.1 per decode, which
// is PCM16 LE 3277 (0xCD 0x0C) repeated, 4800 bytes per chunk.
func pcmTone(chunks int) []byte {
	one := make([]byte, 4800)
	for i := range one {
		one[i] = []byte{0xCD, 0x0C}[i%2]
	}
	out := make([]byte, 0, 4800*chunks)
	for i := 0; i < chunks; i++ {
		out = append(out, one...)
	}
	return out
}

const wsPath = "/v1/audio/speech/ws"

func TestWSNativeOutputPCM(t *testing.T) {
	srv, _ := testServer(t, "")
	c, code := dialWS(t, srv, wsPath)
	if code != 101 {
		t.Fatalf("handshake status %d", code)
	}
	c.send(t, map[string]any{"type": "start", "input": "Xin chào.", "format": "pcm"})
	c.expect(t, "ready")
	got := c.collect(t)
	want := pcmTone(1)
	if len(got) != len(want) || string(got) != string(want) {
		t.Errorf("audio = %d bytes, want %d bytes of the decoder's own samples", len(got), len(want))
	}
	c.send(t, map[string]any{"type": "end"})
	c.expect(t, "closed")
}

func TestWSAccumulator(t *testing.T) {
	srv, fake := testServer(t, "")
	c, _ := dialWS(t, srv, wsPath)
	c.send(t, map[string]any{"type": "start", "format": "pcm"})
	c.expect(t, "ready")
	c.send(t, map[string]any{"type": "append", "text": "Xin chào. "})
	c.send(t, map[string]any{"type": "append", "text": "Hôm nay trời đẹp."})
	c.send(t, map[string]any{"type": "flush"})
	c.send(t, map[string]any{"type": "end"})
	var out []byte
	dones := 0
loop:
	for {
		m := c.recv(t)
		switch m["type"] {
		case "speech.audio.delta":
			out = append(out, c.audio(t, m)...)
		case "speech.audio.done":
			dones++
		case "closed":
			break loop
		case "error":
			t.Fatalf("error event: %v", m["error"])
		}
	}
	if dones != 2 {
		t.Errorf("got %d done events, want 2 (one per dispatched clause)", dones)
	}
	if want := pcmTone(2); string(out) != string(want) {
		t.Errorf("audio = %d bytes, want %d bytes", len(out), len(want))
	}
	if len(fake.Calls) != 2 {
		t.Errorf("decoder calls = %d, want 2", len(fake.Calls))
	}
}

func TestWSCancelBargeIn(t *testing.T) {
	srv, _ := testServer(t, "")
	c, _ := dialWS(t, srv, wsPath)
	long := strings.Repeat("Câu dài để barge-in. ", 8)
	c.send(t, map[string]any{"type": "start", "input": long, "format": "pcm"})
	c.expect(t, "ready")
	c.expect(t, "speech.audio.delta") // first audio of the first clause
	c.send(t, map[string]any{"type": "cancel"})
	c.waitDone(t)
	// The session stays usable after barge-in.
	c.send(t, map[string]any{"type": "start", "input": "Xin chào.", "format": "pcm"})
	c.expect(t, "ready")
	if got := c.collect(t); len(got) != 4800 {
		t.Errorf("post-cancel audio = %d bytes, want 4800", len(got))
	}
	c.send(t, map[string]any{"type": "end"})
	c.expect(t, "closed")
}

func TestWSInvalidVoice(t *testing.T) {
	srv, _ := testServer(t, "")
	c, _ := dialWS(t, srv, wsPath)
	c.send(t, map[string]any{"type": "start", "voice": "khong_co", "input": "x"})
	m := c.recv(t)
	if m["type"] != "error" {
		t.Fatalf("want error, got %v", m)
	}
	eb, _ := m["error"].(map[string]any)
	if eb["code"] != "invalid_voice" {
		t.Errorf("error code = %v, want invalid_voice", eb["code"])
	}
}

func TestWSAuth(t *testing.T) {
	srv, _ := testServer(t, "secret")
	if _, code := dialWS(t, srv, wsPath); code != 401 {
		t.Errorf("no key: status %d, want 401", code)
	}
	c, code := dialWS(t, srv, wsPath+"?api_key=secret")
	if code != 101 {
		t.Fatalf("query key: status %d, want 101", code)
	}
	c.send(t, map[string]any{"type": "start", "input": "Xin chào.", "format": "pcm"})
	c.expect(t, "ready")
}

func TestWSNoGoroutineLeak(t *testing.T) {
	srv, _ := testServer(t, "")
	base := runtime.NumGoroutine()
	c, _ := dialWS(t, srv, wsPath)
	c.send(t, map[string]any{"type": "start", "input": "Xin chào. Hôm nay trời đẹp.", "format": "pcm"})
	c.expect(t, "ready")
	c.collect(t)
	c.send(t, map[string]any{"type": "end"})
	c.expect(t, "closed")
	deadline := time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > base+2 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if n := runtime.NumGoroutine(); n > base+2 {
		t.Errorf("goroutines after session: %d, baseline %d", n, base)
	}
}

func TestWSLossyMP3(t *testing.T) {
	if !audio.FFmpegAvailable() {
		t.Skip("ffmpeg not on PATH")
	}
	srv, _ := testServer(t, "")
	c, _ := dialWS(t, srv, wsPath)
	c.send(t, map[string]any{"type": "start", "input": "Xin chào.", "format": "mp3"})
	c.expect(t, "ready")
	m := c.expect(t, "speech.audio.delta")
	frame := c.audio(t, m)
	if len(frame) < 3 || (frame[0] != 'I' || frame[1] != 'D' || frame[2] != '3') && !(frame[0] == 0xFF && frame[1]&0xE0 == 0xE0) {
		t.Errorf("first mp3 frame does not start with an ID3 tag or a sync word: %q", frame[:min(4, len(frame))])
	}
	c.collect(t)
	c.send(t, map[string]any{"type": "end"})
	c.expect(t, "closed")
}
