// The WebSocket streaming session for /v1/audio/speech/ws. The client sends
// JSON control messages (start, append, flush, cancel, end); the server
// replies with JSON events (ready, speech.audio.delta, speech.audio.done,
// error, closed). Audio deltas carry base64 of the requested format's bytes.
//
// The text side is an asymmetric clause accumulator: appended text waits in a
// buffer until a sentence terminator appears, then the text up to that
// terminator leaves as one engine request. The engine groups that request the
// same way as a single HTTP request: first sentence alone for first-audio
// latency, later sentences grouped up to ChunkTargetPhonemes. flush and end
// force the buffer out. cancel is barge-in: it stops the running job and drops
// text not dispatched yet, leaving the session ready for the next start.
package api

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"

	"github.com/tanpham380/tts-kokoro/internal/audio"
	"github.com/tanpham380/tts-kokoro/internal/engine"
	"github.com/tanpham380/tts-kokoro/internal/voices"
)

// wsAutoDispatchChars bounds how much boundary-less text waits in the buffer
// before it leaves on its own, so a client that never punctuates still gets
// audio.
const wsAutoDispatchChars = 400

// wsClientMsg is one client control message.
type wsClientMsg struct {
	Type     string  `json:"type"`
	Input    string  `json:"input"`
	Text     string  `json:"text"`
	Voice    string  `json:"voice"`
	Speed    float64 `json:"speed"`
	Format   string  `json:"format"`
	Language string  `json:"language"`
	Model    string  `json:"model"`
}

// wsSession is one live WebSocket connection and its synthesis state.
type wsSession struct {
	srv  *Server
	conn *wsConn

	mu       sync.Mutex
	voice    string
	speed    float64
	format   string
	language string
	pending  strings.Builder    // text appended but not dispatched yet
	busy     bool               // a pump is synthesizing
	ended    bool               // the client sent end
	cancel   context.CancelFunc // the running job's cancel, if any

	finished chan struct{} // closed when the session sends its last message
}

// speechWS upgrades the connection and runs the session until it ends.
func (s *Server) speechWS(w http.ResponseWriter, r *http.Request) {
	if !s.authorizedWS(r) {
		http.Error(w, `{"error":{"message":"invalid API key","type":"authentication_error","code":"invalid_api_key"}}`, http.StatusUnauthorized)
		return
	}
	conn, ok := wsUpgrade(w, r)
	if !ok {
		http.Error(w, "websocket upgrade required", http.StatusBadRequest)
		return
	}
	sess := &wsSession{srv: s, conn: conn, speed: 1.0, format: "mp3", language: "vi", finished: make(chan struct{})}
	sess.run()
}

// authorizedWS is authorized plus the query-key form browsers can send.
func (s *Server) authorizedWS(r *http.Request) bool {
	if s.settings.APIKey == "" || s.authorized(r) {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("api_key")), []byte(s.settings.APIKey)) == 1
}

// run is the read loop: one message at a time, in order.
func (s *wsSession) run() {
	defer s.conn.Close()
	for {
		op, data, err := s.conn.ReadMessage()
		if err != nil {
			s.abort()
			return
		}
		if op == wsClose {
			s.abort()
			return
		}
		if op != wsText {
			s.sendError("bad_frame", "", "expected a text message")
			continue
		}
		var msg wsClientMsg
		if err := json.Unmarshal(data, &msg); err != nil {
			s.sendError("bad_message", "", err.Error())
			continue
		}
		switch msg.Type {
		case "start":
			if !s.start(&msg) {
				return
			}
		case "append":
			s.append(&msg)
		case "flush":
			s.dispatch(true)
		case "cancel":
			s.cancelActive()
		case "end":
			s.end()
			<-s.finished
			return
		default:
			s.sendError("unknown_type", "", "unknown message type "+msg.Type)
		}
	}
}

// start configures the session and optionally seeds the first text.
func (s *wsSession) start(msg *wsClientMsg) bool {
	s.mu.Lock()
	if s.busy {
		s.mu.Unlock()
		s.sendError("busy", "", "a synthesis is already running; cancel it or wait for it to finish")
		return true
	}
	if msg.Voice != "" {
		v, err := voices.Resolve(msg.Voice, s.srv.eng.DefaultVoice())
		if err != nil {
			s.mu.Unlock()
			s.sendError("invalid_voice", "voice", err.Error())
			return false
		}
		s.voice = v
	}
	if msg.Speed != 0 {
		if msg.Speed < 0.25 || msg.Speed > 4.0 {
			s.mu.Unlock()
			s.sendError("invalid_speed", "speed", "speed must be between 0.25 and 4.0")
			return false
		}
		s.speed = msg.Speed
	}
	if msg.Format != "" {
		if !validFormats[msg.Format] {
			s.mu.Unlock()
			s.sendError("invalid_format", "format", fmt.Sprintf("format %q not supported", msg.Format))
			return false
		}
		s.format = msg.Format
	}
	if msg.Language != "" {
		s.language = normalizeLanguage(msg.Language)
	}
	s.mu.Unlock()
	s.send(map[string]any{"type": "ready"})
	if t := strings.TrimSpace(msg.Input); t != "" {
		s.mu.Lock()
		s.pending.WriteString(t)
		s.mu.Unlock()
		s.dispatch(true)
	}
	return true
}

// append adds text to the buffer and dispatches when a clause boundary appears.
func (s *wsSession) append(msg *wsClientMsg) {
	if msg.Text == "" {
		return
	}
	s.mu.Lock()
	if s.ended {
		s.mu.Unlock()
		return
	}
	if max := s.srv.eng.MaxTextChars(); max > 0 && s.pending.Len()+len(msg.Text) > max {
		s.mu.Unlock()
		s.sendError("input_too_long", "text", fmt.Sprintf("input is %d characters, which exceeds the configured limit of %d", s.pending.Len()+len(msg.Text), max))
		return
	}
	s.pending.WriteString(msg.Text)
	s.mu.Unlock()
	s.dispatch(false)
}

// dispatch starts one engine request for the buffered text. Only one job runs
// per session at a time, so audio never interleaves across requests.
func (s *wsSession) dispatch(force bool) {
	s.mu.Lock()
	if s.busy {
		s.mu.Unlock()
		return
	}
	txt := s.takeLocked(force)
	if txt == "" {
		s.mu.Unlock()
		return
	}
	s.busy = true
	ctx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	voice, speed, format, language := s.voice, s.speed, s.format, s.language
	s.mu.Unlock()
	go s.pump(ctx, cancel, engine.Request{Text: txt, Voice: voice, Speed: speed, Language: language}, format)
}

// takeLocked removes the text to dispatch. With force it takes everything;
// otherwise it takes up to the last sentence terminator, so the first clause
// leaves immediately and the rest waits for more input.
func (s *wsSession) takeLocked(force bool) string {
	txt := s.pending.String()
	if txt == "" {
		return ""
	}
	cut := len(txt)
	if !force {
		cut = -1
		for i := len(txt) - 1; i >= 0; i-- {
			if txt[i] == '.' || txt[i] == '!' || txt[i] == '?' || txt[i] == '\n' {
				cut = i + 1
				break
			}
		}
		if cut < 0 {
			if len(txt) < wsAutoDispatchChars {
				return ""
			}
			if cut = strings.LastIndexByte(txt[:wsAutoDispatchChars], ' '); cut <= 0 {
				cut = wsAutoDispatchChars
			}
		}
	}
	s.pending.Reset()
	s.pending.WriteString(txt[cut:])
	return strings.TrimSpace(txt[:cut])
}

// pump owns one engine request: it forwards decoded chunks to the client, in
// the requested format, and reports the outcome through jobDone.
func (s *wsSession) pump(ctx context.Context, cancel context.CancelFunc, req engine.Request, format string) {
	chunks, errs := s.srv.eng.Stream(ctx, req)
	rate := s.srv.eng.SampleRateOf()
	switch format {
	case "mp3", "opus", "aac", "flac":
		s.pumpLossy(ctx, cancel, chunks, errs, format, rate)
	default:
		if format == "wav" {
			_ = s.sendDelta(audio.WAVStreamingHeader(rate))
		}
		for chunk := range chunks {
			if err := s.sendDelta(audio.ToPCM16LE(chunk.Samples)); err != nil {
				break
			}
		}
		cancel()
		for range chunks {
		}
	}
	if err := <-errs; err != nil && ctx.Err() == nil {
		s.sendError(wsErrorCode(err), "", err.Error())
	}
	s.jobDone()
}

// pumpLossy streams through one persistent ffmpeg process, like the HTTP
// lossy path.
func (s *wsSession) pumpLossy(ctx context.Context, cancel context.CancelFunc, chunks <-chan engine.Chunk, errs <-chan error, format string, rate int) {
	enc, err := audio.NewStreamEncoder(format, rate)
	if err != nil {
		s.sendError("encode", "", err.Error())
		cancel()
		for range chunks {
		}
		return
	}
	fed := make(chan struct{})
	go func() {
		defer close(fed)
		defer enc.Close()
		for chunk := range chunks {
			if _, err := enc.Write(audio.ToPCM16LE(chunk.Samples)); err != nil {
				enc.Cancel()
				return
			}
		}
	}()
	sendErr := error(nil)
	for frame := range enc.Chunks() {
		if err := s.sendDelta(frame); err != nil {
			sendErr = err
			break
		}
	}
	cancel()
	if sendErr != nil {
		// The client is gone. Kill ffmpeg and release the reader goroutine so
		// the feed goroutine's Close cannot block on a full stdout pipe.
		enc.Cancel()
	}
	<-fed
}

// jobDone retires the finished job and either closes the session or starts the
// next buffered request.
func (s *wsSession) jobDone() {
	s.mu.Lock()
	s.busy = false
	s.cancel = nil
	ended := s.ended
	hasPending := s.pending.Len() > 0
	s.mu.Unlock()
	s.send(map[string]any{"type": "speech.audio.done"})
	if hasPending {
		s.dispatch(false)
		return
	}
	if ended {
		s.send(map[string]any{"type": "closed"})
		s.conn.Close()
		close(s.finished)
	}
}

// cancelActive is barge-in: stop the running job and drop undispatched text.
func (s *wsSession) cancelActive() {
	s.mu.Lock()
	cancel := s.cancel
	s.pending.Reset()
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// end flushes the buffer and closes the session once the last job finishes.
func (s *wsSession) end() {
	s.mu.Lock()
	s.ended = true
	busy := s.busy
	s.mu.Unlock()
	if !busy {
		s.send(map[string]any{"type": "closed"})
		s.conn.Close()
		close(s.finished)
		return
	}
	s.dispatch(true)
}

// abort tears the session down after the client connection died.
func (s *wsSession) abort() {
	s.mu.Lock()
	cancel := s.cancel
	s.ended = true
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (s *wsSession) send(v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return s.conn.WriteText(data)
}

func (s *wsSession) sendError(code, param, message string) {
	_ = s.send(map[string]any{"type": "error", "error": map[string]any{
		"message": message,
		"type":    "invalid_request_error",
		"code":    code,
		"param":   param,
	}})
}

func (s *wsSession) sendDelta(data []byte) error {
	return s.send(map[string]any{"type": "speech.audio.delta", "audio": audio.Base64Chunk(data)})
}

// wsErrorCode maps an engine error onto the error envelope's code.
func wsErrorCode(err error) string {
	var be *engine.BusyError
	if errors.As(err, &be) {
		return be.Code
	}
	return "internal"
}
