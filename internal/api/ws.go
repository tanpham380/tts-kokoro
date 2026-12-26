// Minimal RFC 6455 WebSocket server for the streaming speech route. No
// external dependency: the handshake runs over http.Hijacker, client frames
// are masked and server frames are not. The same codec serves the test
// client, which flips client mode to mask its writes.
package api

import (
	"bufio"
	"crypto/rand"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
)

// wsGUID is the RFC 6455 magic string every accept hash is salted with.
const wsGUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

// WebSocket opcodes this server understands.
const (
	wsCont  = 0x0
	wsText  = 0x1
	wsBin   = 0x2
	wsClose = 0x8
	wsPing  = 0x9
	wsPong  = 0xA
)

var (
	errWSUpgrade = errors.New("websocket: upgrade headers missing")
	errWSTooLong = errors.New("websocket: message exceeds the size limit")
	errWSOpcode  = errors.New("websocket: unknown opcode")
)

// wsConn is one live WebSocket connection. Reads and writes are serialized:
// writeMu guards the write side, the read side is single-goroutine by design.
type wsConn struct {
	conn    net.Conn
	br      *bufio.Reader
	client  bool // test client: writes are masked, reads are not
	maxMsg  int
	writeMu sync.Mutex
}

// wsUpgrade completes the HTTP upgrade handshake. It reports false when the
// request is not a WebSocket handshake, leaving the caller to answer.
func wsUpgrade(w http.ResponseWriter, r *http.Request) (*wsConn, bool) {
	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		return nil, false
	}
	if !strings.Contains(strings.ToLower(r.Header.Get("Connection")), "upgrade") {
		return nil, false
	}
	key := strings.TrimSpace(r.Header.Get("Sec-WebSocket-Key"))
	if key == "" {
		return nil, false
	}
	hj, ok := w.(http.Hijacker)
	if !ok {
		return nil, false
	}
	conn, brw, err := hj.Hijack()
	if err != nil {
		return nil, false
	}
	sum := sha1.Sum([]byte(key + wsGUID))
	accept := base64.StdEncoding.EncodeToString(sum[:])
	resp := "HTTP/1.1 101 Switching Protocols\r\n" +
		"Upgrade: websocket\r\n" +
		"Connection: Upgrade\r\n" +
		"Sec-WebSocket-Accept: " + accept + "\r\n\r\n"
	if _, err := conn.Write([]byte(resp)); err != nil {
		_ = conn.Close()
		return nil, false
	}
	return &wsConn{conn: conn, br: brw.Reader, maxMsg: 1 << 20}, true
}

// ReadMessage returns the next complete data message. Control frames are
// handled here: pings are answered with pongs, and a close frame is echoed
// and returned as a wsText-with-wsClose-opcode message so the session loop
// can shut down cleanly.
func (c *wsConn) ReadMessage() (byte, []byte, error) {
	var msgOp byte
	var buf []byte
	for {
		fin, op, payload, err := c.readFrame()
		if err != nil {
			return 0, nil, err
		}
		switch op {
		case wsPing:
			if err := c.writeFrame(wsPong, payload); err != nil {
				return 0, nil, err
			}
			continue
		case wsPong:
			continue
		case wsClose:
			code := []byte{0x03, 0xE8} // 1000 normal closure
			if len(payload) >= 2 {
				code = payload[:2]
			}
			_ = c.writeFrame(wsClose, code)
			return wsClose, payload, nil
		case wsText, wsBin, wsCont:
			if op != wsCont {
				msgOp = op
			}
			buf = append(buf, payload...)
			if len(buf) > c.maxMsg {
				return 0, nil, errWSTooLong
			}
			if fin {
				return msgOp, buf, nil
			}
		default:
			return 0, nil, fmt.Errorf("%w: %x", errWSOpcode, op)
		}
	}
}

// readFrame reads one frame and unmasks it when the client masked it.
func (c *wsConn) readFrame() (fin bool, op byte, payload []byte, err error) {
	var h [2]byte
	if _, err = io.ReadFull(c.br, h[:]); err != nil {
		return false, 0, nil, err
	}
	fin = h[0]&0x80 != 0
	op = h[0] & 0x0F
	masked := h[1]&0x80 != 0
	length := uint64(h[1] & 0x7F)
	switch length {
	case 126:
		var b [2]byte
		if _, err = io.ReadFull(c.br, b[:]); err != nil {
			return false, 0, nil, err
		}
		length = uint64(binary.BigEndian.Uint16(b[:]))
	case 127:
		var b [8]byte
		if _, err = io.ReadFull(c.br, b[:]); err != nil {
			return false, 0, nil, err
		}
		length = binary.BigEndian.Uint64(b[:])
	}
	if length > uint64(c.maxMsg) {
		return false, 0, nil, errWSTooLong
	}
	var mask [4]byte
	if masked {
		if _, err = io.ReadFull(c.br, mask[:]); err != nil {
			return false, 0, nil, err
		}
	}
	payload = make([]byte, length)
	if _, err = io.ReadFull(c.br, payload); err != nil {
		return false, 0, nil, err
	}
	if masked {
		for i := range payload {
			payload[i] ^= mask[i%4]
		}
	}
	return fin, op, payload, nil
}

// WriteText sends one unmasked (server) or masked (test client) text frame.
func (c *wsConn) WriteText(payload []byte) error {
	return c.writeFrame(wsText, payload)
}

// writeFrame builds one frame and writes it in a single Write so concurrent
// senders can never interleave bytes of the same frame.
func (c *wsConn) writeFrame(op byte, payload []byte) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	n := len(payload)
	var head []byte
	head = append(head, 0x80|op)
	// The mask bit goes on the length byte only; the length class and the
	// length value stay the payload's real size.
	switch {
	case n < 126:
		b := byte(n)
		if c.client {
			b |= 0x80
		}
		head = append(head, b)
	case n < 1<<16:
		b := byte(126)
		if c.client {
			b |= 0x80
		}
		head = append(head, b, 0, 0)
		binary.BigEndian.PutUint16(head[2:4], uint16(n))
	default:
		b := byte(127)
		if c.client {
			b |= 0x80
		}
		head = append(head, b)
		var lb [8]byte
		binary.BigEndian.PutUint64(lb[:], uint64(n))
		head = append(head, lb[:]...)
	}
	out := make([]byte, 0, len(head)+n)
	out = append(out, head...)
	if c.client {
		var mask [4]byte
		if _, err := rand.Read(mask[:]); err != nil {
			return err
		}
		out = append(out, mask[:]...)
		for i := range payload {
			out = append(out, payload[i]^mask[i%4])
		}
	} else {
		out = append(out, payload...)
	}
	_, err := c.conn.Write(out)
	return err
}

// Close sends a close frame and tears down the TCP connection.
func (c *wsConn) Close() {
	_ = c.writeFrame(wsClose, []byte{0x03, 0xE8})
	_ = c.conn.Close()
}
