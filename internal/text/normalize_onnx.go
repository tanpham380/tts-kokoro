//go:build onnx

// This file is the real normalizer, built only with -tags onnx and the
// sea-g2p shared library present. It calls sea_g2p_normalize from the C ABI
// in sea_g2p.h (pnnbao97/sea-g2p), the 17-stage Rust pipeline that rewrites
// numbers, dates, units and abbreviations into spoken words and tags English
// words with <en>...</en>. The phonemizer in internal/inference/vig2p.go is
// pure Go and never calls sea_g2p_phonemize.
//
// The handle is not thread-safe on its own, so every call holds normMu. The
// returned char* is owned by the library and freed with sea_g2p_string_free.
package text

/*
#cgo LDFLAGS: -lsea_g2p_rs
#include <stdlib.h>

typedef struct SeaG2p sea_g2p;

sea_g2p       *sea_g2p_open(const char *dict_path);
void           sea_g2p_close(sea_g2p *handle);
char          *sea_g2p_normalize(const sea_g2p *handle, const char *text, int punc_norm);
void           sea_g2p_string_free(char *text);
const char    *sea_g2p_last_error(void);
*/
import "C"

import (
	"fmt"
	"regexp"
	"strings"
	"sync"
	"unsafe"

	"golang.org/x/text/unicode/norm"
)

var whitespaceRe = regexp.MustCompile(`[ \t]+`)

var (
	normMu sync.Mutex
	normH  *C.sea_g2p
)

// SetDict opens the sea-g2p dictionary for Normalize. The server calls it
// once at startup with the sea_g2p.bin path from the model directory. A
// failure here is fatal for the onnx backend: the model directory must carry
// sea_g2p.bin beside kokoro_vi.onnx and voicepacks/.
func SetDict(path string) error {
	normMu.Lock()
	defer normMu.Unlock()
	if normH != nil {
		C.sea_g2p_close(normH)
		normH = nil
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	h := C.sea_g2p_open(cpath)
	if h == nil {
		return fmt.Errorf("sea-g2p: open %s: %s", path, C.GoString(C.sea_g2p_last_error()))
	}
	normH = h
	return nil
}

// Close releases the dictionary handle.
func Close() {
	normMu.Lock()
	defer normMu.Unlock()
	if normH != nil {
		C.sea_g2p_close(normH)
		normH = nil
	}
}

// Normalize runs sea_g2p_normalize on the text and returns the spoken form.
// The punc_norm flag is 0: the engine owns chunk boundaries and must not get
// invented terminal punctuation. When the handle is not open or the call
// fails, the text falls back to NFC plus whitespace collapsing so a request
// still gets served.
func Normalize(text, language string) string {
	if text == "" {
		return ""
	}
	text = norm.NFC.String(text)
	normMu.Lock()
	h := normH
	normMu.Unlock()
	if h != nil {
		ctext := C.CString(text)
		normMu.Lock()
		cout := C.sea_g2p_normalize(h, ctext, 0)
		normMu.Unlock()
		C.free(unsafe.Pointer(ctext))
		if cout != nil {
			out := C.GoString(cout)
			C.sea_g2p_string_free(cout)
			out = strings.TrimSpace(whitespaceRe.ReplaceAllString(out, " "))
			if out != "" {
				return out
			}
		}
	}
	return strings.TrimSpace(whitespaceRe.ReplaceAllString(text, " "))
}
