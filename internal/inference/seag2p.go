//go:build onnx

// This file is the real phonemizer, built only with -tags onnx and the
// sea-g2p shared library present. It calls the sea-g2p C ABI, the same Rust
// core the upstream vig2p wrapper and VieNeu-TTS use, so Vietnamese text is
// phonemized with English code-switching instead of one espeak voice.
//
// It is NOT covered by the fake-backend test suite (the repo rule: tests run
// with the fake, never with ONNX or cgo). The C signatures below are taken
// from include/sea_g2p.h and must be checked against the installed library on
// the first real build.
//
// sea-g2p returns Vietnamese IPA with digit tone marks. The vig2p adapter
// maps that onto the model's 178-phoneme vocabulary; the mappings live in
// SeaG2pAdapter below as data, per the tables-are-data rule. The adapter is
// pending verification against the model's config.json vocab: the decoder's
// vocab filter drops anything that does not match, so an imperfect adapter
// degrades by dropping phonemes, not by crashing.
package inference

/*
#cgo LDFLAGS: -lseag2p_rs
#include <stdlib.h>

typedef struct sea_g2p sea_g2p;

sea_g2p       *sea_g2p_open(const char *path);
void           sea_g2p_close(sea_g2p *g);
char          *sea_g2p_phonemize(sea_g2p *g, const char *text, int punc_norm);
void           sea_g2p_string_free(char *s);
const char    *sea_g2p_last_error(void);
*/
import "C"

import (
	"fmt"
	"strings"
	"sync"
	"unsafe"
)

// SeaG2pAdapter is the vig2p adapter: it maps sea-g2p's Vietnamese IPA and
// digit tone marks onto the model's phoneme vocabulary. It is data, applied in
// order after every phonemize call. Pending verification against the model's
// config.json vocab.
var SeaG2pAdapter = []RewritePair{
	// Consonants and symbols sea-g2p emits that the model spells differently.
	{From: "tʃ", To: "ʧ"},
	{From: "t̪", To: "t"},
	{From: "ɗ", To: "d"},
	{From: "ʐ", To: "ʒ"},
	{From: "đ", To: "d"},
	// Vietnamese tone digits become the model's tone marks.
	{From: "1", To: "→"},
	{From: "7", To: "→"},
	{From: "2", To: "↘"},
	{From: "3", To: "↗"},
	{From: "4", To: "↓"},
	{From: "5", To: "ʔ↗"},
	{From: "6", To: "ʔ↓"},
	// Punctuation normalisation.
	{From: "–", To: "—"},
	{From: "’", To: "'"},
	{From: "‘", To: "'"},
}

// SeaG2pPhonemizer turns text into phonemes through the sea-g2p C ABI. One
// handle is opened on the dictionary and reused; the C call is mutex-guarded
// because prepare() phonemizes outside the decode gate and can run
// concurrently for different requests. The handle is an opaque C pointer, so
// it is held as unsafe.Pointer and cast back on each call.
type SeaG2pPhonemizer struct {
	dictPath string
	handle   unsafe.Pointer
	mu       sync.Mutex
	// Rewrite is the adapter applied after sea-g2p. Defaults to SeaG2pAdapter.
	Rewrite []RewritePair
}

// NewSeaG2pPhonemizer opens the sea-g2p dictionary at dictPath and returns a
// phonemizer. The dictionary is the sea_g2p.bin file shipped with sea-g2p.
func NewSeaG2pPhonemizer(dictPath string) (*SeaG2pPhonemizer, error) {
	cpath := C.CString(dictPath)
	defer C.free(unsafe.Pointer(cpath))
	h := C.sea_g2p_open(cpath)
	if h == nil {
		return nil, fmt.Errorf("sea-g2p: open %s: %s", dictPath, C.GoString(C.sea_g2p_last_error()))
	}
	return &SeaG2pPhonemizer{dictPath: dictPath, handle: unsafe.Pointer(h), Rewrite: SeaG2pAdapter}, nil
}

// Phonemize implements Phonemizer: sea-g2p phonemes the text, then the adapter
// maps the result onto the model's vocabulary.
func (p *SeaG2pPhonemizer) Phonemize(text string) (string, error) {
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("empty phoneme input")
	}
	ctext := C.CString(text)
	defer C.free(unsafe.Pointer(ctext))
	p.mu.Lock()
	cph := C.sea_g2p_phonemize((*C.sea_g2p)(p.handle), ctext, 1)
	p.mu.Unlock()
	if cph == nil {
		return "", fmt.Errorf("sea-g2p: %s", C.GoString(C.sea_g2p_last_error()))
	}
	defer C.sea_g2p_string_free(cph)
	ps := collapseSpaces(C.GoString(cph))
	for _, r := range p.Rewrite {
		if r.From != "" {
			ps = strings.ReplaceAll(ps, r.From, r.To)
		}
	}
	return strings.TrimSpace(ps), nil
}

// Close releases the dictionary handle.
func (p *SeaG2pPhonemizer) Close() {
	if p.handle != nil {
		C.sea_g2p_close((*C.sea_g2p)(p.handle))
		p.handle = nil
	}
}
