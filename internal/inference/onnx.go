package inference

import (
	"context"
	"fmt"
	"sync/atomic"
)

// This file is the decode path for the contextboxai/Kokoro-Vietnamese model.
// The I/O contract is pinned from the upstream Python package
// (iamdinhthuan/Kokoro-Vietnamese, core.py + onnx_utils.py + export_onnx.py)
// so the Go output matches the Python output byte-for-byte on the same graph:
//
//	input_ids  int64   [1, tokens]   = [[0, *vocab_ids, 0]]  (BOS/EOS padding)
//	ref_s      float32 [1, 256]      = voicepack[min(len(phonemes), rows) - 1]
//	speed      float32 scalar
//	waveform   float32 [samples]     (the only output the engine uses)
//
// Two behaviours are kept bug-for-bug so audio matches Python:
//   - phonemes_to_input_ids drops any rune not in the vocab and never errors
//     on an unknown rune; it only errors when the padded length exceeds the
//     model's position limit (512).
//   - the voicepack row is indexed by the length of the phoneme STRING, not
//     the filtered id count. A chunk whose phonemes contain out-of-vocab
//     runes still selects the row its string length points at.
//
// The session runner is an interface so the core logic below is testable
// without the onnxruntime shared library; the real runner lives in
// onnx_runtime.go behind the onnx build tag.

// StyleDim is the width of one voicepack style row.
const StyleDim = 256

// isSpaceRune reports whether r is ordinary whitespace, which the vocab filter
// drops without it being a real phoneme loss.
func isSpaceRune(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r'
}

// DroppedPhonemeCounter is implemented by a decoder that counts the IPA runes
// its vocab filter removed, so the metrics layer can report dropped phonemes.
type DroppedPhonemeCounter interface {
	DroppedPhonemes() int64
}

// MaxPosition is the model's position limit (plbert.max_position_embeddings).
// A padded input_ids longer than this is rejected, matching the upstream
// check len(ids)+2 > 512.
const MaxPosition = 512

// SessionRunner runs the ONNX graph. inputIDs is the padded token row, refS
// is the 256-float style vector, speed is the rate multiplier. It returns the
// waveform as float32 samples at the model's sample rate.
type SessionRunner interface {
	Run(inputIDs []int64, refS []float32, speed float32) ([]float32, error)
}

// ONNXBackend decodes phoneme sequences with the Kokoro-Vietnamese graph.
type ONNXBackend struct {
	vocab      map[rune]int64
	voicepacks map[string][]float32 // voice -> flattened [rows*StyleDim]
	voiceRows  map[string]int       // voice -> row count
	session    SessionRunner

	// dropped counts IPA runes the vocab filter removed. Whitespace is not a
	// phoneme, so it is never counted.
	dropped atomic.Int64
}

// DroppedPhonemes reports how many out-of-vocab IPA runes the vocab filter has
// dropped so far. It implements DroppedPhonemeCounter for the metrics layer.
func (b *ONNXBackend) DroppedPhonemes() int64 { return b.dropped.Load() }

// BatchRunner returns the session as a batch runner when the session supports
// one, so the batch layer can group concurrent decodes. It returns nil for a
// session that only runs single rows.
func (b *ONNXBackend) BatchRunner() BatchSessionRunner {
	if br, ok := b.session.(BatchSessionRunner); ok {
		return br
	}
	return nil
}

// NewONNXBackend builds a backend from already-loaded model parts. The real
// loader (config.json vocab + voicepacks/*.pt + the onnxruntime session) is
// in onnx_runtime.go; tests inject a fake SessionRunner and hand-made tables.
func NewONNXBackend(vocab map[rune]int64, voicepacks map[string][]float32, voiceRows map[string]int, session SessionRunner) *ONNXBackend {
	return &ONNXBackend{vocab: vocab, voicepacks: voicepacks, voiceRows: voiceRows, session: session}
}

// PhonemesToInputIDs maps a phoneme string to the padded token row the graph
// consumes: [[0, *ids, 0]]. Runes absent from the vocab are dropped. It
// errors only when the padded length exceeds MaxPosition.
func (b *ONNXBackend) PhonemesToInputIDs(phonemes string) ([]int64, error) {
	ids := make([]int64, 0, len(phonemes))
	for _, r := range phonemes {
		if id, ok := b.vocab[r]; ok {
			ids = append(ids, id)
		} else if !isSpaceRune(r) {
			b.dropped.Add(1)
		}
	}
	if len(ids)+2 > MaxPosition {
		return nil, fmt.Errorf("phoneme sequence of %d exceeds the model limit of %d", len(phonemes), MaxPosition-2)
	}
	out := make([]int64, 0, len(ids)+2)
	out = append(out, 0)
	out = append(out, ids...)
	out = append(out, 0)
	return out, nil
}

// SelectVoiceStyle returns the 256-float style row for a voice, indexed by
// the phoneme string length clamped to the voicepack's row count. This is
// the upstream select_voice_style, indexed by len(phonemes) not the filtered
// id count.
func (b *ONNXBackend) SelectVoiceStyle(voice string, phonemes string) ([]float32, error) {
	rows, ok := b.voicepacks[voice]
	if !ok {
		return nil, fmt.Errorf("unknown voice %q", voice)
	}
	rowCount := b.voiceRows[voice]
	if rowCount <= 0 {
		rowCount = len(rows) / StyleDim
	}
	idx := len(phonemes)
	if idx > rowCount {
		idx = rowCount
	}
	if idx < 1 {
		idx = 1
	}
	row := rows[(idx-1)*StyleDim : idx*StyleDim]
	out := make([]float32, StyleDim)
	copy(out, row)
	return out, nil
}

// Decode implements Decoder: phonemes in, waveform out.
func (b *ONNXBackend) Decode(_ context.Context, phonemes string, opts DecodeOptions) ([]float32, error) {
	ids, err := b.PhonemesToInputIDs(phonemes)
	if err != nil {
		return nil, err
	}
	refS, err := b.SelectVoiceStyle(opts.Voice, phonemes)
	if err != nil {
		return nil, err
	}
	return b.session.Run(ids, refS, float32(opts.Speed))
}
