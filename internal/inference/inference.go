// Package inference is the boundary between the server and the TTS model.
// The engine only ever sees this interface, so the Go port can run the ONNX
// export today and a different backend tomorrow without touching the API.
package inference

import "context"

// DecodeOptions are the per-request decode knobs.
type DecodeOptions struct {
	Voice string
	Speed float64
}

// Decoder turns one phoneme sequence into audio. Implementations run on the
// engine's decode path and must not block on anything but the model.
type Decoder interface {
	Decode(ctx context.Context, phonemes string, opts DecodeOptions) ([]float32, error)
}

// Phonemizer turns text into the phoneme sequence the decoder consumes. The
// real one is vig2p with an espeak fallback; the fake returns the text so
// tests never need the G2P tables.
type Phonemizer interface {
	Phonemize(text string) (string, error)
}

// WordDropCounter is implemented by a phonemizer that counts words it could
// not parse with its strict rhyme whitelist and emitted with the lenient
// rules instead. A nonzero count means the whitelist is missing a rhyme; the
// word is never dropped silently.
type WordDropCounter interface {
	DroppedWords() int64
}
