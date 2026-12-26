// Package inference is the boundary between the server and the TTS model.
// The engine only ever sees this interface, so the Go port can run the ONNX
// export today and a different backend tomorrow without touching the API.
package inference

import "context"

// DecodeOptions are the per-request decode knobs.
type DecodeOptions struct {
	Voice string
	Speed float64
	// Window is the chunk count one streaming window carries for
	// StreamDecoder.StreamChunks. Zero means the backend default.
	Window int
}

// StreamDecoder is implemented by decoders that decode windowed streaming
// requests against a non-streaming graph: Stream for one phoneme string,
// StreamChunks for a list of chunks.
type StreamDecoder interface {
	Stream(ctx context.Context, phonemes string, opts DecodeOptions) ([]float32, error)
	StreamChunks(ctx context.Context, chunks []string, opts DecodeOptions) ([]float32, error)
}

// Decoder turns one phoneme sequence into audio. Implementations run on the
// engine's decode path and must not block on anything but the model.
type Decoder interface {
	Decode(ctx context.Context, phonemes string, opts DecodeOptions) ([]float32, error)
}

// Phonemizer turns text into the phoneme sequence the decoder consumes. The
// real one is vig2p; the fake returns the text so tests never need the G2P
// tables.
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
