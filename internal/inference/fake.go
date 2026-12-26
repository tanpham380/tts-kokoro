package inference

import (
	"context"
	"fmt"
)

// Fake is a test backend: it returns a fixed-length tone per decode so tests
// can assert ordering, grouping and caching without a model.
type Fake struct {
	// Calls records the phoneme length of every decode.
	Calls []int
	// Samples is the audio length per decode (default 2400 = 100 ms at 24 kHz).
	Samples int
}

// Decode implements Decoder.
func (f *Fake) Decode(_ context.Context, phonemes string, _ DecodeOptions) ([]float32, error) {
	f.Calls = append(f.Calls, len(phonemes))
	n := f.Samples
	if n == 0 {
		n = 2400
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = 0.1
	}
	return out, nil
}

// FakePhonemizer returns the text unchanged.
type FakePhonemizer struct{}

// Phonemize implements Phonemizer.
func (FakePhonemizer) Phonemize(text string) (string, error) {
	if text == "" {
		return "", fmt.Errorf("empty phoneme input")
	}
	return text, nil
}
