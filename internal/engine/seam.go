package engine

import "math"

// SeamOptions controls the optional boundary smoothing applied when chunks are
// joined. Both flags default off, so the native-output contract (plain
// concatenation) is the default behaviour; turning a flag on is a recorded
// decision in docs/rules/native-output.md.
type SeamOptions struct {
	// Fade applies a raised-cosine fade-out to the tail of one chunk and a
	// fade-in to the head of the next, over FadeSamples samples, to remove the
	// click at a seam.
	Fade bool
	// Trim removes silence below TrimRMS at the seam, capped so it never cuts
	// into the spoken part of a Vietnamese word.
	Trim       bool
	FadeMs     int
	TrimRMS    float32
	SampleRate int
}

// fadeSamples returns the number of samples the fade spans.
func (o SeamOptions) fadeSamples() int {
	if o.FadeMs <= 0 {
		o.FadeMs = 4
	}
	n := o.FadeMs * o.SampleRate / 1000
	if n < 1 {
		n = 1
	}
	return n
}

// ramp returns a raised-cosine ramp of n samples rising 0 to 1.
func ramp(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32((1 - math.Cos(math.Pi*float64(i)/float64(n-1))) / 2)
	}
	return out
}

// FadeIn scales the first n samples of samples by a rising raised-cosine.
func FadeIn(samples []float32, n int) {
	r := ramp(n)
	for i := 0; i < n && i < len(samples); i++ {
		samples[i] *= r[i]
	}
}

// FadeOut scales the last n samples of samples by a falling raised-cosine.
func FadeOut(samples []float32, n int) {
	r := ramp(n)
	off := len(samples) - n
	if off < 0 {
		off = 0
	}
	for i := 0; i < n && off+i < len(samples); i++ {
		samples[off+i] *= r[n-1-i]
	}
}

// rms returns the root mean square of samples.
func rms(samples []float32) float32 {
	if len(samples) == 0 {
		return 0
	}
	var sum float64
	for _, s := range samples {
		sum += float64(s) * float64(s)
	}
	return float32(math.Sqrt(sum / float64(len(samples))))
}

// trimHead removes leading silence below the threshold, capped at max samples.
func trimHead(samples []float32, threshold float32, max int) []float32 {
	i := 0
	for i < max && i < len(samples) && rms(samples[i:i+1]) < threshold {
		i++
	}
	return samples[i:]
}

// trimTail removes trailing silence below the threshold, capped at max.
func trimTail(samples []float32, threshold float32, max int) []float32 {
	i := len(samples)
	for i > len(samples)-max && i > 0 && rms(samples[i-1:i]) < threshold {
		i--
	}
	return samples[:i]
}

// joinSplice merges two chunks at their seam, applying trim then fade when the
// options ask for it. With both off it is a plain append.
func (o SeamOptions) joinSplice(prev, next []float32) []float32 {
	if o.Trim {
		prev = trimTail(prev, o.TrimRMS, len(prev)/2)
		next = trimHead(next, o.TrimRMS, len(next)/2)
	}
	if o.Fade {
		n := o.fadeSamples()
		if n > len(prev) {
			n = len(prev)
		}
		if n > len(next) {
			n = len(next)
		}
		FadeOut(prev, n)
		FadeIn(next, n)
	}
	out := make([]float32, 0, len(prev)+len(next))
	out = append(out, prev...)
	out = append(out, next...)
	return out
}

// SeamJoin concatenates decoded chunks, applying the seam options. It is the
// single place the batch path joins audio.
func (e *Engine) SeamJoin(chunks []Chunk) []float32 {
	var out []float32
	for i, c := range chunks {
		if i == 0 {
			out = append(out, c.Samples...)
			continue
		}
		out = e.seam.joinSplice(out, c.Samples)
	}
	return out
}

// SeamFadeIn applies the configured fade-in to a chunk's head for streaming,
// where each chunk is written as it arrives. It is a no-op when Fade is off.
func (e *Engine) SeamFadeIn(chunk Chunk) Chunk {
	if !e.seam.Fade {
		return chunk
	}
	FadeIn(chunk.Samples, e.seam.fadeSamples())
	return chunk
}
