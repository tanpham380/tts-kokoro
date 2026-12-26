package engine

import (
	"math"
	"testing"

	"github.com/tanpham380/tts-kokoro/internal/inference"
)

func TestSeamOffIsPlainConcat(t *testing.T) {
	o := SeamOptions{SampleRate: 24000}
	prev := []float32{0.5, -0.5, 0.25}
	next := []float32{-0.25, 0.75}
	got := o.joinSplice(prev, next)
	want := []float32{0.5, -0.5, 0.25, -0.25, 0.75}
	if len(got) != len(want) {
		t.Fatalf("len %d want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sample %d = %v want %v", i, got[i], want[i])
		}
	}
}

func TestSeamFadeRemovesSeamJump(t *testing.T) {
	prev := []float32{0, 1.0}
	next := []float32{-1.0, 0}
	off := SeamOptions{SampleRate: 24000}
	on := SeamOptions{SampleRate: 24000, Fade: true, FadeMs: 4}

	plain := off.joinSplice(prev, next)
	// Boundary delta without fade is the full jump between the two ends.
	plainDelta := math.Abs(float64(plain[2] - plain[1]))
	faded := on.joinSplice(prev, next)
	fadedDelta := math.Abs(float64(faded[2] - faded[1]))
	if plainDelta < 1.5 {
		t.Fatalf("expected a large plain boundary delta, got %v", plainDelta)
	}
	if fadedDelta > 0.2 {
		t.Fatalf("fade did not smooth the seam: delta %v", fadedDelta)
	}
}

func TestSeamTrimRemovesSilence(t *testing.T) {
	prev := []float32{0.5, 0, 0, 0}
	next := []float32{0, 0, -0.5}
	off := SeamOptions{SampleRate: 24000}
	on := SeamOptions{SampleRate: 24000, Trim: true, TrimRMS: 0.01}

	offGot := off.joinSplice(prev, next)
	if len(offGot) != 7 {
		t.Fatalf("trim off should keep all samples, got %d", len(offGot))
	}
	got := on.joinSplice(prev, next)
	if len(got) >= len(offGot) {
		t.Fatalf("trim on should drop the silent edge, got %d want < %d", len(got), len(offGot))
	}
	if got[0] != 0.5 || got[len(got)-1] != -0.5 {
		t.Fatalf("trim cut into the spoken samples: %v", got)
	}
}

func TestSeamFadeInNoOpWhenOff(t *testing.T) {
	e := New(Settings{SampleRate: 24000, DefaultVoice: "v"}, &inference.Fake{}, inference.FakePhonemizer{})
	c := Chunk{Samples: []float32{1, -1, 0.5}}
	if got := e.SeamFadeIn(c); got.Samples[0] != 1 {
		t.Fatalf("fade off must not touch the head, got %v", got.Samples)
	}
}
