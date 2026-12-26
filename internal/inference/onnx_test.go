package inference

import (
	"context"
	"testing"
)

// fakeSession records the last call and returns a fixed waveform.
type fakeSession struct {
	gotIDs   []int64
	gotRefS  []float32
	gotSpeed float32
	out      []float32
}

func (f *fakeSession) Run(ids []int64, refS []float32, speed float32) ([]float32, error) {
	f.gotIDs = ids
	f.gotRefS = refS
	f.gotSpeed = speed
	return f.out, nil
}

func testVocab() map[rune]int64 {
	return map[rune]int64{'a': 1, 'b': 2, 'c': 3}
}

func testVoicepack(rows int) (map[string][]float32, map[string]int) {
	pack := make([]float32, rows*StyleDim)
	for i := range pack {
		pack[i] = float32(i)
	}
	return map[string][]float32{"v": pack}, map[string]int{"v": rows}
}

func TestPhonemesToInputIDSPadsAndDrops(t *testing.T) {
	b := NewONNXBackend(testVocab(), nil, nil, nil)
	// 'a','b' are in vocab; 'z' is not and must be dropped.
	ids, err := b.PhonemesToInputIDs("abz")
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{0, 1, 2, 0}
	if len(ids) != len(want) {
		t.Fatalf("got %v, want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("got %v, want %v", ids, want)
		}
	}
}

func TestPhonemesToInputIDsErrorsOverLimit(t *testing.T) {
	b := NewONNXBackend(testVocab(), nil, nil, nil)
	// 511 in-vocab runes: padded length 513 > 512, must error.
	phonemes := ""
	for i := 0; i < 511; i++ {
		phonemes += "a"
	}
	if _, err := b.PhonemesToInputIDs(phonemes); err == nil {
		t.Fatal("expected an error for a 511-rune sequence")
	}
	// 510 runes: padded length 512, must pass.
	phonemes = phonemes[:510]
	if _, err := b.PhonemesToInputIDs(phonemes); err != nil {
		t.Fatalf("510 runes should pass: %v", err)
	}
}

// TestDroppedPhonemeCounterCountsOnlyRealRunes pins the metric: out-of-vocab
// IPA runes increment the counter, whitespace does not, and nothing panics.
func TestDroppedPhonemeCounterCountsOnlyRealRunes(t *testing.T) {
	b := NewONNXBackend(testVocab(), nil, nil, nil)
	if _, err := b.PhonemesToInputIDs("ab z"); err != nil {
		t.Fatal(err)
	}
	if got := b.DroppedPhonemes(); got != 1 {
		t.Fatalf("dropped = %d, want 1 (only 'z')", got)
	}
	if _, err := b.PhonemesToInputIDs("x\ty\n"); err != nil {
		t.Fatal(err)
	}
	// 'x' and 'y' are out of vocab; the tab and newline are whitespace.
	if got := b.DroppedPhonemes(); got != 3 {
		t.Fatalf("dropped = %d, want 3", got)
	}
}

func TestSelectVoiceStyleIndexesByPhonemeLength(t *testing.T) {
	packs, rows := testVoicepack(512)
	b := NewONNXBackend(testVocab(), packs, rows, nil)
	// A 10-char phoneme string selects row 9 (index len-1).
	refS, err := b.SelectVoiceStyle("v", "0123456789")
	if err != nil {
		t.Fatal(err)
	}
	if len(refS) != StyleDim {
		t.Fatalf("style width = %d, want %d", len(refS), StyleDim)
	}
	// Row 9 starts at offset 9*256 in the flattened pack.
	if refS[0] != float32(9*StyleDim) {
		t.Fatalf("row offset = %v, want %v", refS[0], float32(9*StyleDim))
	}
	// A phoneme string longer than the row count clamps to the last row.
	refS, err = b.SelectVoiceStyle("v", string(make([]byte, 600)))
	if err != nil {
		t.Fatal(err)
	}
	if refS[0] != float32(511*StyleDim) {
		t.Fatalf("clamp offset = %v, want %v", refS[0], float32(511*StyleDim))
	}
}

func TestSelectVoiceStyleUnknownVoice(t *testing.T) {
	packs, rows := testVoicepack(4)
	b := NewONNXBackend(testVocab(), packs, rows, nil)
	if _, err := b.SelectVoiceStyle("nope", "abc"); err == nil {
		t.Fatal("expected an error for an unknown voice")
	}
}

func TestDecodeWiresSession(t *testing.T) {
	packs, rows := testVoicepack(8)
	sess := &fakeSession{out: []float32{0.5, 0.6}}
	b := NewONNXBackend(testVocab(), packs, rows, sess)
	got, err := b.Decode(context.Background(), "ab", DecodeOptions{Voice: "v", Speed: 1.25})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != 0.5 {
		t.Fatalf("waveform = %v", got)
	}
	// input_ids must be [[0, 1, 2, 0]].
	if len(sess.gotIDs) != 4 || sess.gotIDs[0] != 0 || sess.gotIDs[1] != 1 || sess.gotIDs[2] != 2 || sess.gotIDs[3] != 0 {
		t.Fatalf("input_ids = %v", sess.gotIDs)
	}
	if sess.gotSpeed != 1.25 {
		t.Fatalf("speed = %v", sess.gotSpeed)
	}
	if len(sess.gotRefS) != StyleDim {
		t.Fatalf("ref_s width = %d", len(sess.gotRefS))
	}
}
