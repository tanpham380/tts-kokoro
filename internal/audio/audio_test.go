package audio

import "testing"

func TestMimeFor(t *testing.T) {
	cases := map[string]string{
		"mp3":  "audio/mpeg",
		"opus": "audio/ogg",
		"pcm":  "audio/pcm",
		"wav":  "audio/wav",
		"flac": "audio/flac",
		"aac":  "audio/aac",
		"xyz":  "application/octet-stream",
	}
	for format, want := range cases {
		if got := MimeFor(format); got != want {
			t.Errorf("MimeFor(%q) = %q, want %q", format, got, want)
		}
	}
}

func TestToPCM16LEClamps(t *testing.T) {
	got := ToPCM16LE([]float32{2.0, -2.0, 0.5})
	// Clamped to full scale, never wrapped.
	if got[0] != 0xFF || got[1] != 0x7F {
		t.Errorf("positive clamp = %v", got[:2])
	}
	if got[2] != 0x00 || got[3] != 0x80 {
		t.Errorf("negative clamp = %v", got[2:4])
	}
}

func TestEncodePCMIsHeaderless(t *testing.T) {
	got, err := Encode([]float32{0.5}, 24000, "pcm")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("pcm must be raw S16LE, got %d bytes", len(got))
	}
}
