package text

import "testing"

// The fallback normalizer only does NFC and whitespace collapsing; the real
// rewriting lives in sea_g2p_normalize behind the onnx tag. These pins keep
// the fallback honest for tests and for builds without the library.
func TestNormalizePassthrough(t *testing.T) {
	cases := map[string]string{
		"":                      "",
		"   ":                   "",
		"Xin chào":              "Xin chào",
		"nhiều   khoảng  trắng": "nhiều khoảng trắng",
		"123 và 456":            "123 và 456",
		"37,5°C":                "37,5°C",
	}
	for in, want := range cases {
		if got := Normalize(in, "vi"); got != want {
			t.Errorf("Normalize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestNormalizeNFC(t *testing.T) {
	// "a" + combining acute must come back as the precomposed "á".
	decomposed := "ca" + "\u0301" + "fe"
	if got := Normalize(decomposed, "vi"); got != "cáfe" {
		t.Errorf("NFC failed: got %q", got)
	}
}

func TestNormalizeIgnoresLanguage(t *testing.T) {
	// The fallback never rewrites, so the language argument cannot change it.
	if got := Normalize("20/10/2026", "en"); got != "20/10/2026" {
		t.Errorf("got %q", got)
	}
}
