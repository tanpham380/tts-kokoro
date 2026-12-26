package inference

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestCollapseSpaces(t *testing.T) {
	if got := collapseSpaces("  a \t b\n\nc  "); got != "a b c" {
		t.Fatalf("collapseSpaces = %q", got)
	}
}

// fakeEspeak writes a shell script that echoes fixed IPA, standing in for
// espeak-ng so the exec path is testable without the real binary.
func fakeEspeak(t *testing.T, output string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("fake espeak uses a shell script")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "espeak-ng")
	script := "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' " + output + "\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEspeakPhonemizeRunsAndCollapses(t *testing.T) {
	bin := fakeEspeak(t, "'h a   l o'")
	p := &EspeakPhonemizer{Binary: bin, Lang: "vi"}
	got, err := p.Phonemize("xin chào")
	if err != nil {
		t.Fatal(err)
	}
	if got != "h a l o" {
		t.Fatalf("phonemize = %q, want %q", got, "h a l o")
	}
}

func TestEspeakPhonemizeAppliesRewrite(t *testing.T) {
	bin := fakeEspeak(t, "'a^ɪ b'")
	p := &EspeakPhonemizer{
		Binary:  bin,
		Lang:    "vi",
		Rewrite: []RewritePair{{From: "a^ɪ", To: "I"}},
	}
	got, err := p.Phonemize("test")
	if err != nil {
		t.Fatal(err)
	}
	if got != "I b" {
		t.Fatalf("phonemize = %q, want %q", got, "I b")
	}
}

func TestEspeakPhonemizeErrorsOnMissingBinary(t *testing.T) {
	p := &EspeakPhonemizer{Binary: filepath.Join(t.TempDir(), "no-such-espeak"), Lang: "vi"}
	if _, err := p.Phonemize("xin chào"); err == nil {
		t.Fatal("expected an error when the binary is missing")
	}
}

func TestEspeakPhonemizeRejectsEmpty(t *testing.T) {
	p := &EspeakPhonemizer{Binary: "espeak-ng"}
	if _, err := p.Phonemize("   "); err == nil {
		t.Fatal("expected an error for empty input")
	}
}

func TestEspeakDefaultLangIsVietnamese(t *testing.T) {
	// The command must carry -v vi when Lang is unset. A fake binary that
	// records its args proves the default.
	dir := t.TempDir()
	argsFile := filepath.Join(dir, "args.txt")
	path := filepath.Join(dir, "espeak-ng")
	script := "#!/bin/sh\nprintf '%s\\n' \"$@\" > " + argsFile + "\nprintf 'x\\n'\n"
	if runtime.GOOS == "windows" {
		t.Skip("fake espeak uses a shell script")
	}
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	p := &EspeakPhonemizer{Binary: path}
	if _, err := p.Phonemize("test"); err != nil {
		t.Fatal(err)
	}
	args, _ := os.ReadFile(argsFile)
	if !strings.Contains(string(args), "vi") {
		t.Fatalf("args = %q, want the vi voice", args)
	}
}
