package inference

import (
	"bytes"
	"fmt"
	"os/exec"
	"strings"
)

// EspeakPhonemizer turns text into phonemes by shelling out to espeak-ng, the
// phonemizer the original Kokoro engine (kokoro-onnx) and speaches use. They
// do not port a G2P per language; they run espeak-ng and pick the voice by
// language. This does the same: espeak-ng with the Vietnamese voice, IPA
// output, then an optional rewrite table that maps espeak's IPA onto the
// model's phoneme set.
//
// The rewrite table is data, not code: fill Rewrite from the model's Vietnamese
// phoneme set and the phonemizer adapts without a code change. It starts empty
// (espeak's IPA passes through); the decoder's vocab filter drops anything the
// model does not know.
type EspeakPhonemizer struct {
	// Binary is the espeak-ng executable. Empty means "espeak-ng" on PATH.
	Binary string
	// Lang is the espeak voice. Empty means "vi" (Vietnamese).
	Lang string
	// DataDir is an espeak-ng data directory. Empty lets espeak-ng find its
	// own data. When set, the command runs with that directory as cwd and
	// --path=., the way the Go and Rust Kokoro ports do it.
	DataDir string
	// Rewrite is applied in order after espeak, longest source first is the
	// caller's job. Each pair replaces every occurrence of From with To.
	Rewrite []RewritePair
}

// RewritePair is one espeak-IPA -> model-phoneme substitution.
type RewritePair struct {
	From string
	To   string
}

// Phonemize implements Phonemizer. It runs espeak-ng on the text and returns
// the IPA phoneme string, whitespace collapsed and the rewrite table applied.
func (e *EspeakPhonemizer) Phonemize(text string) (string, error) {
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("empty phoneme input")
	}
	bin := e.Binary
	if bin == "" {
		bin = "espeak-ng"
	}
	lang := e.Lang
	if lang == "" {
		lang = "vi"
	}
	args := []string{"-q", "-b", "1", "--ipa", "-v", lang}
	if e.DataDir != "" {
		args = append(args, "--path=.")
	}
	cmd := exec.Command(bin, args...)
	cmd.Stdin = strings.NewReader(text)
	var out, errb bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errb
	if e.DataDir != "" {
		cmd.Dir = e.DataDir
	}
	if err := cmd.Run(); err != nil {
		if msg := strings.TrimSpace(errb.String()); msg != "" {
			return "", fmt.Errorf("espeak-ng: %s", msg)
		}
		return "", fmt.Errorf("espeak-ng: %w", err)
	}
	ps := collapseSpaces(out.String())
	for _, p := range e.Rewrite {
		if p.From != "" {
			ps = strings.ReplaceAll(ps, p.From, p.To)
		}
	}
	return strings.TrimSpace(ps), nil
}

// collapseSpaces joins runs of whitespace into single spaces and trims.
func collapseSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
