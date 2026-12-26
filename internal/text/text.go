//go:build !onnx

package text

import (
	"regexp"
	"strings"

	"golang.org/x/text/unicode/norm"
)

var whitespaceRe = regexp.MustCompile(`[ \t]+`)

// Normalize is the fallback normalizer for builds without the onnx tag: it
// applies NFC and collapses whitespace, nothing else. The real normalization
// is sea_g2p_normalize in normalize_onnx.go, which rewrites numbers, dates
// and units into words and tags English words with <en>...</en>. Tests run
// with this fallback so they never need cgo.
func Normalize(text, language string) string {
	if text == "" {
		return ""
	}
	text = norm.NFC.String(text)
	return strings.TrimSpace(whitespaceRe.ReplaceAllString(text, " "))
}
