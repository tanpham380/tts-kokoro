package text

import (
	"regexp"
	"strings"

	"golang.org/x/text/unicode/norm"
)

var whitespaceRe = regexp.MustCompile(`[ \t]+`)

var vietnameseLangs = map[string]bool{
	"vi": true, "vn": true, "vietnamese": true, "auto": true, "": true,
}

// Normalize turns text into the spoken form the G2P expects. A language other
// than Vietnamese only gets NFC normalization and whitespace collapsing, so
// English input is not rewritten with Vietnamese number words.
func Normalize(text, language string) string {
	if text == "" {
		return ""
	}
	text = norm.NFC.String(text)
	lang := strings.ToLower(strings.TrimSpace(language))
	if !vietnameseLangs[lang] {
		return strings.TrimSpace(whitespaceRe.ReplaceAllString(text, " "))
	}
	text = ConvertUnits(text)
	text = ConvertDates(text)
	// Before numbers: "COVID-19" must become "COVID 19" while the digits are
	// still digits, or the pattern no longer matches.
	text = SplitAcronymNumbers(text)
	text = ConvertNumbers(text)
	text = FixStandaloneLetters(text)
	return strings.TrimSpace(whitespaceRe.ReplaceAllString(text, " "))
}
