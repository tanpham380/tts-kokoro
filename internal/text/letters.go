package text

import (
	"regexp"
	"strings"
	"unicode"
)

// LetterNames are the Vietnamese alphabet names. Y is the vowel /i/, not the
// letter name "quai" — the fix for issue #4 on iamdinhthuan/Kokoro-Vietnamese.
var LetterNames = map[string]string{
	"A": "a", "B": "bê", "C": "xê", "D": "dê", "E": "e", "F": "ép",
	"G": "gờ", "H": "hát", "I": "i", "J": "giây", "K": "ca", "L": "e-lờ",
	"M": "em", "N": "en", "O": "o", "P": "pê", "Q": "quy", "R": "e-rờ",
	"S": "ét", "T": "tê", "U": "u", "V": "vê", "W": "vê-kép", "X": "ích",
	"Y": "i", "Z": "dét",
}

var letterOrder = []string{"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"}

var acronymHyphenRe = regexp.MustCompile(`\b([A-Z]{2,})\s*[-–—]\s*(\d+)\b`)

// SplitAcronymNumbers turns "COVID-19" into "COVID 19" so the number is read,
// not the hyphen. An uppercase run followed by a hyphen and a number is an
// acronym with a suffix, not a range.
func SplitAcronymNumbers(text string) string {
	if text == "" {
		return ""
	}
	return acronymHyphenRe.ReplaceAllStringFunc(text, func(m string) string {
		g := acronymHyphenRe.FindStringSubmatch(m)
		return g[1] + " " + g[2]
	})
}

// FixStandaloneLetters reads every lone Latin letter as its Vietnamese name.
// "khoa Y" -> "khoa i"; "vitamin C" -> "vitamin xê". A letter inside a word
// is untouched, so "yêu quý" stays "yêu quý". It runs after number
// expansion, so a B in "nhóm máu A và B" is still a letter and not a digit.
//
// One manual pass, not a regex per letter: Go's \b is ASCII-only and would
// match inside "máu" (the ó ends the ASCII word run), and sequential regex
// passes would re-match the names they just wrote ("xê" contains an x). The
// boundary check uses Unicode letter and digit classes, matching Python's
// Unicode-aware \b.
func FixStandaloneLetters(text string) string {
	if text == "" {
		return ""
	}
	runes := []rune(text)
	var out strings.Builder
	for i, r := range runes {
		name, ok := LetterNames[string(r)]
		if !ok {
			if r >= 'a' && r <= 'z' {
				name, ok = LetterNames[strings.ToUpper(string(r))]
			}
		}
		if !ok || !standaloneBoundary(runes, i) {
			out.WriteRune(r)
			continue
		}
		out.WriteString(name)
	}
	return out.String()
}

// standaloneBoundary reports whether the rune at i is surrounded by
// non-letter, non-digit characters (or the ends of the string).
func standaloneBoundary(runes []rune, i int) bool {
	before := i == 0 || !isWordRune(runes[i-1])
	after := i+1 == len(runes) || !isWordRune(runes[i+1])
	return before && after
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}
