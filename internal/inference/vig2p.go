package inference

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"unicode"
)

// Vig2pPhonemizer is the pure-Go phonemizer for the Kokoro-Vietnamese model.
// It never calls sea_g2p_phonemize and needs no cgo: Vietnamese words go
// through the vig2p syllable rules below, English words through the official
// Kokoro dictionary data/us_gold.json.gz plus the override file
// data/en_overrides.tsv, and text inside <en>...</en> tags (the
// sea_g2p_normalize output format) is routed to the dictionary as English.
//
// Every symbol it emits is in the model's 178-token vocabulary (config.json
// n_token 178), so the decoder's vocab filter drops nothing: dropped_phonemes
// stays 0. A word the rhyme whitelist cannot parse is never dropped: it goes
// through the lenient rules and is counted in DroppedWords. The rules keep
// the documented contrasts: t/th, tr/ch, s/x, d/gi/r, and all six tones as
// → ↘ ↗ ↓ ʔ↗ ʔ↓.
type Vig2pPhonemizer struct{}

// NewVig2pPhonemizer returns the phonemizer. It holds no state.
func NewVig2pPhonemizer() *Vig2pPhonemizer { return &Vig2pPhonemizer{} }

// lenientWords counts words the strict rhyme whitelist could not parse and
// that were emitted with the lenient rules instead. For real Vietnamese text
// it stays 0: a nonzero count names a rhyme the whitelist is missing, so a
// missing rhyme can never hide as a silently dropped word again.
var lenientWords atomic.Int64

// DroppedWords reports the lenient-fallback count. It implements
// inference.WordDropCounter for the metrics layer.
func (p *Vig2pPhonemizer) DroppedWords() int64 { return lenientWords.Load() }

// Phonemize implements Phonemizer.
func (p *Vig2pPhonemizer) Phonemize(text string) (string, error) {
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("empty phoneme input")
	}
	return phonemizeText(text), nil
}

// vocab178 is the model's single-rune vocabulary (config.json n_token 178),
// written out rune by rune. Dictionary entries whose IPA contains a rune
// outside this set are dropped at load time, so the phonemizer never emits an
// out-of-vocab symbol and the decoder drops nothing.
const vocab178 = ";:,.!?—…\"()“” ʣʥʦʨᵝ\u0303\uAB67" +
	"AI OQSTWY" + "\u1D0A" +
	"abcdefghijklmnopqrstuvwxyz" +
	"ɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔ" +
	"ˈˌːʰʲ" +
	"↓→↗↘" + "\u1D7B"

func inVocab178(s string) bool {
	for _, r := range s {
		if !strings.ContainsRune(vocab178, r) {
			return false
		}
	}
	return true
}

//go:embed data/us_gold.json.gz
var usGoldGZ []byte

//go:embed data/en_overrides.tsv
var enOverridesTSV string

// enDict is the English word -> IPA dictionary: the official Kokoro us_gold
// list (hexgrad/misaki, Apache-2.0) plus a small override file for tech and
// brand words the gold list does not carry. Loaded once, lazily.
var (
	enDictOnce sync.Once
	enDict     map[string]string
)

func getEnDict() map[string]string {
	enDictOnce.Do(func() {
		m := make(map[string]string, 100000)
		// Overrides win over the gold list.
		for _, line := range strings.Split(enOverridesTSV, "\n") {
			line = strings.TrimSpace(line)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			word, ipa, ok := strings.Cut(line, "\t")
			if ok && inVocab178(ipa) {
				m[strings.ToLower(strings.TrimSpace(word))] = strings.TrimSpace(ipa)
			}
		}
		loadUsGold(m)
		enDict = m
	})
	return enDict
}

// loadUsGold reads the gzipped us_gold.json into m. Each entry is either a
// string or a map with a "DEFAULT" key; both are supported. The dictionary
// writes the syllabic marker as U+1D4A while the model vocabulary carries
// U+1D0A, so that one rune is rewritten. Entries whose IPA still leaves the
// 178-token vocabulary are skipped.
func loadUsGold(m map[string]string) {
	zr, err := gzip.NewReader(bytes.NewReader(usGoldGZ))
	if err != nil {
		return
	}
	defer zr.Close()
	raw, err := io.ReadAll(zr)
	if err != nil {
		return
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return
	}
	for word, entry := range doc {
		ipa, ok := goldEntryIPA(entry)
		if !ok {
			continue
		}
		ipa = strings.ReplaceAll(ipa, "\u1D4A", "\u1D0A")
		if !inVocab178(ipa) {
			continue
		}
		key := strings.ToLower(word)
		if _, exists := m[key]; !exists {
			m[key] = ipa
		}
	}
}

// goldEntryIPA extracts the IPA from one us_gold entry: a plain string, or a
// map whose "DEFAULT" key holds the default reading.
func goldEntryIPA(entry json.RawMessage) (string, bool) {
	var s string
	if err := json.Unmarshal(entry, &s); err == nil {
		return strings.TrimSpace(s), s != ""
	}
	var mp map[string]string
	if err := json.Unmarshal(entry, &mp); err == nil {
		if v, ok := mp["DEFAULT"]; ok {
			return strings.TrimSpace(v), v != ""
		}
	}
	return "", false
}

// lookupEn finds the IPA for an English word: exact match first, then the
// base form after stripping a simple -s/-es/-ed/-ing suffix.
func lookupEn(word string) (string, bool) {
	m := getEnDict()
	word = strings.ToLower(word)
	if ipa, ok := m[word]; ok {
		return ipa, true
	}
	for _, suf := range []string{"es", "s", "ed", "ing"} {
		if strings.HasSuffix(word, suf) && len(word) > len(suf)+2 {
			if ipa, ok := m[strings.TrimSuffix(word, suf)]; ok {
				return ipa, true
			}
		}
	}
	return "", false
}

// viOnsets are the Vietnamese onsets, longest match first. The order matters:
// ngh before ng/nh/gh, kh before k, gh before g, gi before g, tr/ch before
// t/c, ph before p, th before t, nh before n.
var viOnsets = []struct{ orth, ipa string }{
	{"tr", "ʈʂ"}, {"ch", "ʧ"}, {"ngh", "ŋ"}, {"kh", "x"}, {"gh", "ɣ"},
	{"ph", "f"}, {"qu", "kw"}, {"ng", "ŋ"}, {"nh", "ɲ"}, {"gi", "ʝ"},
	{"th", "θ"},
	{"b", "b"}, {"c", "k"}, {"d", "z"}, {"đ", "d"}, {"g", "ɡ"}, {"h", "h"},
	{"k", "k"}, {"l", "l"}, {"m", "m"}, {"n", "n"}, {"p", "p"}, {"r", "ʁ"},
	{"s", "ʂ"}, {"t", "t"}, {"v", "v"}, {"x", "s"},
}

// viVowels maps a base vowel to its IPA. Tone-marked vowels decompose to the
// base first (viBase).
var viVowels = map[rune]string{
	'a': "a", 'ă': "ʌ", 'â': "ə",
	'e': "e", 'ê': "ɛ",
	'o': "o", 'ô': "o", 'ơ': "ə",
	'u': "u", 'ư': "y",
	'i': "i", 'y': "i",
}

// viTones maps a tone-marked vowel to the model's tone mark. Ngang has no
// mark.
var viTones = map[rune]string{
	'à': "↘", 'ằ': "↘", 'ầ': "↘", 'ề': "↘", 'ì': "↘", 'ò': "↘", 'ồ': "↘", 'ờ': "↘", 'ù': "↘", 'ừ': "↘", 'ỳ': "↘",
	'á': "↗", 'ắ': "↗", 'ấ': "↗", 'é': "↗", 'ế': "↗", 'í': "↗", 'ó': "↗", 'ố': "↗", 'ớ': "↗", 'ú': "↗", 'ứ': "↗", 'ý': "↗",
	'ả': "↓", 'ẻ': "↓", 'ỉ': "↓", 'ỏ': "↓", 'ổ': "↓", 'ở': "↓", 'ỹ': "↓", 'ỷ': "↓", 'ẩ': "↓", 'ủ': "↓", 'ử': "↓",
	'ã': "ʔ↗", 'ẽ': "ʔ↗", 'ĩ': "ʔ↗", 'õ': "ʔ↗", 'ỗ': "ʔ↗", 'ỡ': "ʔ↗", 'ũ': "ʔ↗", 'ữ': "ʔ↗",
	'ạ': "ʔ↓", 'ặ': "ʔ↓", 'ẹ': "ʔ↓", 'ệ': "ʔ↓", 'ị': "ʔ↓", 'ọ': "ʔ↓", 'ộ': "ʔ↓", 'ợ': "ʔ↓", 'ụ': "ʔ↓", 'ự': "ʔ↓", 'ỵ': "ʔ↓",
}

// viSingle maps a lone consonant for codas and stray letters.
var viSingle = map[rune]string{
	'b': "b", 'c': "c", 'd': "z", 'đ': "d", 'g': "ɡ", 'h': "h", 'k': "k",
	'l': "l", 'm': "m", 'n': "n", 'p': "p", 'r': "ʁ", 's': "ʂ", 't': "t",
	'v': "v", 'w': "w", 'x': "s",
}

// viCodaUnits are the valid single coda units. A coda of anything else (two
// consonants, a consonant plus a vowel) makes the word not a clean Vietnamese
// syllable, so the router falls through to the English dictionary.
var viCodaUnits = map[string]bool{
	"m": true, "n": true, "ng": true, "nh": true,
	"ch": true, "c": true, "t": true, "p": true,
}

// viNucleusPatterns are the legal nucleus rune sequences (base vowels, tone
// marks stripped). Anything else ("ea" in team, "ae") is not a Vietnamese
// nucleus and sends the word to the dictionary.
var viNucleusPatterns = map[string]bool{
	// monophthongs
	"a": true, "ă": true, "â": true, "e": true, "ê": true,
	"o": true, "ô": true, "ơ": true, "u": true, "ư": true,
	"i": true, "y": true,
	// glide before vowel
	"oa": true, "oe": true, "oai": true, "oay": true,
	"ua": true, "uâ": true, "uă": true, "ue": true, "uê": true,
	"uo": true, "uô": true, "uơ": true, "uy": true, "ui": true,
	"ưa": true, "ươ": true,
	"ia": true, "iê": true, "ya": true, "yê": true,
	// vowel before glide
	"ao": true, "au": true, "ai": true, "ay": true,
	"eo": true, "eu": true, "êy": true,
	"oi": true, "ôi": true, "ơi": true,
	"âu": true, "ău": true,
	"iu": true,
	// triples
	"uôi": true, "ươi": true, "ưu": true, "ươu": true,
	"uyê": true, "uya": true, "uoi": true,
	"iêu": true, "yêu": true, "uyu": true,
	// diphthongs the first pass missed: gửi/ngửi (ưi), thây/cây/máy (ây),
	// kêu/thêu (êu), and the rare oă.
	"ưi": true, "ây": true, "êu": true, "oă": true,
}

// enLetterNames spells an uppercase acronym letter by letter, in the Misaki
// notation us_gold uses (eɪ -> A, aɪ -> I, oʊ -> O, ʤ, no length mark), all
// symbols in the model vocabulary.
var enLetterNames = map[rune]string{
	'A': "A", 'B': "bi", 'C': "si", 'D': "di", 'E': "i", 'F': "ɛf",
	'G': "ʤi", 'H': "Aʧ", 'I': "I", 'J': "ʤA", 'K': "kA", 'L': "ɛl",
	'M': "ɛm", 'N': "ɛn", 'O': "O", 'P': "pi", 'Q': "kju", 'R': "ɑ",
	'S': "ɛs", 'T': "ti", 'U': "ju", 'V': "vi", 'W': "dʌblju",
	'X': "ɛks", 'Y': "wI", 'Z': "zi",
}

// viPunctKeep passes through unchanged: all are in the model vocabulary.
var viPunctKeep = map[rune]bool{
	',': true, '.': true, '!': true, '?': true, ';': true, ':': true,
	'—': true, '…': true, '"': true, '(': true, ')': true,
	'“': true, '”': true,
}

// viPunctMap rewrites punctuation the vocabulary does not carry.
var viPunctMap = map[rune]string{
	'–': "—", '/': " ", '&': " ", '\'': "", '’': "", '‘': "", '*': "", '-': "",
}

// viBaseOf maps every tone-marked vowel to its base vowel. The tone mark is
// carried by viTones; this table only answers "which vowel is this".
var viBaseOf = map[rune]rune{
	'à': 'a', 'á': 'a', 'ả': 'a', 'ã': 'a', 'ạ': 'a',
	'ằ': 'ă', 'ắ': 'ă', 'ẵ': 'ă', 'ặ': 'ă',
	'ầ': 'â', 'ấ': 'â', 'ẩ': 'â', 'ậ': 'â',
	'è': 'e', 'é': 'e', 'ẻ': 'e', 'ẽ': 'e', 'ẹ': 'e',
	'ề': 'ê', 'ế': 'ê', 'ể': 'ê', 'ễ': 'ê', 'ệ': 'ê',
	'ì': 'i', 'í': 'i', 'ỉ': 'i', 'ĩ': 'i', 'ị': 'i',
	'ò': 'o', 'ó': 'o', 'ỏ': 'o', 'õ': 'o', 'ọ': 'o',
	'ồ': 'ô', 'ố': 'ô', 'ổ': 'ô', 'ỗ': 'ô', 'ộ': 'ô',
	'ờ': 'ơ', 'ớ': 'ơ', 'ở': 'ơ', 'ỡ': 'ơ', 'ợ': 'ơ',
	'ù': 'u', 'ú': 'u', 'ủ': 'u', 'ũ': 'u', 'ụ': 'u',
	'ừ': 'ư', 'ứ': 'ư', 'ử': 'ư', 'ữ': 'ư', 'ự': 'ư',
	'ỳ': 'y', 'ý': 'y', 'ỷ': 'y', 'ỹ': 'y', 'ỵ': 'y',
}

// viBase strips the tone diacritic from a vowel: ầ -> â, ệ -> ê.
func viBase(r rune) rune {
	if b, ok := viBaseOf[r]; ok {
		return b
	}
	return r
}

func viIsVowel(r rune) bool {
	_, ok := viVowels[viBase(r)]
	return ok
}

// viIsGlideLetter reports whether r is a vowel that can act as a final glide:
// o u i y.
func viIsGlideLetter(r rune) bool {
	switch viBase(r) {
	case 'o', 'u', 'i', 'y':
		return true
	}
	return false
}

// phonemizeText splits the text on <en>...</en> tags. Text outside the tags
// goes through the plain router (acronym, dictionary, Vietnamese rules); text
// inside goes to the English router.
func phonemizeText(text string) string {
	var b strings.Builder
	for {
		open := strings.Index(text, "<en>")
		if open < 0 {
			b.WriteString(phonemizePlain(text))
			return b.String()
		}
		b.WriteString(phonemizePlain(text[:open]))
		rest := text[open+4:]
		close := strings.Index(rest, "</en>")
		if close < 0 {
			b.WriteString(phonemizeEnglish(rest))
			return b.String()
		}
		b.WriteString(phonemizeEnglish(rest[:close]))
		text = rest[close+5:]
	}
}

// phonemizePlain walks the text: letter runs are words, whitespace collapses
// to one space, vocabulary punctuation passes through, the rest is rewritten
// or dropped.
func phonemizePlain(text string) string {
	var b strings.Builder
	runes := []rune(text)
	for i := 0; i < len(runes); {
		r := runes[i]
		switch {
		case unicode.IsLetter(r):
			j := i
			for j < len(runes) && (unicode.IsLetter(runes[j]) || runes[j] == '\'' || runes[j] == '-') {
				j++
			}
			b.WriteString(phonemizeWord(string(runes[i:j])))
			i = j
		case r == ' ' || r == '\t' || r == '\n':
			if b.Len() > 0 && !strings.HasSuffix(b.String(), " ") {
				b.WriteString(" ")
			}
			for i < len(runes) && (runes[i] == ' ' || runes[i] == '\t' || runes[i] == '\n') {
				i++
			}
		default:
			if viPunctKeep[r] {
				b.WriteRune(r)
			} else if s, ok := viPunctMap[r]; ok {
				b.WriteString(s)
			}
			i++
		}
	}
	return strings.TrimSpace(b.String())
}

// phonemizeWord routes one word: an uppercase acronym is spelled letter by
// letter; a clean Vietnamese syllable takes the vig2p rules; anything else
// goes to the English dictionary; the last resort is the Vietnamese rules
// applied anyway so the output stays in vocabulary.
func phonemizeWord(w string) string {
	if isAcronym(w) {
		return spellAcronym(w)
	}
	if !strings.ContainsAny(w, "'-") {
		if out, ok := phonemizeViSyllable(w); ok {
			return out
		}
	}
	if ipa, ok := lookupEn(w); ok {
		return ipa
	}
	return phonemizeVi(w)
}

// phonemizeEnglish routes a word inside an <en> tag: dictionary first, then
// the same light fallback as the plain router.
func phonemizeEnglish(text string) string {
	return phonemizePlain(text)
}

func isAcronym(w string) bool {
	if len(w) < 2 || len(w) > 6 {
		return false
	}
	for i := 0; i < len(w); i++ {
		if w[i] < 'A' || w[i] > 'Z' {
			return false
		}
	}
	return true
}

func spellAcronym(w string) string {
	var b strings.Builder
	for i := 0; i < len(w); i++ {
		if i > 0 {
			b.WriteString(" ")
		}
		b.WriteString(enLetterNames[rune(w[i])])
	}
	return b.String()
}

// phonemizeVi applies the vig2p syllable rules to one word. Hyphenated and
// apostrophe parts are phonemized separately and joined. A part that fails
// the strict rhyme whitelist falls back to the lenient rules, which never
// return empty for a vowel-bearing word, and is counted so the miss shows up
// in the metrics instead of dropping the word.
func phonemizeVi(word string) string {
	parts := strings.FieldsFunc(word, func(r rune) bool { return r == '-' || r == '\'' })
	var b strings.Builder
	for _, p := range parts {
		if p == "" {
			continue
		}
		out, ok := viSyllable(p, true)
		if !ok {
			if viHasVowel(p) {
				lenientWords.Add(1)
				slog.Debug("vig2p: rhyme not in the whitelist, used lenient rules", "word", p)
				out, _ = viSyllable(p, false)
			} else {
				out = viConsonants(p)
			}
		}
		b.WriteString(out)
	}
	return b.String()
}

// viHasVowel reports whether the word contains at least one vowel rune.
func viHasVowel(word string) bool {
	for _, r := range word {
		if viIsVowel(r) {
			return true
		}
	}
	return false
}

// viConsonants maps a vowel-less rune run through the single-consonant table.
func viConsonants(word string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(word) {
		if ipa, ok := viSingle[r]; ok {
			b.WriteString(ipa)
		}
	}
	return b.String()
}

// phonemizeViSyllable parses one syllable strictly and reports ok=false when
// the word is not a clean Vietnamese syllable, so the router can fall through
// to the English dictionary.
func phonemizeViSyllable(word string) (string, bool) { return viSyllable(word, true) }

// viSyllable parses one syllable: onset, nucleus, tone, coda. strict=true
// also requires a legal nucleus pattern and a single legal coda unit, which
// is what routes the word to the Vietnamese rules. strict=false skips both
// checks: a word that fails the whitelist still emits audio through the same
// rules instead of vanishing.
func viSyllable(word string, strict bool) (string, bool) {
	runes := []rune(strings.ToLower(word))
	lower := strings.ToLower(word)
	i := 0
	onset := ""
	for _, o := range viOnsets {
		if strings.HasPrefix(lower, o.orth) {
			onset = o.ipa
			i = len([]rune(o.orth))
			break
		}
	}
	rest := runes[i:]
	// Leading consonants before the first vowel (stray clusters like the
	// "tr" in a failed English word) map through the single table.
	lead := ""
	mv := -1
	for j, r := range rest {
		if viIsVowel(r) {
			mv = j
			break
		}
	}
	if mv < 0 {
		if strict {
			return "", false
		}
		return viConsonants(word), true
	}
	for j := 0; j < mv; j++ {
		ipa, ok := viSingle[rest[j]]
		if !ok {
			if strict {
				return "", false
			}
			continue // lenient: skip the stray consonant
		}
		lead += ipa
	}
	k := mv
	for k < len(rest) && viIsVowel(rest[k]) {
		k++
	}
	nucleus := rest[mv:k]
	coda := rest[k:]
	// Nucleus pattern check on the base sequence.
	var pat strings.Builder
	for _, r := range nucleus {
		pat.WriteRune(viBase(r))
	}
	if strict && !viNucleusPatterns[pat.String()] {
		return "", false
	}
	// Coda must be empty or one valid unit.
	codaStr := string(coda)
	if strict && codaStr != "" && !viCodaUnits[codaStr] {
		return "", false
	}
	tone := ""
	for _, r := range nucleus {
		if t, ok := viTones[r]; ok {
			tone = t
			break
		}
	}
	parts := viNucleus(nucleus, codaStr != "")
	// The tone sits between the vowel and a final glide: giải -> aː↓j.
	toneBefore := false
	if tone != "" && len(parts) > 1 && (parts[len(parts)-1] == "j" || parts[len(parts)-1] == "w") {
		last := parts[len(parts)-1]
		parts = append(parts[:len(parts)-1], tone, last)
		toneBefore = true
	}
	var b strings.Builder
	b.WriteString(onset)
	b.WriteString(lead)
	b.WriteString("ˈ")
	b.WriteString(strings.Join(parts, ""))
	if !toneBefore {
		b.WriteString(tone)
	}
	b.WriteString(viCoda(coda))
	return b.String(), true
}

// viNucleus maps the nucleus runes to IPA. Rules, in the order the model was
// trained on:
//
//   - u/ư become the glides w/y before another vowel; o becomes w before a
//     or e (oa, oe).
//   - a final o/u after a vowel becomes w; a final i/y becomes j, unless the
//     previous vowel was u/ư (it already became the glide).
//   - á and ạ are æ (the trained contrast for cách, mạnh); other a tones
//     stay a.
//   - e/ê is e before a consonant coda, ɛ before a glide or word end
//     (kếch -> e, teo -> ɛ).
//   - a is lengthened to aː before a glide or word end (sao, da, giải).
func viNucleus(nr []rune, hasCoda bool) []string {
	n := len(nr)
	parts := make([]string, 0, n)
	for idx, r := range nr {
		base := viBase(r)
		ipa := viVowels[base]
		last := idx == n-1
		nextVowel := idx+1 < n
		if nextVowel {
			switch base {
			case 'u':
				ipa = "w"
			case 'ư':
				ipa = "y"
			case 'o':
				if nb := viBase(nr[idx+1]); nb == 'a' || nb == 'e' {
					ipa = "w"
				}
			}
		}
		if last && idx > 0 {
			prevGlide := parts[len(parts)-1] == "w" || parts[len(parts)-1] == "y"
			switch base {
			case 'o', 'u':
				if !prevGlide {
					ipa = "w"
				}
			case 'i', 'y':
				if pb := viBase(nr[idx-1]); pb != 'u' && pb != 'ư' {
					ipa = "j"
				}
			}
		}
		if base == 'a' && (r == 'á' || r == 'ạ') {
			ipa = "æ"
		}
		if base == 'e' || base == 'ê' {
			if hasCoda {
				ipa = "e"
			} else if nextVowel || last {
				ipa = "ɛ"
			}
		}
		if base == 'a' && ipa == "a" && (last || (idx+1 < n && viIsGlideLetter(nr[idx+1]))) {
			ipa = "aː"
		}
		parts = append(parts, ipa)
	}
	return parts
}

// viCoda maps the coda runes: nh ng ch as pairs, everything else by the
// single-consonant table. The coda ch is spelled c, the trained form
// (khách -> xˈæ↗c).
func viCoda(s []rune) string {
	var b strings.Builder
	for i := 0; i < len(s); {
		if i+1 < len(s) {
			switch {
			case s[i] == 'n' && s[i+1] == 'h':
				b.WriteString("ɲ")
				i += 2
				continue
			case s[i] == 'n' && s[i+1] == 'g':
				b.WriteString("ŋ")
				i += 2
				continue
			case s[i] == 'c' && s[i+1] == 'h':
				b.WriteString("c")
				i += 2
				continue
			}
		}
		if ipa, ok := viSingle[s[i]]; ok {
			b.WriteString(ipa)
		}
		i++
	}
	return b.String()
}
