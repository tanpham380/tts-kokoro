package text

import (
	"regexp"
	"strconv"
	"strings"
)

// Scale words for each group of three digits, least significant first.
var scaleKeys = []string{"", "thousand", "million", "billion", "trillion", "quadrillion"}

// The filler word between a hundreds group and a unit below ten. magnitudes
// says "linh" (southern); this project reads "lẻ" (northern) and the tests
// pin it. The table stays byte-identical to upstream, so the preference
// lives here.
const filler = "lẻ"

func scales() []string {
	m := magnitudes()
	out := make([]string, len(scaleKeys))
	for i, k := range scaleKeys {
		out[i] = m[k]
	}
	return out
}

func readTens(n int) string {
	units := Units()
	if n < 10 {
		return units[n]
	}
	if w, ok := teens()[strconv.Itoa(n)]; ok {
		return w
	}
	tens, unit := n/10, n%10
	head := ties()[strconv.Itoa(tens)]
	if unit == 0 {
		return head
	}
	// 1/4/5 have a different form after "mươi": mốt, tư, lăm.
	if sp, ok := specialDigits()[strconv.Itoa(unit)]; ok {
		return head + " " + sp[1]
	}
	return head + " " + units[unit]
}

// readGroup reads 0..999. full forces the hundreds and the filler, which is
// what keeps 1000001 as "một triệu không trăm lẻ một".
func readGroup(n int, full bool) string {
	units := Units()
	hundred := magnitudes()["hundred"]
	if hundred == "" {
		hundred = "trăm"
	}
	hundreds, rest := n/100, n%100
	var parts []string
	if hundreds > 0 || full {
		parts = append(parts, units[hundreds]+" "+hundred)
	}
	if rest == 0 {
		return strings.Join(parts, " ")
	}
	if rest < 10 {
		if hundreds > 0 || full {
			parts = append(parts, filler)
		}
		parts = append(parts, units[rest])
		return strings.Join(parts, " ")
	}
	parts = append(parts, readTens(rest))
	return strings.Join(parts, " ")
}

// IntToWords reads an integer as natural Vietnamese words.
func IntToWords(n int) string {
	if n == 0 {
		return zero()
	}
	if n < 0 {
		return "âm " + IntToWords(-n)
	}
	var groups []int
	for n > 0 {
		groups = append(groups, n%1000)
		n /= 1000
	}
	sc := scales()
	var parts []string
	for i := len(groups) - 1; i >= 0; i-- {
		g := groups[i]
		if g == 0 {
			continue
		}
		scale := ""
		if i < len(sc) {
			scale = sc[i]
		}
		// Only the leading group may drop its hundreds and the filler.
		full := i != len(groups)-1
		words := readGroup(g, full)
		if scale != "" {
			words = words + " " + scale
		}
		parts = append(parts, words)
	}
	return strings.Join(parts, " ")
}

// DigitsToWords reads a digit string one digit at a time.
func DigitsToWords(s string) string {
	units := Units()
	var out []string
	for _, c := range s {
		if c >= '0' && c <= '9' {
			out = append(out, units[int(c-'0')])
		}
	}
	return strings.Join(out, " ")
}

// OrdinalToWords reads an ordinal (4 -> tư, for thứ tư).
func OrdinalToWords(n int) string {
	if w, ok := ordinalExceptions()[strconv.Itoa(n)]; ok {
		return w
	}
	return IntToWords(n)
}

func readDecimal(whole, fraction string) string {
	head := IntToWords(atoi(whole))
	var tail string
	if len(fraction) <= 2 && !strings.HasPrefix(fraction, "0") {
		tail = IntToWords(atoi(fraction))
	} else {
		tail = DigitsToWords(fraction)
	}
	return head + " phẩy " + tail
}

func atoi(s string) int {
	n, _ := strconv.Atoi(s)
	return n
}

func stripGrouping(s string) string {
	return strings.NewReplacer(".", "", ",", "").Replace(s)
}

// Grouping patterns: a dot (or comma) followed by exactly three digits,
// repeated, is a thousands separator. 50.000 and 1.234.567 match; 3.14 does
// not. One separator is enough, so this is a fullmatch on the token, not a
// count of separators.
var (
	thousandsDotRe   = regexp.MustCompile(`^\d{1,3}(?:\.\d{3})+$`)
	thousandsCommaRe = regexp.MustCompile(`^\d{1,3}(?:,\d{3})+$`)
)

// ReadNumberToken reads one numeric token that may contain grouping or a
// decimal point. 50.000 -> năm mươi nghìn; 3,14 -> ba phẩy mười bốn;
// 0901234567 -> digit by digit.
func ReadNumberToken(token string) string {
	token = strings.TrimSpace(token)
	if token == "" {
		return ""
	}
	if thousandsDotRe.MatchString(token) || thousandsCommaRe.MatchString(token) {
		return IntToWords(atoi(stripGrouping(token)))
	}
	switch {
	case strings.Contains(token, ","):
		whole, fraction, _ := strings.Cut(token, ",")
		return readDecimal(whole, fraction)
	case strings.Contains(token, "."):
		whole, fraction, _ := strings.Cut(token, ".")
		return readDecimal(whole, fraction)
	case len(token) > 1 && token[0] == '0':
		return DigitsToWords(token)
	default:
		return IntToWords(atoi(token))
	}
}

// ConvertNumbers expands every numeric expression in text into words.
// Order is fixed: grouped thousands, then decimals, then bare integers.
func ConvertNumbers(text string) string {
	if text == "" {
		return ""
	}
	var out strings.Builder
	i := 0
	for i < len(text) {
		c := text[i]
		if c < '0' || c > '9' || (i > 0 && isNumBound(text[i-1])) {
			out.WriteByte(c)
			i++
			continue
		}
		// Extract the maximal numeric token.
		j := i
		for j < len(text) && (isDigit(text[j]) || text[j] == '.' || text[j] == ',') {
			// A separator only belongs to the token when a digit follows.
			if (text[j] == '.' || text[j] == ',') && (j+1 >= len(text) || !isDigit(text[j+1])) {
				break
			}
			j++
		}
		// Stop before a trailing separator with no digits after it.
		token := text[i:j]
		out.WriteString(ReadNumberToken(token))
		i = j
	}
	return out.String()
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

func isNumBound(c byte) bool {
	return isDigit(c) || c == '.' || c == ','
}
