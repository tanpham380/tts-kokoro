package text

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Currency, unit and percentage patterns. The number inside a unit is read
// by ReadNumberToken, so 50.000đ is fifty thousand đồng and not fifty point
// zero-zero-zero. A rate (km/h) reads as "... trên giờ".
const numPat = `\d+(?:[.,]\d+)*`

var (
	vndPrefixRe    = regexp.MustCompile(`(?i)\bVND\s+(` + numPat + `)\b`)
	vndTrailingRe  = regexp.MustCompile(`(?i)\b(` + numPat + `)\s+VND\b`)
	usdPrefixRe    = regexp.MustCompile(`(?i)\bUSD\s+(` + numPat + `)\b`)
	usdTrailingRe  = regexp.MustCompile(`(?i)\b(` + numPat + `)\s+USD\b`)
	vndSuffixRe    = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*đ`)
	kSuffixRe      = regexp.MustCompile(`(?i)\b(` + numPat + `)k\b`)
	percentRangeRe = regexp.MustCompile(`\b(` + numPat + `)\s*[-–—]\s*(` + numPat + `)\s*%`)
	percentRe      = regexp.MustCompile(`\b(` + numPat + `)\s*%`)
	kmPerHourRe    = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*km/h\b`)
	kmOnlyRe       = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*km\b`)
	kgRe           = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*kg\b`)
	cmRe           = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*cm\b`)
	mmRe           = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*mm\b`)
	m2Re           = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*m2\b`)
	m3Re           = regexp.MustCompile(`(?i)\b(` + numPat + `)\s*m3\b`)
)

const km = "ki lô mét"

func withSuffix(suffix string, m []string) string {
	return ReadNumberToken(m[1]) + " " + suffix
}

// replaceVndSuffix expands every "50.000đ" into words. It walks the matches
// by index because the boundary after đ cannot be expressed in Go regexp:
// đ is not an ASCII word character, so \b never fires there. A match only
// counts when the rune after đ is not a letter or digit, so "50.000đồng"
// stays untouched.
func replaceVndSuffix(text string) string {
	var out strings.Builder
	last := 0
	for _, loc := range vndSuffixRe.FindAllStringSubmatchIndex(text, -1) {
		end := loc[1]
		if end < len(text) {
			r, _ := utf8.DecodeRuneInString(text[end:])
			if unicode.IsLetter(r) || unicode.IsDigit(r) {
				continue
			}
		}
		out.WriteString(text[last:loc[0]])
		out.WriteString(withSuffix("đồng", vndSuffixRe.FindStringSubmatch(text[loc[0]:loc[1]])))
		last = end
	}
	out.WriteString(text[last:])
	return out.String()
}

func prefixed(prefixKey, unitKey, fallback string) string {
	prefix := measurePrefixes()[prefixKey]
	unit := measurements()[unitKey]
	if prefix == "" && unit == "" {
		return fallback
	}
	return strings.TrimSpace(prefix + " " + unit)
}

// ConvertUnits expands currency, measurements and percentages into words. It
// runs before ConvertDates so 15km/h is not mistaken for a time and 3-5% is
// not mistaken for a date range.
func ConvertUnits(text string) string {
	if text == "" {
		return ""
	}
	perHour := perUnitNonMetric()["/giờ"]
	if perHour == "" {
		perHour = "trên giờ"
	}
	percent := measurements()["%"]
	if percent == "" {
		percent = "phần trăm"
	}
	thousand := quantityAbbreviations()["k"]
	if thousand == "" {
		thousand = "nghìn"
	}

	text = vndPrefixRe.ReplaceAllStringFunc(text, func(m string) string {
		return ReadNumberToken(vndPrefixRe.FindStringSubmatch(m)[1]) + " đồng"
	})
	text = usdPrefixRe.ReplaceAllStringFunc(text, func(m string) string {
		return ReadNumberToken(usdPrefixRe.FindStringSubmatch(m)[1]) + " đô la"
	})
	text = vndTrailingRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix("đồng", vndTrailingRe.FindStringSubmatch(m))
	})
	text = usdTrailingRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix("đô la", usdTrailingRe.FindStringSubmatch(m))
	})
	// The trailing \b of vndSuffixRe is unreliable in Go: đ is not an ASCII
	// word character, so \b never matches after it. Replace by index and
	// check the next rune by hand instead.
	text = replaceVndSuffix(text)
	text = kSuffixRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(thousand, kSuffixRe.FindStringSubmatch(m))
	})
	text = percentRangeRe.ReplaceAllStringFunc(text, func(m string) string {
		g := percentRangeRe.FindStringSubmatch(m)
		return ReadNumberToken(g[1]) + " đến " + ReadNumberToken(g[2]) + " phần trăm"
	})
	text = percentRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(percent, percentRe.FindStringSubmatch(m))
	})
	text = kmPerHourRe.ReplaceAllStringFunc(text, func(m string) string {
		return ReadNumberToken(kmPerHourRe.FindStringSubmatch(m)[1]) + " " + km + " " + perHour
	})
	text = kmOnlyRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(km, kmOnlyRe.FindStringSubmatch(m))
	})
	text = kgRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(prefixed("k", "g", "ki lô gam"), kgRe.FindStringSubmatch(m))
	})
	text = cmRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(prefixed("c", "m", "xăng ti mét"), cmRe.FindStringSubmatch(m))
	})
	text = mmRe.ReplaceAllStringFunc(text, func(m string) string {
		return withSuffix(prefixed("m", "m", "mi li mét"), mmRe.FindStringSubmatch(m))
	})
	text = m2Re.ReplaceAllStringFunc(text, func(m string) string {
		suffix := measurements()["m2"]
		if suffix == "" {
			suffix = "mét vuông"
		}
		return withSuffix(suffix, m2Re.FindStringSubmatch(m))
	})
	return m3Re.ReplaceAllStringFunc(text, func(m string) string {
		suffix := measurements()["m3"]
		if suffix == "" {
			suffix = "mét khối"
		}
		return withSuffix(suffix, m3Re.FindStringSubmatch(m))
	})
}
