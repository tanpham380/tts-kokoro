package text

import (
	"regexp"
	"strconv"
	"strings"
)

// Date, time and range patterns. Each is anchored so it cannot swallow a
// neighbouring number. The replacement re-adds the words it consumed (ngày,
// tháng, năm) so a caller that already wrote "ngày 20/10" does not end up
// with "ngày ngày".
var (
	dateFullRe   = regexp.MustCompile(`(?i)\b(?:ngày\s+)?([0-3]?\d)[/-]([01]?\d)[/-](\d{4})\b`)
	dateShortRe  = regexp.MustCompile(`(?i)\b(?:ngày\s+)?([0-3]?\d)[/-]([01]?\d)\b`)
	timeRe       = regexp.MustCompile(`(?i)\b([0-2]?\d)\s*[:hg]\s*([0-5]\d)\b`)
	hourOnlyRe   = regexp.MustCompile(`(?i)\b([0-2]?\d)\s*(?:giờ|h)\b`)
	yearRangeRe  = regexp.MustCompile(`\b(1\d{3}|20\d{2})\s*[-–—]\s*(1\d{3}|20\d{2})\b`)
	numberRangeRe = regexp.MustCompile(`\b(\d{1,3})\s*[-–—]\s*(\d{1,3})\b`)
	weekdayRe    = regexp.MustCompile(`(?i)\bthứ\s+([1-7])\b`)
)

func dayWord(day int) string {
	word, ok := days()[strconv.Itoa(day)]
	if !ok {
		word = IntToWords(day)
	}
	if day >= 1 && day <= 9 {
		return "mùng " + word
	}
	return word
}

func monthWord(month int) string {
	if w, ok := months()[strconv.Itoa(month)]; ok {
		return w
	}
	return IntToWords(month)
}

// ConvertDates expands dates, times, weekdays and ranges into words. It runs
// before ConvertNumbers so 2024-2025 becomes a range rather than two numbers
// joined by a hyphen.
func ConvertDates(text string) string {
	if text == "" {
		return ""
	}
	text = dateFullRe.ReplaceAllStringFunc(text, func(m string) string {
		g := dateFullRe.FindStringSubmatch(m)
		day, month, year := atoi(g[1]), atoi(g[2]), atoi(g[3])
		if day < 1 || day > 31 || month < 1 || month > 12 {
			return m
		}
		return "ngày " + dayWord(day) + " tháng " + monthWord(month) + " năm " + IntToWords(year)
	})
	// Short date: not followed by /-digit (that is the full-date case).
	text = replaceWithLookahead(dateShortRe, text, func(m []string) string {
		day, month := atoi(m[1]), atoi(m[2])
		if day < 1 || day > 31 || month < 1 || month > 12 {
			return m[0]
		}
		return "ngày " + dayWord(day) + " tháng " + monthWord(month)
	})
	text = timeRe.ReplaceAllStringFunc(text, func(m string) string {
		g := timeRe.FindStringSubmatch(m)
		hour, minute := atoi(g[1]), atoi(g[2])
		if hour > 23 {
			return m
		}
		if minute == 0 {
			return IntToWords(hour) + " giờ"
		}
		return IntToWords(hour) + " giờ " + IntToWords(minute) + " phút"
	})
	text = hourOnlyRe.ReplaceAllStringFunc(text, func(m string) string {
		g := hourOnlyRe.FindStringSubmatch(m)
		hour := atoi(g[1])
		if hour > 23 {
			return m
		}
		return IntToWords(hour) + " giờ"
	})
	text = yearRangeRe.ReplaceAllStringFunc(text, func(m string) string {
		g := yearRangeRe.FindStringSubmatch(m)
		return IntToWords(atoi(g[1])) + " đến " + IntToWords(atoi(g[2]))
	})
	text = numberRangeRe.ReplaceAllStringFunc(text, func(m string) string {
		g := numberRangeRe.FindStringSubmatch(m)
		return IntToWords(atoi(g[1])) + " đến " + IntToWords(atoi(g[2]))
	})
	return weekdayRe.ReplaceAllStringFunc(text, func(m string) string {
		g := weekdayRe.FindStringSubmatch(m)
		return "thứ " + OrdinalToWords(atoi(g[1]))
	})
}

var _ = strings.TrimSpace

// replaceWithLookahead applies repl to every match of re whose match is not
// immediately followed by a digit or separator, mimicking Python's
// negative lookahead (?![/-]\d).
func replaceWithLookahead(re *regexp.Regexp, text string, repl func([]string) string) string {
	var out strings.Builder
	last := 0
	for _, loc := range re.FindAllStringSubmatchIndex(text, -1) {
		end := loc[1]
		if end < len(text) && (text[end] == '/' || text[end] == '-' || (text[end] >= '0' && text[end] <= '9')) {
			continue
		}
		out.WriteString(text[last:loc[0]])
		out.WriteString(repl(re.FindStringSubmatch(text[loc[0]:loc[1]])))
		last = end
	}
	out.WriteString(text[last:])
	return out.String()
}
