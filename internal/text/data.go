// Package text is the Vietnamese text frontend: it turns typed text into the
// spoken form the G2P expects. It runs before the model and never touches
// output audio.
//
// The pipeline is ordered, and the order is load-bearing:
//
//  1. Unicode NFC — so ế is one code point, not ê + a combining accent.
//  2. Units — currency, measurements, percentages. Before dates so 15km/h is
//     not read as a time.
//  3. Dates — dates, times, weekdays, ranges. Before numbers so 2024-2025 is
//     a range and not two numbers joined by a hyphen.
//  4. Acronym + digits — before numbers, so COVID-19 still has digits.
//  5. Numbers — grouped thousands, decimals, bare integers.
//  6. Standalone letters — after numbers, so B in "nhóm máu A và B" is a letter.
//
// The word tables in data/ are copied from NVIDIA NeMo-text-processing
// (Apache-2.0 — see data/NOTICE). Only the data was copied, not the grammar's
// code: the rules that combine the tables live in this package.
package text

import (
	"embed"
	"strconv"
	"strings"
	"sync"
)

//go:embed data
var dataFS embed.FS

// tables holds every loaded TSV, keyed by relative path.
var (
	tablesOnce sync.Once
	pairs      = map[string]map[string]string{}
	triples    = map[string]map[string][2]string{}
	keys       = map[string][]string{}
)

func load() {
	tablesOnce.Do(func() {
		loadAll("numbers/digit.tsv", pairs)
		loadAll("numbers/zero.tsv", pairs)
		loadAll("numbers/teen.tsv", pairs)
		loadAll("numbers/ties.tsv", pairs)
		loadAll("numbers/magnitudes.tsv", pairs)
		loadTriple("numbers/digit_special.tsv", triples)
		loadAll("numbers/quantity_abbr.tsv", pairs)
		loadAll("date/months.tsv", pairs)
		loadAll("date/days.tsv", pairs)
		loadAll("date/year_suffix.tsv", pairs)
		loadAll("measure/base_units.tsv", pairs)
		loadAll("measure/measurements_minimal.tsv", pairs)
		loadAll("measure/prefixes.tsv", pairs)
		loadAll("money/currency.tsv", pairs)
		loadAll("money/per_unit_bases.tsv", pairs)
		loadAll("money/per_unit_non_metric.tsv", pairs)
		loadAll("money/per_unit_prefixes.tsv", pairs)
		loadAll("ordinal/ordinal_exceptions.tsv", pairs)
		loadAll("roman/roman_numerals.tsv", pairs)
		loadKeysInto("roman/key_word.tsv")
		loadAll("time/time_units.tsv", pairs)
		loadAll("fraction/denominator_exceptions.tsv", pairs)
	})
}

// loadAll reads one two-column TSV into the pairs map.
func loadAll(relative string, into map[string]map[string]string) {
	m := map[string]string{}
	for _, row := range readRows(relative) {
		m[row[0]] = row[1]
	}
	into[relative] = m
}

// loadTriple reads one three-column TSV into the triples map.
func loadTriple(relative string, into map[string]map[string][2]string) {
	m := map[string][2]string{}
	for _, row := range readRows(relative) {
		if len(row) >= 3 {
			m[row[0]] = [2]string{row[1], row[2]}
		}
	}
	into[relative] = m
}

func readRows(relative string) [][]string {
	raw, err := dataFS.ReadFile("data/" + relative)
	if err != nil {
		return nil
	}
	var rows [][]string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cols := strings.Split(line, "\t")
		for i := range cols {
			cols[i] = strings.TrimSpace(cols[i])
		}
		if len(cols) >= 2 && cols[0] != "" {
			rows = append(rows, cols)
		}
	}
	return rows
}

// loadPairs reads a two-column TSV into a {key: value} map. Later rows win.
func loadPairs(relative string) map[string]string {
	load()
	if m, ok := pairs[relative]; ok {
		return m
	}
	m := map[string]string{}
	for _, row := range readRows(relative) {
		m[row[0]] = row[1]
	}
	pairs[relative] = m
	return m
}

// loadTriples reads a three-column TSV into {key: (standard, alternative)}.
func loadTriples(relative string) map[string][2]string {
	load()
	if m, ok := triples[relative]; ok {
		return m
	}
	m := map[string][2]string{}
	for _, row := range readRows(relative) {
		if len(row) >= 3 {
			m[row[0]] = [2]string{row[1], row[2]}
		}
	}
	triples[relative] = m
	return m
}

// loadKeysInto reads one first-column TSV into the keys slice. It never
// calls load(), so load() can use it without deadlocking the Once.
func loadKeysInto(relative string) {
	var out []string
	for _, row := range readRows(relative) {
		out = append(out, row[0])
	}
	keys[relative] = out
}

// loadKeys reads only the first column, preserving file order.
func loadKeys(relative string) []string {
	load()
	if k, ok := keys[relative]; ok {
		return k
	}
	loadKeysInto(relative)
	return keys[relative]
}

func pair(relative, key, fallback string) string {
	if v, ok := loadPairs(relative)[key]; ok {
		return v
	}
	return fallback
}

// Named accessors — one per table, so callers do not repeat the path.

func zero() string              { return pair("numbers/zero.tsv", "0", "không") }
func digits() map[string]string { return loadPairs("numbers/digit.tsv") }
func teens() map[string]string  { return loadPairs("numbers/teen.tsv") }
func ties() map[string]string   { return loadPairs("numbers/ties.tsv") }

func magnitudes() map[string]string { return loadPairs("numbers/magnitudes.tsv") }

func specialDigits() map[string][2]string { return loadTriples("numbers/digit_special.tsv") }

func quantityAbbreviations() map[string]string { return loadPairs("numbers/quantity_abbr.tsv") }
func months() map[string]string                { return loadPairs("date/months.tsv") }
func days() map[string]string                  { return loadPairs("date/days.tsv") }
func measurements() map[string]string {
	m := map[string]string{}
	for k, v := range loadPairs("measure/base_units.tsv") {
		m[k] = v
	}
	for k, v := range loadPairs("measure/measurements_minimal.tsv") {
		m[k] = v
	}
	return m
}
func measurePrefixes() map[string]string     { return loadPairs("measure/prefixes.tsv") }
func perUnitNonMetric() map[string]string    { return loadPairs("money/per_unit_non_metric.tsv") }
func ordinalExceptions() map[string]string   { return loadPairs("ordinal/ordinal_exceptions.tsv") }

// Units is the digits 0-9 as words, in order. Callers index it.
func Units() []string {
	d := digits()
	out := make([]string, 10)
	out[0] = zero()
	for i := 1; i <= 9; i++ {
		out[i] = d[strconv.Itoa(i)]
	}
	return out
}
