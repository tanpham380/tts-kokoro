package text

import "testing"

func TestIntToWords(t *testing.T) {
	cases := map[int]string{
		0:       "không",
		-5:      "âm năm",
		1:       "một",
		10:      "mười",
		16:      "mười sáu",
		20:      "hai mươi",
		21:      "hai mươi mốt",
		24:      "hai mươi tư",
		25:      "hai mươi lăm",
		40:      "bốn mươi",
		100:     "một trăm",
		101:     "một trăm lẻ một",
		1000:    "một nghìn",
		1001:    "một nghìn không trăm lẻ một",
		1000001: "một triệu không trăm lẻ một",
	}
	for n, want := range cases {
		if got := IntToWords(n); got != want {
			t.Errorf("IntToWords(%d) = %q, want %q", n, got, want)
		}
	}
}

func TestDigitsToWords(t *testing.T) {
	if got := DigitsToWords("01"); got != "không một" {
		t.Errorf("got %q", got)
	}
	want := "không chín không một hai ba bốn năm sáu bảy"
	if got := DigitsToWords("0901234567"); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestOrdinalToWords(t *testing.T) {
	if got := OrdinalToWords(4); got != "tư" {
		t.Errorf("got %q", got)
	}
	if got := OrdinalToWords(2); got != "hai" {
		t.Errorf("got %q", got)
	}
}

func TestConvertNumbers(t *testing.T) {
	cases := map[string]string{
		"1.234.567": "một triệu hai trăm ba mươi tư nghìn năm trăm sáu mươi bảy",
		"3.14":      "ba phẩy mười bốn",
		"0.05":      "không phẩy không năm",
		"01":        "không một",
		"50.000":    "năm mươi nghìn",
		"3,14":      "ba phẩy mười bốn",
	}
	for in, want := range cases {
		if got := ConvertNumbers(in); got != want {
			t.Errorf("ConvertNumbers(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestConvertDates(t *testing.T) {
	cases := map[string]string{
		"01/05/2001":     "ngày mùng một tháng năm năm hai nghìn không trăm lẻ một",
		"ngày 20/10/2026": "ngày hai mươi tháng mười năm hai nghìn không trăm hai mươi sáu",
		"25/13/2020":     "25/13/2020",
		"15:30":          "mười lăm giờ ba mươi phút",
		"12h30":          "mười hai giờ ba mươi phút",
		"7g05":           "bảy giờ năm phút",
		"2024-2025":      "hai nghìn không trăm hai mươi tư đến hai nghìn không trăm hai mươi lăm",
		"thứ 4":          "thứ tư",
		"thứ 2":          "thứ hai",
	}
	for in, want := range cases {
		if got := ConvertDates(in); got != want {
			t.Errorf("ConvertDates(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestConvertUnits(t *testing.T) {
	cases := map[string]string{
		"50.000đ":  "năm mươi nghìn đồng",
		"VND 100":  "một trăm đồng",
		"15%":      "mười lăm phần trăm",
		"120km/h":  "một trăm hai mươi ki lô mét trên giờ",
		"100k":     "một trăm nghìn",
	}
	for in, want := range cases {
		if got := ConvertUnits(in); got != want {
			t.Errorf("ConvertUnits(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestFixStandaloneLetters(t *testing.T) {
	cases := map[string]string{
		"khoa Y":     "khoa i",
		"vitamin C":  "vitamin xê",
		"nhóm máu A và B": "nhóm máu a và bê",
		"yêu quý":    "yêu quý",
	}
	for in, want := range cases {
		if got := FixStandaloneLetters(in); got != want {
			t.Errorf("FixStandaloneLetters(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSplitAcronymNumbers(t *testing.T) {
	if got := SplitAcronymNumbers("COVID-19"); got != "COVID 19" {
		t.Errorf("got %q", got)
	}
}

func TestNormalizeEndToEnd(t *testing.T) {
	// The frontend turns typed text into spoken form; English input is left
	// alone beyond NFC and whitespace.
	if got := Normalize("Tôi có 50.000đ", "vi"); got == "" {
		t.Error("empty output")
	}
	if got := Normalize("hello   world", "en"); got != "hello world" {
		t.Errorf("got %q", got)
	}
}
