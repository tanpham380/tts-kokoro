package inference

import (
	"strings"
	"testing"
)

// vocab178set is the model's single-rune vocabulary from config.json
// (n_token 178), shared with the phonemizer's dictionary filter. Every rune
// the phonemizer emits must be in it, or the decoder's vocab filter drops it
// and dropped_phonemes stops being 0.
var vocab178set = func() map[rune]bool {
	m := make(map[rune]bool, len(vocab178))
	for _, r := range vocab178 {
		m[r] = true
	}
	return m
}()

// sentences covers all six tones, the four documented contrasts, closed
// syllables -p/-t/-c/-ch, the gi/qu exceptions, and Vietnamese-English
// mixing. No digits: the normalize layer verbalizes numbers before the
// phonemizer sees them.
var sentences = []string{
	"Xin chào các bạn",
	"Hôm nay trời rất đẹp",
	"Tôi đang học tiếng Việt",
	"Một hai ba bốn năm sáu",
	"Mạnh thường quân và yếu nhân",
	"Trước chước sau trước",
	"Trúng chúng trị chị trắc chắc",
	"Số xố sử xử sếp xếp",
	"Giải dải gì dì gia da",
	"Tường thường tơ thơ",
	"Cách kếch mạnh mệnh lạnh lệnh",
	"Bạch bệch cành kềnh ngách nghếch",
	"Đanh đênh gành ghềnh",
	"Tường nhà khách thường nhà khách",
	"Sinh xinh sao xao teo theo",
	"Giá cổ phiếu tăng từ không chấm không",
	"Hãy gửi email đến hỗ trợ",
	"Phần mềm mở nhanh",
	"Cốc cà phê đá",
	"Bà con anh em",
	"Quốc gia khách quan",
	"Thường ngày đường phố",
	"Nghĩa là những việc",
	"Không có học sinh giáo viên",
	"Thầy giáo trường học sinh viên",
	"Điện thoại quốc hội",
	"Ma má mả mã mạ mà",
	"A ă â e ê o ô ơ u ư i y",
	"Ú ỳ ý ỵ",
	"Ổ ỡ ở ợ",
	"Sáu bảy tám chín mười",
	"Cha mẹ đi chợ",
	"Xe buýt đến trễ",
	"Con chó chạy nhanh",
	"Hoa đỏ tươi",
	"Quả xanh chín",
	"Tiếng Việt rất hay",
	"Đường về quê xa",
	"Mưa nhỏ rơi",
	"Gió thổi qua hiên",
	"Trăng sáng giữa trời",
	"Sông chảy về đông",
	"Núi cao mây trắng",
	"Rừng xanh thẳm",
	"Biển xanh xanh",
	"Chim hót líu lo",
	"Mèo bắt chuột",
	"Gà gáy sáng",
	"Bò gặm cỏ",
	"Vịt bơi trong nước",
	"server docker streaming",
	"API PDF GPU",
	"iPhone với server",
	"mở docker chạy streaming",
	"team start heart don't",
	"email support example",
	"computer keyboard mouse",
	"cloud model train data",
	"code test hello world",
	"internet website app",
	"python go lang",
	"TP.HCM thành phố",
	"email đến support",
	"docker compose lên",
	"Hãy gửi <en>email</en> đến <en>support</en>",
	"<en>server</en> chạy <en>docker</en>",
	"API là <en>PDF</en>",
}

func TestVig2pDroppedPhonemesZero(t *testing.T) {
	p := NewVig2pPhonemizer()
	for _, s := range sentences {
		out, err := p.Phonemize(s)
		if err != nil {
			t.Errorf("Phonemize(%q): %v", s, err)
			continue
		}
		for _, r := range out {
			if !vocab178set[r] {
				t.Errorf("out of vocab %q (%U) in %q -> %q", r, r, s, out)
			}
		}
	}
}

// documented pairs come from the Kokoro-Vietnamese frontend notes
// (improve_phoneme.md): the contrasts and tones the model was trained on.
func TestVig2pDocumentedPairs(t *testing.T) {
	p := NewVig2pPhonemizer()
	cases := map[string]string{
		"tường":  "tˈyə↘ŋ",
		"thường": "θˈyə↘ŋ",
		"nhà":    "ɲˈaː↘",
		"khách":  "xˈæ↗c",
		"trước":  "ʈʂˈyə↗c",
		"chước":  "ʧˈyə↗c",
		"mạnh":   "mˈæʔ↓ɲ",
		"mệnh":   "mˈeʔ↓ɲ",
		"sinh":   "ʂˈiɲ",
		"xinh":   "sˈiɲ",
		"giải":   "ʝˈaː↓j",
		"dải":    "zˈaː↓j",
		"gia":    "ʝˈaː",
		"da":     "zˈaː",
		"sao":    "ʂˈaːw",
		"xao":    "sˈaːw",
		"cách":   "kˈæ↗c",
		"kếch":   "kˈe↗c",
		"số":     "ʂˈo↗",
		"xố":     "sˈo↗",
		"teo":    "tˈɛw",
		"theo":   "θˈɛw",
		"team":   "tˈim",
		"start":  "stˈɑɹt",
		"style":  "stˈIl",
		"heart":  "hˈɑɹt",
		"don't":  "dˈOnt",
	}
	for in, want := range cases {
		got, err := p.Phonemize(in)
		if err != nil {
			t.Errorf("Phonemize(%q): %v", in, err)
			continue
		}
		if got != want {
			t.Errorf("Phonemize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestVig2pSixTones(t *testing.T) {
	p := NewVig2pPhonemizer()
	cases := map[string]string{
		"ma": "mˈaː",   // ngang: no mark
		"mà": "mˈaː↘",  // huyền
		"má": "mˈæ↗",   // sắc
		"mả": "mˈaː↓",  // hỏi
		"mã": "mˈaːʔ↗", // ngã
		"mạ": "mˈæʔ↓",  // nặng
	}
	for in, want := range cases {
		got, _ := p.Phonemize(in)
		if got != want {
			t.Errorf("Phonemize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestVig2pContrasts(t *testing.T) {
	p := NewVig2pPhonemizer()
	pairs := [][2]string{
		{"tường", "thường"},
		{"trước", "chước"},
		{"số", "xố"},
		{"giải", "dải"},
		{"da", "ra"},
		{"gia", "da"},
	}
	for _, pr := range pairs {
		a, _ := p.Phonemize(pr[0])
		b, _ := p.Phonemize(pr[1])
		if a == b {
			t.Errorf("contrast collapsed: %q and %q both %q", pr[0], pr[1], a)
		}
	}
}

func TestVig2pEnglishTags(t *testing.T) {
	p := NewVig2pPhonemizer()
	got, err := p.Phonemize("Hãy gửi <en>email</en> đến <en>support</en>")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "imˌAl") || !strings.Contains(got, "ɔɹt") {
		t.Errorf("English tags not routed to the dictionary: %q", got)
	}
	if strings.Contains(got, "<en>") {
		t.Errorf("tags leaked into the output: %q", got)
	}
}

// The real words from the official us_gold dictionary plus the override
// file. streaming must keep its ɹ, app its æ.
func TestVig2pRealEnglishWords(t *testing.T) {
	p := NewVig2pPhonemizer()
	cases := map[string]string{
		"streaming": "ɹ",
		"app":       "æ",
	}
	for word, wantRune := range cases {
		got, err := p.Phonemize(word)
		if err != nil {
			t.Errorf("Phonemize(%q): %v", word, err)
			continue
		}
		if !strings.Contains(got, wantRune) {
			t.Errorf("Phonemize(%q) = %q, missing %q", word, got, wantRune)
		}
	}
	for _, word := range []string{"video", "laptop", "database", "payment", "support", "example", "server", "docker", "iphone"} {
		got, err := p.Phonemize(word)
		if err != nil {
			t.Errorf("Phonemize(%q): %v", word, err)
			continue
		}
		if got == "" {
			t.Errorf("Phonemize(%q) empty", word)
		}
		for _, r := range got {
			if !vocab178set[r] {
				t.Errorf("Phonemize(%q) = %q, out of vocab %q", word, got, r)
			}
		}
	}
}

// noSwallowWords covers every hard Vietnamese rhyme: the ưi of gửi/ngửi, the
// yêu/iêu of yếu/phiếu/chiều/nhiều/hiểu/tiêu, the ươi of người/mười/cười, the
// uôi of buổi/cuối/muối, the ươu of rượu/hươu/cừu, the ưu of lưu/cứu, the oai
// of ngoài/thoại/khoai, the oay of xoay, the uyê of chuyện/nguyên/tuyệt/khuyên,
// the uya of khuya, the uyu of khuỷu, the ây of cây/máy/thấy/thây, the êu of
// kêu/thêu, plus every coda (-m -n -ng -nh -p -t -c -ch) and every monophthong.
// Each word must emit audio and the whitelist must not miss any of them.
var noSwallowWords = []string{
	"gửi", "ngửi", "yếu", "phiếu", "chiều", "nhiều", "hiểu", "tiêu",
	"người", "mười", "cười", "buổi", "cuối", "muối", "tối", "nôi", "môi", "trôi", "cõi", "mọi",
	"chuyện", "nguyên", "tuyệt", "khuyên", "rượu", "hươu", "cừu", "lưu", "cứu",
	"ngoài", "thoại", "xoay", "khoai", "khuya", "khuỷu", "giữa", "mưa",
	"cây", "máy", "thấy", "thây", "kêu", "thêu",
	"sao", "xao", "teo", "theo", "mai", "tay", "mau", "tỏi", "lui", "tuy", "qua", "tia",
	"kiệt", "yên", "hoa", "khoé", "cuốc", "đâu", "cấu",
	"tam", "an", "ang", "anh", "cắp", "át", "ách", "khách",
	"mạnh", "mệnh", "cách", "kếch", "giá", "má", "mạ", "ma", "mà", "mả", "mã",
	"tường", "thường", "trước", "chước", "sinh", "xinh", "số", "xố", "giải", "dải", "gia", "da",
	"đô", "mơ", "mân", "ắt", "kê", "kè", "to", "đội", "gì", "ví", "bì",
}

func TestVig2pNoSwallowedWords(t *testing.T) {
	p := NewVig2pPhonemizer()
	before := p.DroppedWords()
	for _, w := range noSwallowWords {
		got, err := p.Phonemize(w)
		if err != nil {
			t.Errorf("Phonemize(%q): %v", w, err)
			continue
		}
		if got == "" {
			t.Errorf("Phonemize(%q) empty: word swallowed", w)
			continue
		}
		for _, r := range got {
			if !vocab178set[r] {
				t.Errorf("Phonemize(%q) = %q, out of vocab %q", w, got, r)
			}
		}
	}
	if after := p.DroppedWords(); after != before {
		t.Errorf("lenient fallback used for %d word(s): the rhyme whitelist is incomplete", after-before)
	}
	// The whole list as one sentence must yield exactly one output token per
	// input word: no word may collapse into its neighbour or vanish.
	joined, err := p.Phonemize(strings.Join(noSwallowWords, " "))
	if err != nil {
		t.Fatal(err)
	}
	if got := len(strings.Fields(joined)); got != len(noSwallowWords) {
		t.Errorf("sentence produced %d tokens for %d words: %q", got, len(noSwallowWords), joined)
	}
}

func TestVig2pAcronyms(t *testing.T) {
	p := NewVig2pPhonemizer()
	got, _ := p.Phonemize("API PDF GPU")
	want := "A pi I pi di ɛf ʤi pi ju"
	if got != want {
		t.Errorf("Phonemize(%q) = %q, want %q", "API PDF GPU", got, want)
	}
}

func TestVig2pEmpty(t *testing.T) {
	p := NewVig2pPhonemizer()
	if _, err := p.Phonemize("   "); err == nil {
		t.Error("empty input must error")
	}
}
