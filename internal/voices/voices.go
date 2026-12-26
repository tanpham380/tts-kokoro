// Package voices is the Vietnamese voice catalogue and the OpenAI voice
// aliases. A voice is not a per-request knob: the engine keeps one runtime
// per voice, and this package turns whatever name a client sends into one of
// the canonical ids.
package voices

import (
	"errors"
	"regexp"
	"strings"
)

// Voice is one voicepack, described well enough to advertise over HTTP.
type Voice struct {
	ID       string `json:"id"`
	Label    string `json:"label"`
	Gender   string `json:"gender"`
	Language string `json:"language"`
	Style    string `json:"style"`
}

// Voices are the canonical ids accepted by kokoro-vietnamese, in display order.
var Voices = []Voice{
	{ID: "diem_trinh", Label: "Diễm Trinh", Gender: "female", Language: "vi-VN", Style: "narration"},
	{ID: "mai_linh", Label: "Mai Linh", Gender: "female", Language: "vi-VN"},
	{ID: "mai_loan", Label: "Mai Loan", Gender: "female", Language: "vi-VN"},
	{ID: "my_yen", Label: "Mỹ Yến", Gender: "female", Language: "vi-VN"},
	{ID: "ngoc_huyen", Label: "Ngọc Huyền", Gender: "female", Language: "vi-VN"},
	{ID: "thuc_trinh", Label: "Thục Trinh", Gender: "female", Language: "vi-VN"},
	{ID: "duc_an", Label: "Đức An", Gender: "male", Language: "vi-VN"},
	{ID: "duc_duy", Label: "Đức Duy", Gender: "male", Language: "vi-VN"},
	{ID: "hung_thinh", Label: "Hùng Thịnh", Gender: "male", Language: "vi-VN"},
	{ID: "manh_dung", Label: "Mạnh Dũng", Gender: "male", Language: "vi-VN"},
	{ID: "phat_tai", Label: "Phát Tài", Gender: "male", Language: "vi-VN"},
	{ID: "thanh_dat", Label: "Thành Đạt", Gender: "male", Language: "vi-VN"},
	{ID: "tuan_ngoc", Label: "Tuấn Ngọc", Gender: "male", Language: "vi-VN"},
	{ID: "storyvert", Label: "Storyvert", Gender: "neutral", Language: "vi-VN", Style: "audiobook"},
}

// OpenAIvoiceAliases are the names OpenAI's tts-1 accepts. They have no
// Vietnamese equivalent, so each is pinned to a voicepack of the matching
// gender; clients that hard-code "alloy" get Vietnamese speech instead of a
// 400.
var OpenAIvoiceAliases = map[string]string{
	"alloy": "diem_trinh", "ash": "duc_an", "ballad": "tuan_ngoc",
	"coral": "mai_linh", "echo": "duc_duy", "fable": "storyvert",
	"marin": "my_yen", "nova": "mai_loan", "onyx": "manh_dung",
	"sage": "ngoc_huyen", "shimmer": "thuc_trinh", "verse": "hung_thinh",
	"cedar": "thanh_dat",
}

// languagePrefixes are accepted as a prefix on a voice id and stripped, e.g.
// vi_diem_trinh. Clients copied from English Kokoro servers send them often.
// The composite forms (vi_vn_female_) come first so the longest match wins.
var languagePrefixes = []string{
	"vi_vn_female_", "vi_vn_male_", "vi_vn_",
	"vn_female_", "vn_male_", "vn_",
	"vi_female_", "vi_male_", "vi_", "v_",
	"female_", "male_",
}

// ErrVoice reports a voice name that cannot be resolved.
var ErrVoice = errors.New("unknown voice")

var nonAlnum = regexp.MustCompile(`[^a-z0-9]`)

func normalise(name string) string {
	return strings.NewReplacer("-", "_", " ", "_").
		Replace(strings.ToLower(strings.TrimSpace(name)))
}

func clean(s string) string {
	return nonAlnum.ReplaceAllString(strings.ToLower(s), "")
}

// Resolve maps any accepted name to a canonical voice id. It accepts a
// canonical id, an OpenAI alias, a label, composite prefixes such as
// vi_vn_female_, and separator-free matches such as ngochuyen.
func Resolve(name, defaultVoice string) (string, error) {
	candidate := normalise(name)
	if candidate == "" {
		return normalise(defaultVoice), nil
	}

	if id, ok := byID(candidate); ok {
		return id, nil
	}
	if target, ok := OpenAIvoiceAliases[candidate]; ok {
		return target, nil
	}
	for _, v := range Voices {
		if normalise(v.Label) == candidate {
			return v.ID, nil
		}
	}

	stripped := candidate
	for _, p := range languagePrefixes {
		if strings.HasPrefix(stripped, p) {
			stripped = stripped[len(p):]
			break
		}
	}
	if id, ok := byID(stripped); ok {
		return id, nil
	}
	if target, ok := OpenAIvoiceAliases[stripped]; ok {
		return target, nil
	}
	for _, v := range Voices {
		if normalise(v.Label) == stripped {
			return v.ID, nil
		}
	}

	target := clean(candidate)
	for _, v := range Voices {
		id := clean(v.ID)
		if target == id || strings.HasSuffix(target, id) {
			return v.ID, nil
		}
	}
	for alias, id := range OpenAIvoiceAliases {
		if target == alias || strings.HasSuffix(target, alias) {
			return id, nil
		}
	}
	return "", ErrVoice
}

func byID(id string) (string, bool) {
	for _, v := range Voices {
		if v.ID == id {
			return v.ID, true
		}
	}
	return "", false
}

// ByID finds a voice by canonical id.
func ByID(id string) (Voice, bool) {
	for _, v := range Voices {
		if v.ID == id {
			return v, true
		}
	}
	return Voice{}, false
}

// Describe is the JSON shape used by /v1/voices.
func Describe(v Voice) map[string]any {
	return map[string]any{
		"id":       v.ID,
		"name":     v.Label,
		"voice_id": v.ID,
		"language": v.Language,
		"gender":   v.Gender,
		"style":    v.Style,
	}
}

// Catalogue is the full /v1/voices payload.
func Catalogue() []map[string]any {
	out := make([]map[string]any, 0, len(Voices))
	for _, v := range Voices {
		out = append(out, Describe(v))
	}
	return out
}
