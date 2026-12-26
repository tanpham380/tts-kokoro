package voices

import "testing"

func TestResolveAcceptsEveryForm(t *testing.T) {
	cases := map[string]string{
		"diem_trinh":              "diem_trinh",
		"alloy":                   "diem_trinh",
		"Diễm Trinh":              "diem_trinh",
		"diễm trinh":              "diem_trinh",
		"vi_diem_trinh":           "diem_trinh",
		"vi_vn_female_diem_trinh": "diem_trinh",
		"female_ngochuyen":        "ngoc_huyen",
		"ngochuyen":               "ngoc_huyen",
		"vi-ngoc-huyen":           "ngoc_huyen",
		"":                        "diem_trinh", // empty falls back to the default
	}
	for in, want := range cases {
		got, err := Resolve(in, "diem_trinh")
		if err != nil {
			t.Errorf("Resolve(%q): %v", in, err)
			continue
		}
		if got != want {
			t.Errorf("Resolve(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestResolveRejectsUnknown(t *testing.T) {
	if _, err := Resolve("nonexistent", "diem_trinh"); err == nil {
		t.Fatal("expected an error for an unknown voice")
	}
}

func TestCatalogueShape(t *testing.T) {
	cat := Catalogue()
	if len(cat) != 14 {
		t.Fatalf("voices = %d, want 14", len(cat))
	}
	first := cat[0]
	for _, key := range []string{"id", "name", "voice_id", "language", "gender", "style"} {
		if _, ok := first[key]; !ok {
			t.Errorf("missing key %q in %v", key, first)
		}
	}
	if first["name"] != "Diễm Trinh" {
		t.Errorf("name = %v", first["name"])
	}
}
