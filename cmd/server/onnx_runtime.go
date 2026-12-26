//go:build onnx

// This file is the server-side wiring of the real decode path, built only
// with -tags onnx and the onnxruntime shared library present. The model
// loading and the session itself live in internal/modelload so the server and
// the experiment tools share one loader.
//
// It is NOT covered by the fake-backend test suite (the repo rule: tests run
// with the fake, never with ONNX or cgo). The I/O contract it implements is
// pinned and tested in internal/inference/onnx.go.
//
// Three inputs the loader makes and one it does not:
//   - config.json carries the vocab (rune -> id). Loaded by modelload.
//   - voicepacks/*.pt carry one [512, 1, 256] float32 tensor per voice. The
//     .pt is a zip; the tensor data is the largest entry, read as float32 LE
//     and reshaped to [rows, 256].
//   - the phonemizer is pure Go: inference.Vig2pPhonemizer applies the vig2p
//     syllable rules and the data/en_ipa.tsv dictionary, so no cgo and no
//     sea_g2p.bin are needed for G2P.
//   - the normalizer is sea_g2p_normalize (internal/text, onnx tag): the
//     server opens sea_g2p.bin from the model directory once at startup.
package main

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/tanpham380/tts-kokoro/internal/inference"
	"github.com/tanpham380/tts-kokoro/internal/modelload"
	"github.com/tanpham380/tts-kokoro/internal/text"
)

// newONNX loads the model from modelPath and returns the decoder and its
// phonemizer. The phonemizer is pure Go (vig2p rules plus the English
// dictionary), and the normalizer dictionary sea_g2p.bin is opened from the
// model directory or SEA_G2P_DICT. batchMax above 1 wraps the backend in the
// length-bucketed batch decoder; batchMax 1 (the default) keeps the
// zero-overhead single-row path. The device and the ORT_* session options are
// read from the environment by modelload.
func newONNX(modelPath string, batchMax int, device string) (inference.Decoder, inference.Phonemizer, error) {
	backend, err := modelload.Backend(modelPath)
	if err != nil {
		return nil, nil, err
	}
	dict := seaDict(modelPath)
	if _, err := os.Stat(dict); err != nil {
		return nil, nil, fmt.Errorf("sea-g2p dictionary not found at %s; set SEA_G2P_DICT to the sea_g2p.bin path", dict)
	}
	if err := text.SetDict(dict); err != nil {
		return nil, nil, err
	}
	return inference.NewBatchDecoder(backend, backend.BatchRunner(), batchMax), inference.NewVig2pPhonemizer(), nil
}

// seaDict picks the sea-g2p dictionary: SEA_G2P_DICT when set, else the model
// directory, else the copy the Dockerfiles bake into the image at build time.
func seaDict(modelPath string) string {
	if p := os.Getenv("SEA_G2P_DICT"); p != "" {
		return p
	}
	if p := filepath.Join(modelPath, "sea_g2p.bin"); fileExists(p) {
		return p
	}
	return "/usr/local/share/sea_g2p/sea_g2p.bin"
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
