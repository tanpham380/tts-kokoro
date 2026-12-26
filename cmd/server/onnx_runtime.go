//go:build onnx

// This file is the real decode path, built only with -tags onnx and the
// onnxruntime shared library present. It loads the contextboxai/Kokoro-
// Vietnamese model parts and runs the graph through yalue/onnxruntime_go.
//
// It is NOT covered by the fake-backend test suite (the repo rule: tests run
// with the fake, never with ONNX or cgo). The I/O contract it implements is
// pinned and tested in internal/inference/onnx.go; this file only wires the
// real library to it. The exact onnxruntime call signatures below must be
// checked against the installed library version on the first real build.
//
// Three inputs the loader makes and one it does not:
//   - config.json carries the vocab (rune -> id). Loaded here.
//   - voicepacks/*.pt carry one [512, 1, 256] float32 tensor per voice. The
//     .pt is a zip; the tensor data is the largest entry, read as float32 LE
//     and reshaped to [rows, 256]. A one-off conversion to raw float32 LE is
//     an acceptable alternative if the zip walk ever proves fragile.
//   - the phonemizer is sea-g2p, the engine the upstream vig2p wrapper and
//     VieNeu-TTS use: newONNX wires SeaG2pPhonemizer on the sea_g2p.bin
//     dictionary, so Vietnamese text keeps English code-switching. The
//     IPA-to-model rewrite is the SeaG2pAdapter data table.
package main

import (
	"archive/zip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tanpham380/tts-kokoro/internal/inference"
	ort "github.com/yalue/onnxruntime_go"
)

// newONNX loads the model from modelPath and returns the decoder and its
// phonemizer. The phonemizer is sea-g2p, the engine the upstream vig2p wrapper
// and VieNeu-TTS use, so Vietnamese text is phonemized with English
// code-switching. The dictionary is sea_g2p.bin, from SEA_G2P_DICT or the
// model directory.
func newONNX(modelPath string) (inference.Decoder, inference.Phonemizer, error) {
	backend, err := loadBackend(modelPath)
	if err != nil {
		return nil, nil, err
	}
	phonemizer, err := loadPhonemizer(modelPath)
	if err != nil {
		return nil, nil, err
	}
	return backend, phonemizer, nil
}

// loadPhonemizer opens the sea-g2p dictionary. SEA_G2P_DICT wins; otherwise the
// dictionary is expected beside the model files.
func loadPhonemizer(modelPath string) (inference.Phonemizer, error) {
	dict := os.Getenv("SEA_G2P_DICT")
	if dict == "" {
		dict = filepath.Join(modelPath, "sea_g2p.bin")
	}
	if _, err := os.Stat(dict); err != nil {
		return nil, fmt.Errorf("sea-g2p dictionary not found at %s; set SEA_G2P_DICT to the sea_g2p.bin path", dict)
	}
	return inference.NewSeaG2pPhonemizer(dict)
}

func loadBackend(modelPath string) (*inference.ONNXBackend, error) {
	vocab, err := loadVocab(filepath.Join(modelPath, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("loading vocab: %w", err)
	}
	packs, rows, err := loadVoicepacks(filepath.Join(modelPath, "voicepacks"))
	if err != nil {
		return nil, fmt.Errorf("loading voicepacks: %w", err)
	}
	session, err := newSession(filepath.Join(modelPath, "kokoro_vi.onnx"))
	if err != nil {
		return nil, fmt.Errorf("opening session: %w", err)
	}
	return inference.NewONNXBackend(vocab, packs, rows, session), nil
}

// loadVocab reads the rune -> id table from config.json.
func loadVocab(path string) (map[rune]int64, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Vocab map[string]int64 `json:"vocab"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, err
	}
	out := make(map[rune]int64, len(cfg.Vocab))
	for k, v := range cfg.Vocab {
		if rs := []rune(k); len(rs) == 1 {
			out[rs[0]] = v
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("config.json at %s has no single-rune vocab", path)
	}
	return out, nil
}

// loadVoicepacks reads one [rows, 256] float32 tensor per voice from dir.
func loadVoicepacks(dir string) (map[string][]float32, map[string]int, error) {
	packs := map[string][]float32{}
	rows := map[string]int{}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, err
	}
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".pt") {
			continue
		}
		id := strings.TrimSuffix(ent.Name(), ".pt")
		data, err := readPTFloat32(filepath.Join(dir, ent.Name()))
		if err != nil {
			return nil, nil, fmt.Errorf("voicepack %s: %w", ent.Name(), err)
		}
		if len(data)%inference.StyleDim != 0 {
			return nil, nil, fmt.Errorf("voicepack %s: %d floats not a multiple of %d", ent.Name(), len(data), inference.StyleDim)
		}
		packs[id] = data
		rows[id] = len(data) / inference.StyleDim
	}
	if len(packs) == 0 {
		return nil, nil, fmt.Errorf("no voicepacks found in %s", dir)
	}
	return packs, rows, nil
}

// readPTFloat32 extracts the float32 tensor from a PyTorch .pt zip. The tensor
// data is the largest zip entry; the pickle descriptor is ignored because the
// shape is recovered from the byte count.
func readPTFloat32(path string) ([]float32, error) {
	r, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	var best *zip.File
	var bestSize uint64
	for _, f := range r.File {
		if f.FileInfo().IsDir() {
			continue
		}
		if f.UncompressedSize64 > bestSize {
			best, bestSize = f, f.UncompressedSize64
		}
	}
	if best == nil {
		return nil, fmt.Errorf("%s has no entries", path)
	}
	rc, err := best.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	raw, err := io.ReadAll(rc)
	if err != nil {
		return nil, err
	}
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("%s: tensor blob is %d bytes, not a multiple of 4", path, len(raw))
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out, nil
}

// session wraps an onnxruntime dynamic session behind inference.SessionRunner.
// The dynamic session accepts fresh tensors per call, which fits the variable
// length of input_ids.
type session struct {
	s *ort.DynamicAdvancedSession
}

// newSession opens the ONNX graph with explicit thread and memory-arena
// options so a long 510-phoneme chunk does not let ORT grow its arena without
// returning it to the OS. ORT_INTRA_OP_THREADS, ORT_INTER_OP_THREADS and
// ORT_CPU_ARENA override the defaults; unset means the library default.
func newSession(path string) (*session, error) {
	if err := ort.InitializeEnvironment(); err != nil {
		return nil, err
	}
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	// The session copies what it needs from the options, so the options can be
	// released as soon as the session exists.
	defer opts.Destroy()
	if n := envInt("ORT_INTRA_OP_THREADS"); n > 0 {
		opts.SetIntraOpNumThreads(n)
	}
	if n := envInt("ORT_INTER_OP_THREADS"); n > 0 {
		opts.SetInterOpNumThreads(n)
	}
	if arena := os.Getenv("ORT_CPU_ARENA"); arena != "" {
		if on, err := strconv.ParseBool(arena); err == nil {
			opts.SetCpuMemArena(on)
		}
	}
	// CUDA execution provider when asked for. A failure here is fatal: the
	// server must not silently fall back to CPU when cuda was requested.
	if strings.EqualFold(os.Getenv("ORT_EXECUTION_PROVIDER"), "cuda") {
		cuda, err := ort.NewCUDAProviderOptions()
		if err != nil {
			return nil, fmt.Errorf("cuda provider options: %w", err)
		}
		defer cuda.Destroy()
		if err := cuda.Update(map[string]string{"device_id": strconv.Itoa(envInt("ORT_CUDA_DEVICE_ID"))}); err != nil {
			return nil, fmt.Errorf("cuda provider update: %w", err)
		}
		if err := opts.AppendExecutionProviderCUDA(cuda); err != nil {
			return nil, fmt.Errorf("append cuda provider: %w", err)
		}
	}
	s, err := ort.NewDynamicAdvancedSession(path,
		[]string{"input_ids", "ref_s", "speed"},
		[]string{"waveform"},
		opts)
	if err != nil {
		return nil, err
	}
	return &session{s: s}, nil
}

// envInt reads a positive integer from the environment, returning 0 when unset
// or invalid.
func envInt(name string) int {
	v := os.Getenv(name)
	if v == "" {
		return 0
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// Run implements inference.SessionRunner. It builds fresh tensors per call and
// copies the waveform out before the tensors are destroyed.
func (s *session) Run(inputIDs []int64, refS []float32, speed float32) ([]float32, error) {
	idsT, err := ort.NewTensor(ort.NewShape(1, int64(len(inputIDs))), inputIDs)
	if err != nil {
		return nil, err
	}
	defer idsT.Destroy()
	refT, err := ort.NewTensor(ort.NewShape(1, inference.StyleDim), refS)
	if err != nil {
		return nil, err
	}
	defer refT.Destroy()
	speedT, err := ort.NewTensor(ort.NewShape(), []float32{speed})
	if err != nil {
		return nil, err
	}
	defer speedT.Destroy()

	outT, err := ort.NewEmptyTensor[float32](ort.NewShape(-1))
	if err != nil {
		return nil, err
	}
	defer outT.Destroy()

	if err := s.s.Run(
		[]ort.Value{idsT, refT, speedT},
		[]ort.Value{outT},
	); err != nil {
		return nil, err
	}
	data := outT.GetData()
	// Copy out: the tensor is destroyed after Run returns.
	out := make([]float32, len(data))
	copy(out, data)
	return out, nil
}
