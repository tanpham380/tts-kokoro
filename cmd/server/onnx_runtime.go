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
//   - the phonemizer is pure Go: inference.Vig2pPhonemizer applies the vig2p
//     syllable rules and the data/en_ipa.tsv dictionary, so no cgo and no
//     sea_g2p.bin are needed for G2P.
//   - the normalizer is sea_g2p_normalize (internal/text, onnx tag): the
//     server opens sea_g2p.bin from the model directory once at startup.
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
	"github.com/tanpham380/tts-kokoro/internal/text"
	ort "github.com/yalue/onnxruntime_go"
)

// newONNX loads the model from modelPath and returns the decoder and its
// phonemizer. The phonemizer is pure Go (vig2p rules plus the English
// dictionary), and the normalizer dictionary sea_g2p.bin is opened from the
// model directory or SEA_G2P_DICT. batchMax above 1 wraps the backend in the
// length-bucketed batch decoder; batchMax 1 (the default) keeps the zero-
// overhead single-row path. device selects the CUDA execution provider when
// ORT_EXECUTION_PROVIDER is not set explicitly.
func newONNX(modelPath string, batchMax int, device string) (inference.Decoder, inference.Phonemizer, error) {
	backend, err := loadBackend(modelPath, device)
	if err != nil {
		return nil, nil, err
	}
	dict := os.Getenv("SEA_G2P_DICT")
	if dict == "" {
		dict = filepath.Join(modelPath, "sea_g2p.bin")
	}
	if _, err := os.Stat(dict); err != nil {
		return nil, nil, fmt.Errorf("sea-g2p dictionary not found at %s; set SEA_G2P_DICT to the sea_g2p.bin path", dict)
	}
	if err := text.SetDict(dict); err != nil {
		return nil, nil, err
	}
	return inference.NewBatchDecoder(backend, backend.BatchRunner(), batchMax), inference.NewVig2pPhonemizer(), nil
}

func loadBackend(modelPath, device string) (*inference.ONNXBackend, error) {
	vocab, err := loadVocab(filepath.Join(modelPath, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("loading vocab: %w", err)
	}
	packs, rows, err := loadVoicepacks(filepath.Join(modelPath, "voicepacks"))
	if err != nil {
		return nil, fmt.Errorf("loading voicepacks: %w", err)
	}
	session, err := newSession(filepath.Join(modelPath, "kokoro_vi.onnx"), device)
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
//
// Run and RunBatch build fresh tensors per call and hold no shared mutable
// state, and onnxruntime's OrtSessionRun is safe to call concurrently, so
// engine workers may decode on the same session at once. runBatchFallback
// therefore needs no lock of its own: it runs its rows one at a time inside
// the batch loop's single goroutine.
type session struct {
	s *ort.DynamicAdvancedSession
}

// newSession opens the ONNX graph with explicit thread and memory-arena
// options so a long 510-phoneme chunk does not let ORT grow its arena without
// returning it to the OS. ORT_INTRA_OP_THREADS, ORT_INTER_OP_THREADS and
// ORT_CPU_ARENA override the defaults; unset means the library default.
func newSession(path, device string) (*session, error) {
	// yalue dlopens "onnxruntime.so" by default, but the packaged library is
	// libonnxruntime.so. Point it at the real file when ORT_SHARED_LIBRARY is
	// set so InitializeEnvironment does not fail on the missing name.
	if p := os.Getenv("ORT_SHARED_LIBRARY"); p != "" {
		ort.SetSharedLibraryPath(p)
	}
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
	// CUDA execution provider when asked for. ORT_EXECUTION_PROVIDER wins when
	// set; otherwise the device setting decides, so --device cuda and
	// DEVICE=cuda select the GPU graph without a second variable. A failure
	// here is fatal: the server must not silently fall back to CPU when cuda
	// was requested.
	provider := os.Getenv("ORT_EXECUTION_PROVIDER")
	if provider == "" {
		if strings.HasPrefix(strings.ToLower(device), "cuda") {
			provider = "cuda"
		} else {
			provider = "cpu"
		}
	}
	if strings.EqualFold(provider, "cuda") {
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

// BatchSize implements inference.BatchSessionRunner. The exported graph has a
// dynamic batch dimension, so any number of equal-length rows runs in one
// call; the capacity is capped at the position limit's row budget.
func (s *session) BatchSize() int { return 64 }

// RunBatch implements inference.BatchSessionRunner: one graph call per group
// of equal padded length. Each row's waveform is trimmed of the trailing
// silence the padding introduced, so callers see exactly the unbatched audio.
// If the batched tensors are rejected (a static batch-1 graph), it falls back
// to one Run per row.
func (s *session) RunBatch(inputIDs [][]int64, refS [][]float32, speeds []float32) ([][]float32, error) {
	n := len(inputIDs)
	if n == 0 {
		return nil, nil
	}
	width := len(inputIDs[0])
	flatIDs := make([]int64, 0, n*width)
	flatRef := make([]float32, 0, n*inference.StyleDim)
	for i := range inputIDs {
		flatIDs = append(flatIDs, inputIDs[i]...)
		flatRef = append(flatRef, refS[i]...)
	}
	idsT, err := ort.NewTensor(ort.NewShape(int64(n), int64(width)), flatIDs)
	if err != nil {
		return s.runBatchFallback(inputIDs, refS, speeds)
	}
	defer idsT.Destroy()
	refT, err := ort.NewTensor(ort.NewShape(int64(n), inference.StyleDim), flatRef)
	if err != nil {
		return s.runBatchFallback(inputIDs, refS, speeds)
	}
	defer refT.Destroy()
	speedT, err := ort.NewTensor(ort.NewShape(int64(n)), speeds)
	if err != nil {
		return s.runBatchFallback(inputIDs, refS, speeds)
	}
	defer speedT.Destroy()

	outT, err := ort.NewEmptyTensor[float32](ort.NewShape(int64(n), -1))
	if err != nil {
		return s.runBatchFallback(inputIDs, refS, speeds)
	}
	defer outT.Destroy()

	if err := s.s.Run([]ort.Value{idsT, refT, speedT}, []ort.Value{outT}); err != nil {
		return s.runBatchFallback(inputIDs, refS, speeds)
	}
	data := outT.GetData()
	stride := len(data) / n
	out := make([][]float32, n)
	for i := range out {
		row := data[i*stride : (i+1)*stride]
		end := len(row)
		for end > 0 && row[end-1] == 0 {
			end--
		}
		out[i] = make([]float32, end)
		copy(out[i], row[:end])
	}
	return out, nil
}

// runBatchFallback runs the rows one at a time when the batched call fails.
func (s *session) runBatchFallback(inputIDs [][]int64, refS [][]float32, speeds []float32) ([][]float32, error) {
	out := make([][]float32, len(inputIDs))
	for i := range inputIDs {
		row, err := s.Run(inputIDs[i], refS[i], speeds[i])
		if err != nil {
			return nil, err
		}
		out[i] = row
	}
	return out, nil
}
