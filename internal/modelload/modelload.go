//go:build onnx

// Package modelload is the single loader of the real model: vocab from
// config.json, voicepacks from *.pt, and the onnxruntime session behind
// inference.SessionRunner. The server and the experiment tools both go
// through Backend so there is one definition of how the graph is opened.
package modelload

import (
	"archive/zip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/tanpham380/tts-kokoro/internal/inference"
	ort "github.com/yalue/onnxruntime_go"
)

// Backend loads the model parts from modelPath and returns the ONNX backend.
func Backend(modelPath string) (*inference.ONNXBackend, error) {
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
			best = f
			bestSize = f.UncompressedSize64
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

// newSession opens the ONNX graph with the session configuration from
// inference.LoadSessionConfig: CUDA execution provider when asked for, CPU
// thread counts and memory arena from the ORT_* environment. A failure here
// is fatal: the server must not silently fall back to CPU when cuda was
// requested.
func newSession(path string) (*session, error) {
	// yalue dlopens "onnxruntime.so" by default, but the packaged library is
	// libonnxruntime.so. Point it at the real file when ORT_SHARED_LIBRARY is
	// set so InitializeEnvironment does not fail on the missing name.
	cfg := inference.LoadSessionConfig()
	if cfg.SharedLibrary != "" {
		ort.SetSharedLibraryPath(cfg.SharedLibrary)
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
	if cfg.IntraOp > 0 {
		opts.SetIntraOpNumThreads(cfg.IntraOp)
	}
	if cfg.InterOp > 0 {
		opts.SetInterOpNumThreads(cfg.InterOp)
	}
	opts.SetCpuMemArena(cfg.CPUMemArena)
	if strings.EqualFold(cfg.Provider, "cuda") {
		cuda, err := ort.NewCUDAProviderOptions()
		if err != nil {
			return nil, fmt.Errorf("cuda provider options: %w", err)
		}
		defer cuda.Destroy()
		if err := cuda.Update(map[string]string{"device_id": fmt.Sprint(cfg.CUDADeviceID)}); err != nil {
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
