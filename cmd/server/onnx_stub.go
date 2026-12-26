//go:build !onnx

package main

import (
	"fmt"

	"github.com/tanpham380/tts-kokoro/internal/inference"
)

func newONNX(modelPath string, batchMax int, device string) (inference.Decoder, inference.Phonemizer, error) {
	return nil, nil, fmt.Errorf("built without the onnx tag; rebuild with -tags onnx and the onnxruntime library for %q", modelPath)
}
