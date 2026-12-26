//go:build onnx

// In an onnx build the server fails fast on a missing model or library: the
// default backend is onnx, so a missing model exits 1 instead of silently
// serving fake audio. Pass BACKEND=fake to run without the model.
package main

func defaultBackend() string { return "onnx" }
