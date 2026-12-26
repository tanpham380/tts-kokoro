//go:build !onnx

// Without the onnx tag the binary cannot load the model, so the default
// backend is fake and the server starts without any model files.
package main

func defaultBackend() string { return "fake" }
