// Command server runs the Kokoro-Vietnamese TTS server.
//
// Flags exist so a GPUStack backend can launch the binary directly: it always
// appends --model-path, --served-model-name, --host and --port. A flag left
// unset stays empty so the environment variable still applies; a flag passed
// on the command line wins over both.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/tanpham380/tts-kokoro/internal/api"
	"github.com/tanpham380/tts-kokoro/internal/config"
	"github.com/tanpham380/tts-kokoro/internal/engine"
	"github.com/tanpham380/tts-kokoro/internal/inference"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(1)
	}
}

func run() error {
	cfg := config.FromEnv()
	applyFlags(&cfg)
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: parseLevel(cfg.LogLevel),
	}))
	slog.SetDefault(log)

	backendName := getenvOr("BACKEND", defaultBackend())
	decoder, phonemizer, err := buildBackend(backendName, cfg.ModelPath, cfg.BatchMaxSize, cfg.Device)
	if err != nil {
		return err
	}

	eng := engine.New(engine.Settings{
		SampleRate:       cfg.SampleRate,
		DefaultVoice:     cfg.DefaultVoice,
		Speed:            cfg.Speed,
		ModelPath:        cfg.ModelPath,
		ServedModelName:  cfg.ServedModelName,
		Device:           cfg.Device,
		Preload:          cfg.Preload,
		Warmup:           cfg.Warmup,
		MaxTextChars:     cfg.MaxTextChars,
		MaxConcurrency:   cfg.MaxConcurrency,
		MaxActiveJobs:    cfg.MaxActiveJobs,
		MaxQueue:         cfg.MaxQueue,
		QueueTimeout:     cfg.QueueTimeout,
		SynthesisTimeout: cfg.SynthesisTimeout,
		CacheMaxEntries:  cfg.CacheMaxEntries,
		CacheMaxBytes:    cfg.CacheMaxBytes,
		SeamFade:         cfg.SeamFade,
		SeamTrim:         cfg.SeamTrim,
		SeamFadeMs:       cfg.SeamFadeMs,
		SeamTrimRMS:      float32(cfg.SeamTrimRMS),
	}, decoder, phonemizer)

	if cfg.Preload {
		eng.LoadInBackground()
	}

	srv := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", cfg.Host, cfg.Port),
		Handler:           api.New(eng, api.Settings{ServedModelName: cfg.ServedModelName, ModelPath: cfg.ModelPath, APIKey: cfg.APIKey, CORSOrigins: cfg.CORSOrigins, Log: log}).Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		// No WriteTimeout: it would cut long SSE streams mid-chunk.
		IdleTimeout: 60 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Info("tts server listening", "addr", srv.Addr, "model", cfg.ServedModelName, "backend", backendName)
		errCh <- srv.ListenAndServe()
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	select {
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	case <-stop:
		log.Info("shutting down: draining in-flight synthesis requests")
		eng.BeginShutdown()
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		err := srv.Shutdown(ctx)
		if c, ok := decoder.(io.Closer); ok {
			c.Close()
		}
		return err
	}
}

// applyFlags overrides the environment-driven config with the flags that were
// actually passed.
func applyFlags(cfg *config.Settings) {
	var (
		host       = flag.String("host", "", "bind host (default 0.0.0.0)")
		port       = flag.Int("port", 0, "bind port (default 8880)")
		device     = flag.String("device", "", "cuda, cuda:1, mps, cpu or auto")
		modelPath  = flag.String("model-path", "", "HF repo id or local directory holding the model and voicepacks")
		servedName = flag.String("served-model-name", "", "name clients pass as 'model'")
		defVoice   = flag.String("default-voice", "", "one of the fourteen voicepacks")
		apiKey     = flag.String("api-key", "", "require a bearer token on every request when set")
		maxConc    = flag.Int("max-concurrency", 0, "decodes allowed to run at once")
		maxQueue   = flag.Int("max-queue", 0, "requests permitted to wait for a queue slot")
		batchMax   = flag.Int("batch-max-size", 0, "max rows per batched graph launch; 1 disables batching (default 1)")
		logLevel   = flag.String("log-level", "", "debug, info, warning or error")
		cors       = flag.String("cors-origins", "", "comma-separated list (default *)")
		preload    = flag.Bool("preload", false, "load the model during startup rather than on the first request")
		warmup     = flag.Bool("warmup", true, "synthesize a short sentence after loading")
	)
	flag.Parse()
	if *host != "" {
		cfg.Host = *host
	}
	if *port != 0 {
		cfg.Port = *port
	}
	if *device != "" {
		cfg.Device = *device
	}
	if *modelPath != "" {
		cfg.ModelPath = *modelPath
	}
	if *servedName != "" {
		cfg.ServedModelName = *servedName
	}
	if *defVoice != "" {
		cfg.DefaultVoice = *defVoice
	}
	if *apiKey != "" {
		cfg.APIKey = *apiKey
	}
	if *maxConc != 0 {
		cfg.MaxConcurrency = *maxConc
	}
	if *maxQueue != 0 {
		cfg.MaxQueue = *maxQueue
	}
	if *batchMax != 0 {
		cfg.BatchMaxSize = *batchMax
	}
	if *logLevel != "" {
		cfg.LogLevel = *logLevel
	}
	if *cors != "" {
		cfg.CORSOrigins = splitList(*cors)
	}
	if flagLookup("preload") {
		cfg.Preload = *preload
	}
	if flagLookup("warmup") {
		cfg.Warmup = *warmup
	}
}

// flagLookup reports whether the flag was present on the command line.
func flagLookup(name string) bool {
	found := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

func splitList(v string) []string {
	var out []string
	for _, part := range strings.Split(v, ",") {
		if part = strings.TrimSpace(part); part != "" {
			out = append(out, part)
		}
	}
	return out
}

func buildBackend(name, modelPath string, batchMax int, device string) (inference.Decoder, inference.Phonemizer, error) {
	switch name {
	case "", "fake":
		return &inference.Fake{}, inference.FakePhonemizer{}, nil
	case "onnx":
		return newONNX(modelPath, batchMax, device)
	default:
		return nil, nil, fmt.Errorf("unknown backend %q", name)
	}
}

func parseLevel(name string) slog.Level {
	switch name {
	case "debug":
		return slog.LevelDebug
	case "warn", "warning":
		return slog.LevelWarn
	case "error":
		return slog.LevelError
	}
	return slog.LevelInfo
}

func getenvOr(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}
