// Package config holds the env-driven settings for the TTS server.
package config

import (
	"os"
	"strconv"
	"strings"
	"time"
)

// Defaults mirror the Python server's Settings.from_env().
const (
	DefaultHost         = "0.0.0.0"
	DefaultPort         = 8880
	DefaultSampleRate   = 24000
	DefaultVoice        = "diem_trinh"
	DefaultSpeed        = 1.0
	DefaultServedName   = "Kokoro-Vietnamese"
	DefaultMaxTextChars = 20000
	DefaultMaxConc      = 1
	DefaultMaxQueue     = 256
	DefaultQueueTimeout = 60 * time.Second
	DefaultSynthTimeout = 300 * time.Second
	DefaultCacheEntries = 256
	DefaultCacheBytes   = 256 * 1024 * 1024
	// DefaultBatchMaxSize is 1: the CPU path runs every decode alone, with no
	// queue and no batch goroutine. GPU deployments raise it to group
	// concurrent decodes into one graph launch per length bucket.
	DefaultBatchMaxSize = 1
)

// Settings is the server configuration.
type Settings struct {
	Host             string
	Port             int
	ModelPath        string
	ServedModelName  string
	Device           string
	APIKey           string
	Preload          bool
	Warmup           bool
	CORSOrigins      []string
	DefaultVoice     string
	Speed            float64
	MaxTextChars     int
	MaxConcurrency   int
	MaxActiveJobs    int
	MaxQueue         int
	QueueTimeout     time.Duration
	SynthesisTimeout time.Duration
	CacheMaxEntries  int
	CacheMaxBytes    int
	BatchMaxSize     int
	SeamFade         bool
	SeamTrim         bool
	SeamFadeMs       int
	SeamTrimRMS      float64
	SampleRate       int
	LogLevel         string
}

// FromEnv reads settings from the environment, falling back to defaults.
func FromEnv() Settings {
	return Settings{
		Host:             getenv("HOST", DefaultHost),
		Port:             getenvInt("PORT", DefaultPort),
		ModelPath:        getenv("MODEL_PATH", "contextboxai/Kokoro-Vietnamese"),
		ServedModelName:  getenv("SERVED_MODEL_NAME", DefaultServedName),
		Device:           getenv("DEVICE"),
		APIKey:           getenv("API_KEY"),
		Preload:          getenvFlag("PRELOAD", true),
		Warmup:           getenvFlag("WARMUP", true),
		CORSOrigins:      splitList(getenv("CORS_ORIGINS", "*")),
		DefaultVoice:     getenv("DEFAULT_VOICE", DefaultVoice),
		Speed:            getenvFloat("SPEED", DefaultSpeed),
		MaxTextChars:     getenvInt("MAX_TEXT_CHARS", DefaultMaxTextChars),
		MaxConcurrency:   getenvInt("MAX_CONCURRENCY", DefaultMaxConc),
		MaxActiveJobs:    getenvInt("MAX_ACTIVE_JOBS", 0),
		MaxQueue:         getenvInt("MAX_QUEUE", DefaultMaxQueue),
		QueueTimeout:     time.Duration(getenvInt("QUEUE_TIMEOUT", 60)) * time.Second,
		SynthesisTimeout: time.Duration(getenvInt("SYNTHESIS_TIMEOUT", 300)) * time.Second,
		CacheMaxEntries:  getenvInt("CACHE_MAX_ENTRIES", DefaultCacheEntries),
		CacheMaxBytes:    getenvInt("CACHE_MAX_BYTES", DefaultCacheBytes),
		BatchMaxSize:     getenvInt("BATCH_MAX_SIZE", DefaultBatchMaxSize),
		SeamFade:         getenvFlag("SEAM_FADE", false),
		SeamTrim:         getenvFlag("SEAM_TRIM", false),
		SeamFadeMs:       getenvInt("SEAM_FADE_MS", 4),
		SeamTrimRMS:      getenvFloat("SEAM_TRIM_RMS", 0.001),
		SampleRate:       getenvInt("SAMPLE_RATE", DefaultSampleRate),
		LogLevel:         getenv("LOG_LEVEL", "info"),
	}
}

func getenv(name string, def ...string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	if len(def) > 0 {
		return def[0]
	}
	return ""
}

func getenvInt(name string, def int) int {
	if v := os.Getenv(name); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func getenvFloat(name string, def float64) float64 {
	if v := os.Getenv(name); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return def
}

func getenvFlag(name string, def bool) bool {
	v := os.Getenv(name)
	if v == "" {
		return def
	}
	switch strings.ToLower(v) {
	case "1", "true", "yes", "y", "on":
		return true
	case "0", "false", "no", "n", "off":
		return false
	}
	return def
}

// splitList splits a comma-separated env value into trimmed non-empty parts.
func splitList(v string) []string {
	var out []string
	for _, part := range strings.Split(v, ",") {
		if part = strings.TrimSpace(part); part != "" {
			out = append(out, part)
		}
	}
	return out
}
