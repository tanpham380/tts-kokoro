//go:build onnx

// cmd/streamwin measures windowed streaming decode against the offline
// per-chunk decode on the real graph. It stitches the window audio for each
// window size, compares every window waveform to the offline slice of the
// same chunks (logit_rel), counts the windows whose phoneme string clamps the
// voicepack style row, and writes WAVs plus the reference text for an ASR
// pass (scripts/wer.py).
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tanpham380/tts-kokoro/internal/audio"
	"github.com/tanpham380/tts-kokoro/internal/inference"
	"github.com/tanpham380/tts-kokoro/internal/modelload"
)

const sampleRate = 24000

const defaultText = "Sáng thứ hai, thành phố bắt đầu từ những con đường còn ẩm nước. " +
	"Các cô bán hàng mở cửa hàng, xếp rau củ vào giỏ, chờ khách đầu tiên đi ngang. " +
	"Bên kia đường, một chú bé đội mũ bảo hiểm màu đỏ chạy xe đạp tới trường. " +
	"Tiếng chuông trường vang lên giữa sân, học sinh chạy nhanh xuống cầu thang. " +
	"Cô giáo mở bài bằng câu chuyện về con chim sẻ nhỏ làm tổ trên cành ổi. " +
	"Cả lớp nghe, có bạn ghi chú vào vở, có bạn nhìn ra sân trường đang mưa. " +
	"Trưa xuống, quán cơm gần cổng mở cửa, mùi cá kho hành phi bay khắp hành lang. " +
	"Các thầy cô ngồi ăn cơm, kể chuyện lớp cũ và những học sinh đã ra trường. " +
	"Chiều về, bầu trời chuyển màu cam, gió thổi lá xoã xuống mặt hồ nhỏ. " +
	"Những con mèo lang thang nằm dài trên bậc đá, mắt lim dim nghe tiếng xe. " +
	"Bàouter hàng phở nhóm bếp, nước dùng sôi sùng sục, mùi thảo quả lan xa. " +
	"Trẻ con cầm que kẹo, chạy theo con chó cún nhỏ ở đầu ngõ. " +
	"Tối đến, đèn đường bật lên từng dãy, ánh vàng soi xuống vũng nước mưa. " +
	"Người lớn trở về nhà, tiếng nói chuyện, tiếng bát đũa, tiếng ti vi hòa vào nhau. " +
	"Đêm khuya, thành phố chỉ còn tiếng xe tải lớn đi qua cầu và tiếng ếch kêu. " +
	"Ngày mai lại một ngày mới, với những câu chuyện mới ở trường và ngoài ngõ."

func main() {
	model := flag.String("model", "/tmp/models", "model directory with config.json, voicepacks, kokoro_vi.onnx")
	voice := flag.String("voice", "diem_trinh", "voicepack id under voicepacks/")
	textPath := flag.String("text", "", "text file to measure; default built-in paragraph")
	outDir := flag.String("out", "/tmp/streamwin", "output directory for wavs and ref.txt")
	windows := flag.String("windows", "10,15", "comma-separated window sizes in chunks")
	flag.Parse()

	text := defaultText
	if *textPath != "" {
		raw, err := os.ReadFile(*textPath)
		if err != nil {
			exit(err)
		}
		text = string(raw)
	}

	backend, err := modelload.Backend(*model)
	if err != nil {
		exit(err)
	}
	ph := inference.NewVig2pPhonemizer()
	phon, err := ph.Phonemize(text)
	if err != nil {
		exit(err)
	}
	chunks := splitChunks(phon)
	if len(chunks) == 0 {
		exit(fmt.Errorf("empty phoneme output"))
	}

	opts := inference.DecodeOptions{Voice: *voice, Speed: 1.0}
	ctx := context.Background()

	// Offline reference: one graph call per chunk, concatenated.
	var offline []float32
	chunkLens := make([]int, len(chunks))
	for i, c := range chunks {
		w, err := backend.Decode(ctx, c, opts)
		if err != nil {
			exit(fmt.Errorf("chunk %d: %w", i, err))
		}
		offline = append(offline, w...)
		chunkLens[i] = len(w)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		exit(err)
	}
	writeWav(filepath.Join(*outDir, "offline.wav"), offline)
	if err := os.WriteFile(filepath.Join(*outDir, "ref.txt"), []byte(text), 0o644); err != nil {
		exit(err)
	}

	rows := backend.VoiceRows(*voice)
	fmt.Printf("chunks=%d offline_samples=%d voice_rows=%d\n", len(chunks), len(offline), rows)

	for _, w := range parseWindows(*windows) {
		var stitched []float32
		var rels []float64
		clamped := 0
		off := 0
		for i := 0; i < len(chunks); i += w {
			end := i + w
			if end > len(chunks) {
				end = len(chunks)
			}
			window := joinChunks(chunks[i:end])
			wave, err := backend.Decode(ctx, window, opts)
			if err != nil {
				exit(fmt.Errorf("window %d: %w", i/w, err))
			}
			stitched = append(stitched, wave...)
			if len([]rune(window)) > rows {
				clamped++
			}
			var slice []float32
			for j := i; j < end; j++ {
				slice = append(slice, offline[off:off+chunkLens[j]]...)
				off += chunkLens[j]
			}
			rels = append(rels, relL2(wave, slice))
		}
		name := fmt.Sprintf("win%d.wav", w)
		writeWav(filepath.Join(*outDir, name), stitched)
		avg, max := stats(rels)
		fmt.Printf("window=%d windows=%d clamped=%d logit_rel_avg=%.4f logit_rel_max=%.4f samples=%d\n",
			w, len(rels), clamped, avg, max, len(stitched))
	}
}

// splitChunks cuts the phoneme string after sentence punctuation, keeping the
// punctuation with the chunk, so each chunk is one graph call offline.
func splitChunks(s string) []string {
	var out []string
	start := 0
	for i, r := range s {
		switch r {
		case '.', ',', ';', ':', '!', '?', '\n':
			out = append(out, s[start:i+len(string(r))])
			start = i + len(string(r))
		}
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	var kept []string
	for _, c := range out {
		if strings.TrimSpace(c) != "" {
			kept = append(kept, c)
		}
	}
	return kept
}

func joinChunks(chunks []string) string {
	var sb strings.Builder
	for _, c := range chunks {
		sb.WriteString(c)
	}
	return sb.String()
}

// relL2 is the relative L2 error of the window waveform against the offline
// slice over the common length: ||w-o|| / ||o||.
func relL2(w, o []float32) float64 {
	n := len(w)
	if len(o) < n {
		n = len(o)
	}
	var num, den float64
	for i := 0; i < n; i++ {
		d := float64(w[i]) - float64(o[i])
		num += d * d
		den += float64(o[i]) * float64(o[i])
	}
	if den == 0 {
		return 0
	}
	return math.Sqrt(num) / math.Sqrt(den)
}

func stats(rels []float64) (float64, float64) {
	if len(rels) == 0 {
		return 0, 0
	}
	var sum, max float64
	for _, r := range rels {
		sum += r
		if r > max {
			max = r
		}
	}
	return sum / float64(len(rels)), max
}

func parseWindows(s string) []int {
	var out []int
	for _, p := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil || n <= 0 {
			exit(fmt.Errorf("bad window %q", p))
		}
		out = append(out, n)
	}
	return out
}

func writeWav(path string, samples []float32) {
	if err := os.WriteFile(path, audio.WAV(audio.ToPCM16LE(samples), sampleRate), 0o644); err != nil {
		exit(err)
	}
}

func exit(err error) {
	fmt.Fprintln(os.Stderr, "streamwin:", err)
	os.Exit(1)
}
