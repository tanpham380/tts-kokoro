# Production CPU/GPU: một kiến trúc Go + ONNX Runtime

Quyết định chốt: cả CPU lẫn GPU chạy một codebase Go với graph ONNX
`kokoro_vi.onnx`. Không có sidecar Python. CPU dùng ORT CPU EP (INT8 ở P1);
GPU dùng ORT CUDA EP ngay ở P0, tiến lên Mixed Precision + Bucketing ở P1 và
TensorRT EP ở P2.

## P0 (đã triển khai trong repo này)

- `internal/inference/onnx.go`: hợp đồng graph (input_ids/ref_s/speed →
  waveform), `Decode`, `Stream`/`StreamChunks` (trượt cửa sổ trên graph hiện
  có), `SessionConfig`/`LoadSessionConfig` đọc env ORT và DEVICE, chọn CUDA
  EP khi device là cuda, cấu hình thread CPU và arena.
- `internal/modelload`: loader duy nhất của model thật (vocab từ config.json,
  voicepacks từ *.pt, session onnxruntime với CUDA EP + thread). Server và
  công cụ đo cùng đi qua một loader.
- `cmd/server/onnx_runtime.go`: nối backend thật vào engine, bọc batch khi
  `BATCH_MAX_SIZE` > 1.
- Docker: `Dockerfile` (GPU, nền nvidia/cuda 12.6.1, ORT 1.31.1 gpu_cuda12)
  và `Dockerfile.cpu` (ORT 1.31.1 CPU). Cả hai đặt `ORT_SHARED_LIBRARY` trỏ
  `libonnxruntime.so` vì yalue mặc định dlopen tên thiếu tiền tố `lib`.
- Phiên bản ORT: 1.31.1 trên cả hai image và workflow đo; `yalue/onnxruntime_go`
  v1.38.1 đòi ORT API 31, nên không hạ xuống 1.20.x được.
- Biến thể precision: `MODEL_PRECISION=fp32|fp16|int8` chọn
  `kokoro_vi_fp32.onnx` / `kokoro_vi_fp16.onnx` / `kokoro_vi_int8.onnx`, cùng
  bố cục repo `thanhtan2136/viegem-asr-onnx`; thiếu file thì tự về
  `kokoro_vi.onnx`. Biến thể sinh ra bởi `scripts/quantize.py` (cell Colab hoặc
  workflow `Quantize`): fp16 giữ IO float32, int8 quantize động MatMul/Gemm.
- Warmup: `PRELOAD`/`WARMUP` nạp model và chạy một câu ấm khi khởi động.
- Metrics: RTF (`kokoro_realtime_factor`), latency trung bình và cuối
  (`kokoro_latency_seconds_avg`, `kokoro_latency_seconds_last`), hàng đợi,
  cache, dropped phonemes/words.

## P1 (chưa làm)

- INT8 trên CPU: graph int8 đã có trong repo HF; còn đo WER và RTF của nó so
  với fp32 trên worker CPU.
- Mixed Precision trên GPU và Bucketing theo độ dài trong batch layer.
- Nối `StreamChunks` vào đường decode của engine (hiện engine giải từng
  chunk; `StreamChunks` đã có và được đo ở bài trượt cửa sổ dưới đây).

## P2 (chưa làm)

- TensorRT EP cho GPU; giữ CUDA EP làm đường dự phòng khi graph không khớp.

## Bài đo trượt cửa sổ (P0, chạy trên model thật, CPU)

Công cụ: `cmd/streamwin` (build với `-tags onnx`) và `scripts/wer.py`
(faster-whisper). Câu đo là đoạn văn tiếng Việt dài, tách thành các chunk
theo dấu câu; bản đối chiếu offline giải từng chunk rồi ghép.

Kết quả đo ngày 2026-12-26 trên runner CPU của CI (model thật, 39 chunk,
2.013.000 mẫu offline, voicepack 510 hàng):

- cửa sổ 10: 4 cửa sổ, không kẹp, `logit_rel_avg=1.4082`, `max=1.4123`,
  ghép được 1.397.400 mẫu.
- cửa sổ 15: 3 cửa sổ, 2 cửa sổ kẹp hàng, `logit_rel_avg=1.4000`,
  `max=1.4124`, ghép được 1.407.000 mẫu.

Giải thích logit_rel ~1.41: hàng style của voicepack lấy theo **độ dài chuỗi
phoneme**, nên cửa sổ 10 chunk (~500 rune) nhận hàng ~500 trong khi từng chunk
offline (~50-100 rune) nhận hàng của chính nó. Cùng phoneme, khác hàng style,
khác cả prosody lẫn độ dài; hai sóng không tương quan nên
`||w-o||/||o|| ≈ sqrt(2)`. Đây là lệch style, không phải lỗi số học; WER so
với bản offline full mới là phép thử nội dung.

WER (faster-whisper small int8, tiếng Việt) trên cùng bài đo:

- offline full: 0.2539.
- cửa sổ 10: 0.2812.
- cửa sổ 15: 0.2734.

Cửa sổ trượt thêm 2-3 điểm WER so với offline và gần bằng nhau giữa 10 và
15; nội dung giữ được, khác biệt còn lại là prosody do lệch hàng style ở trên.

## Benchmark CPU (runner CI, cùng ngày)

Server thật trên runner CPU 2 nhân, 8 request tuần tự, mỗi câu ~3.3 s âm
thanh:

- Hai lần chạy trên hai runner khác nhau: `rtf` 0.2488 và 0.4966;
  `latency_seconds_avg` 0.8249 và 1.6464. Giải nhanh hơn thời gian thực
  2-4 lần trên CPU runner.
- Wall 8 request: 6.71 s và 13.35 s; `audio_seconds_total` 26.525; 8/8 thành
  công, 0 dropped phonemes.

(Ghi chú trạng thái: trước bài đo này tài liệu từng ghi GPU đã chạy qua
Python sidecar; sau khi chốt một kiến trúc, toàn bộ trạng thái trên là đúng
code hiện hành trong repo.)