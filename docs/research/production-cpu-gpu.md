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
- Warmup: `PRELOAD`/`WARMUP` nạp model và chạy một câu ấm khi khởi động.
- Metrics: RTF (`kokoro_realtime_factor`), latency trung bình và cuối
  (`kokoro_latency_seconds_avg`, `kokoro_latency_seconds_last`), hàng đợi,
  cache, dropped phonemes/words.

## P1 (chưa làm)

- INT8 trên CPU: lượng tử hoá graph, đo lại WER và RTF trên worker CPU.
- Mixed Precision trên GPU và Bucketing theo độ dài trong batch layer.
- Nối `StreamChunks` vào đường decode của engine (hiện engine giải từng
  chunk; `StreamChunks` đã có và được đo ở bài trượt cửa sổ dưới đây).

## P2 (chưa làm)

- TensorRT EP cho GPU; giữ CUDA EP làm đường dự phòng khi graph không khớp.

## Bài đo trượt cửa sổ (P0, chạy trên model thật, CPU)

Công cụ: `cmd/streamwin` (build với `-tags onnx`) và `scripts/wer.py`
(faster-whisper). Câu đo là đoạn văn tiếng Việt dài, tách thành các chunk
theo dấu câu; bản đối chiếu offline giải từng chunk rồi ghép.

Kết quả đo ngày 2026-12-26 trên máy CPU (số liệu đầy đủ ở báo cáo phiên):

- cửa sổ 10 chunk và 15 chunk, WER so với offline full, logit_rel từng cửa
  sổ và số cửa sổ bị kẹp hàng voicepack.

(Ghi chú trạng thái: trước bài đo này tài liệu từng ghi GPU đã chạy qua
Python sidecar; sau khi chốt một kiến trúc, toàn bộ trạng thái trên là đúng
code hiện hành trong repo.)