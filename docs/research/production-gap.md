# Production gap: server này so với VoxBox và VoiceStudio (2026-12-27)

Kết luận: chưa chuẩn production. Sau khi `python-coder` xong bản viết lại,
server đủ cho serving TTS một giọng kèm train và GPUStack, nhưng còn thiếu
nhóm tính năng của VoxBox (STT, đa engine), nhóm của VoiceStudio (voice
design, dubbing, audiobook, automation, model manager), và nhóm production
chung (đa tenant, bền vững, warmup, observability, scale).

## Đã có sau bản viết lại

- TTS OpenAI tương thích: binary, SSE (`stream_format=sse`), WebSocket;
  48 kHz; code-switch Vi/En; mọi `response_format` gồm opus.
- Voice registry `data/voices.json`: `preset` (25), `cloned` (3–8 s),
  `trained` (LoRA, GPU-only); hot reload.
- Training service `/v1/voices/train*`: job queue, subprocess cô lập,
  WER gate, hot register.
- Dynamic config `GET/PATCH /v1/config`; `.env` chỉ giữ phần trước khởi động.
- GPUStack custom backend: `run_command` placeholder, `health_check_path`,
  Generic Proxy, alias `tts-1`/`tts-1-hd`.
- Metrics, health/ready, backpressure `503`+`Retry-After`, cache LRU,
  native output, Docker GPU + CPU.

## Thiếu so với VoxBox (gpustack/vox-box)

- **STT**: endpoint `/v1/audio/transcriptions`. VoxBox phục vụ cả TTS lẫn STT
  (Whisper, FunASR). Ta chỉ có TTS.
- **Đa engine**: VoxBox chuyển giữa Bark, Dia, CosyVoice, Whisper, FunASR sau
  một API. Ta chỉ có VieNeu; cần lớp backend trừu tượng nếu muốn thêm engine.
- **Quản lý model instance và backend version**: VoxBox có model_instance và
  kiểm tra kiểu backend; ta chưa có versioning model.
- VoxBox **không** hỗ trợ streaming TTS; ta có. Đây là điểm ta hơn.

## Thiếu so với VoiceStudio (debpalash/VoiceStudio)

- **Voice design**: mô tả giọng bằng chữ rồi sinh giọng. Ta chưa có.
- **Dubbing video**: dịch và ghép giọng theo thời gian video. Ta chưa có.
- **Dictation / transcription**: widget đọc chính tả và transcribe cục bộ.
  Ta chưa có (chỉ có WER gate offline trong train).
- **Audiobook / batch narration**: job queue dài hạn cho truyện, sách nói.
  Ta chỉ có queue train, chưa có queue synthesise dài hạn.
- **Automation**: recipes tái sử dụng, watch folders, MCP, CLI, local API.
  Ta chỉ có REST.
- **Model manager**: cài engine, tải model theo nhu cầu, inventory giấy phép
  từng model. Ta chỉ có một model cố định.
- **Consent / license cho giọng clone**: VoiceStudio ghi consent và license
  từng model. Ta chưa ghi consent cho giọng clone/trained.
- Client đa nền tảng (desktop, mobile): ngoài phạm vi server.

## Thiếu production chung

- **Đa tenant**: auth hiện là một `API_KEY`; thiếu quota và rate limit theo
  tenant, thiếu khoá theo người dùng cho train.
- **Bền vững**: voice registry và model đã train nằm trên đĩa cục bộ; thiếu
  backup, migration, và phục hồi sau restart.
- **Warmup / cold start**: chưa preload và ấm model VieNeu lúc khởi động;
  request đầu chịu độ trễ nạp.
- **Observability**: có metrics; thiếu tracing, log có cấu trúc, dashboard.
- **Scale**: một tiến trình một GPU; thiếu replica và cân bằng tải.
- **Độ bền lỗi**: chưa có retry và circuit breaker cho lỗi decode.
- **CI/CD**: chưa build ảnh Docker và release tự động; chưa load test trong
  CI.
- **Tài liệu**: thiếu tài liệu API và deploy hoàn chỉnh.
- **Watermark / consent**: `apply_watermark=False` mặc định; chưa cho bật
  watermark hay ghi consent cho giọng clone.

## Ưu tiên đề xuất

1. Endpoint STT `/v1/audio/transcriptions` (bắt kịp VoxBox và VoiceStudio).
2. Bền vững voice registry + model đã train: backup, migration, phục hồi.
3. Warmup/preload model và ngân sách cold start.
4. Rate limit + quota theo tenant.
5. Observability: tracing + log có cấu trúc.
6. Job queue synthesise dài hạn (audiobook/batch).
7. Voice design.
8. Dubbing video.

## Nguồn

- https://github.com/gpustack/vox-box
- https://docs.gpustack.ai/2.2/user-guide/built-in-inference-backends/
- https://github.com/debpalash/VoiceStudio
- https://voicestudio.sh
