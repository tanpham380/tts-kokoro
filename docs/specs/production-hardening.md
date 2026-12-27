# Spec triển khai: production hardening (Giai đoạn 1–3)

Phạm vi: chỉ VieNeu-TTS v3 Turbo. Giữ nguyên 7 hard constraints của
`AGENTS.md` và native output contract (48 kHz, nối bằng concatenation,
watermark mặc định tắt). Không phá hợp đồng API hiện có: cùng route, cùng
SSE/WS event, cùng error envelope.

## Thuần toán 1 — VRAM-bounded LRU pool cho giọng trained

Vấn đề: `EngineCore._trained` là dict không trần; mỗi giọng trained là một
full merged model ~1.1 GB VRAM; không bao giờ evict.

Thiết kế:

- `TrainedDecoderPool`: OrderedDict LRU, trần `trained_pool_max` (mặc định
  2, cấu hình qua env + `PATCH /v1/config`, đổi nóng được với giọng mới,
  không áp lên decoder đang chạy).
- Evict: gọi `decoder.close()` (đường `V3TurboVieNeuTTS.close`: đóng stream
  scheduler rồi bỏ engine), rồi `torch.cuda.empty_cache()` **dưới
  `CAPTURE_LOCK.exclusive()`** để không phá graph đang capture của thread
  khác. Trên CPU không có bước CUDA.
- Pin: decoder đang được một request dùng không bị evict giữa chừng;
  đếm tham chiếu đơn giản, evict chỉ khi refcount = 0.
- Multi-LoRA (đánh giá, chưa làm): 1 base backbone + swap adapter LoRA nhẹ
  thay vì N full model. SDK hiện merge adapter vào weights nên không có
  đường adapter runtime; cần patch backbone nhận adapter per-layer (kiểu
  S-LoRA heterogeneous batching). Kết luận: giữ full-model pool có trần,
  ghi TODO để mở cửa adapter-swap khi SDK hỗ trợ.
- `PATCH /v1/config` phản ánh rõ: `trained_pool_max` đổi nóng (chỉ ảnh
  hưởng lần build tiếp theo); `model_path`, `precision`, `device`,
  `max_streams` cần reload decoder.

## Thuật toán 2 — Khai thác `v3_turbo_serve` cho TTFA & throughput

Streaming (đường WS + SSE):

- Nối vào `V3TurboStreamScheduler` qua `sdk.infer_stream` (SDK tự chọn
  scheduler trên CUDA). `max_streams` tự tinh chỉnh: CUDA → 16 (đo RTX
  3060: 8 luồng ~135 ms, 16 ~200 ms TTFA); CPU/ONNX → 1 (engine đơn,
  tuần tự).
- Hủy tức thì: WS barge-in `cancel` và HTTP disconnect gọi
  `StreamHandle.close()` qua đường đóng iterator của `engine.stream`;
  GPU dừng trong vòng một frame vì scheduler giải phóng slot ngay.
- Warmup: gọi `warm_fused()` (đường batch engine) trước khi `/ready` trả
  200; metric `vieneu_warmup_seconds`; ngân sách cold start
  `cold_start_budget` (mặc định 120 s) trong config.

Micro-batching offline (GPU, `POST /v1/audio/speech` không streaming):

- Micro-batcher: cửa sổ thời gian ngắn (mặc định 20 ms) gom các request
  offline cùng voice; nhóm theo length bucketing (SDK đã sắp theo độ dài
  phoneme trong `_infer_chunks`); gọi `sdk.infer_batch(texts, ...)` một
  lần cho cả nhóm thay vì `infer` từng cái.
- Chạy qua `Protocol` (`Decoder.decode_batch`) để unit test dùng fake,
  không cần GPU. Trên CPU/ONNX micro-batcher tắt (SDK chạy tuần tự).
- Bỏ double-chunking: decoder truyền `max_chars=1024` cho SDK để mỗi nhóm
  của engine = một chunk SDK; giữ grouping 200/510 rune của engine.
- Không bỏ double-phonemize đếm rune: đó là đầu vào scheduler, chi phí
  nhỏ (sea-g2p Rust), đường decode chỉ phonemize một lần.

## Thuật toán 3 — Bảo vệ & bền vững production

- **SQLite + Alembic**: bảng `voices` (id, label, kind, device, model_dir,
  voices_json, gender, style, language, state, created_at, consent_owner,
  consent_date, consent_source) và `train_jobs` (id, name, state, wer,
  phase_seconds, created_at, finished_at, error). Migration đánh số;
  `data/voices.json` và `data/train` được migrate một lần rồi đọc/ghi
  SQLite; file JSON cũ giữ làm backup.
- **Khôi phục sau restart**: job `training/merging/registering/wer_gate`
  đang chạy dở thành `failed/interrupted` khi khởi động; dọn thư mục job
  mồ côi dưới `train_data_dir`.
- **Bảo vệ upload**: `POST /v1/voices/train` đọc streaming có trần byte
  (`train_clip_max_bytes` 25 MB/clip, `train_total_max_bytes` 200 MB tổng);
  vượt trần → `413`. Kiểm tra hợp lệ file audio (soundfile đọc được, độ
  dài 3–8 s, không im lặng hoàn toàn) → `400`.
- **Path traversal & SSRF cho `reference_audio`**: chỉ nhận đường dẫn trong
  thư mục dữ liệu cho phép hoặc URL qua allowlist scheme (http/https) với
  giới hạn kích thước; chặn `..`, absolute path ngoài root, và các scheme
  lạ → `400`.
- **SSE & WS keepalive**: heartbeat mỗi `keepalive_seconds` (15 s) trên cả
  hai đường để proxy không cắt kết nối im lặng.
- **`loop_stall_monitor`**: đo thời gian mỗi vòng event loop; vượt
  `loop_stall_threshold` (0.5 s) ghi log cấu trúc + metric
  `vieneu_loop_stall_seconds`.
- **Circuit breaker + retry**: giữ nguyên (đã có trong `engine.py`):
  retry tối đa `decode_retries` (2) lần lỗi tạm thời; sau
  `breaker_failures` (5) lỗi liên tiếp mở breaker, shed `503` +
  `Retry-After`; half-open probe sau `breaker_cooldown` (30 s).
- **Histogram TTFA & queue wait**: Prometheus histogram
  `vieneu_ttfa_seconds` (p50/p95/p99 qua quantile) và
  `vieneu_queue_wait_seconds`; log JSON có `request_id`, `voice`, `job_id`,
  `ttfa_ms`, `rtf`, `state`.
- **Watermark**: `VIENEU_WATERMARK` (mặc định `False`) truyền
  `apply_watermark` vào SDK; consent (owner, date, source) ghi vào registry
  cho cloned/trained, `GET /v1/voices` expose.

## Lỗi P0 cần vá (Giai đoạn 1)

1. `app/train.py`: ghi `merged/voices_v3_turbo.json` (semantics của
   `make_voice.py`) qua subprocess `vieneu_finetune voice`; bỏ việc dựng
   `Vieneu(onnx)` trong tiến trình chính ở `register_voice`; đồng bộ
   registry entry (`model_dir=merged/`).
2. `app/cache.py`: thêm `ref_fingerprint` (blake2b nội dung
   `reference_audio`, hoặc id giọng đã resolve) và `language` vào
   `CacheKey`; không bao giờ trả nhầm audio clone.
3. `app/server.py` WS: `response_format == "pcm"` tuyệt đối không chèn
   `wav_streaming_header` (hiện code chèn header cho mọi fmt khi không có
   encoder).
4. `app/security.py` (mới): trần byte upload streaming, path traversal,
   SSRF, kiểm tra hợp lệ audio (thuật toán 3).
5. `speed` trung thực: SDK không nhận `speed`; server áp resample thời
   gian (bảo toàn cao độ) khi `speed != 1.0`, giữ nguyên khi `== 1.0`
   (quyết định ghi trong `docs/rules/native-output.md`). Bỏ truyền `speed`
   vào lời gọi SDK.
6. Bỏ double-chunking: decoder truyền `max_chars=1024`.
7. `dropped_words` đo thật từ output sea-g2p (số từ vào trừ số nhóm
   phoneme không rỗng), không gán cứng 0.
8. `app/engine.py`: VRAM-bounded LRU pool cho `self._trained` (thuật toán
   1); `PATCH /v1/config` phân biệt tham số đổi nóng và cần reload.

## Giai đoạn 2 (P1)

- Warmup `warm_fused()` + `/ready` 503 tới khi ấm + metric
  `vieneu_warmup_seconds`.
- Cancel WS/HTTP → `StreamHandle.close()` trong một frame.
- Concurrency gate theo backend: CUDA `max_streams=16`; CPU 1–2.
- Micro-batcher length-bucketing cho đường offline GPU (Protocol để test).
- Tách `app/server.py`: router `openai_compat` riêng với router sản phẩm
  (`voices`, `train`, `config`, `health/metrics`) kiểu VoiceStudio.
- SQLite + Alembic, khôi phục job, keepalive, loop stall monitor,
  histogram TTFA/queue wait (thuật toán 3).

## Giai đoạn 3 — Kiểm chứng & tài liệu

Test không cần GPU/mạng (fake doubles trong `tests/fakes.py`):

- Native output byte-for-byte; code-switch Vi/En `dropped_words == 0`.
- Cache key tách theo `reference_audio` & `language`.
- WS `pcm` không WAV header; barge-in cancel dừng ngay.
- Upload limit 413; path traversal/SSRF 400.
- LRU eviction trained decoder; hot reload; SQLite sống sau restart.
- Circuit breaker, retry, warmup `/ready`, keepalive.

Cập nhật đồng bộ `docs/rules/tts.md`, `docs/rules/native-output.md`,
`docs/rules/deploy.md` khi route/config/audio đổi.

Cổng kiểm định: `uv run ruff check app tests scripts`,
`uv run ruff format --check app tests scripts`, `uv run pytest`.

## Quyết định đã chốt (2026-12-27)

1. **`speed != 1.0`**: resample opt-in. Server chấp nhận `speed` và áp
   resample thời gian (bảo toàn cao độ) sau decode làm pha xử lý được ghi
   trong `docs/rules/native-output.md`; `speed == 1.0` giữ native output
   nguyên bản. SDK vẫn không nhận `speed`.
2. **`trained_pool_max` mặc định 2**: base 1.1 GB + 2 trained ≈ 3.3 GB.
   Sau khi train xong, giọng được xuất ra file (`merged/` +
   `merged/voices_v3_turbo.json`) để client gọi `voice=<tên>` không cần
   reference audio; pool chỉ giữ decoder đang dùng trong VRAM.
3. **Micro-batch window 20 ms**, chỉ GPU, chỉ đường offline.
4. **`data/voices.json` bỏ sau migrate**: SQLite là nguồn duy nhất; không
   ghi đè file cũ trong lần migrate đầu.