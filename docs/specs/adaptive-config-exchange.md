# Spec: OpenAI/WS chuẩn + trao đổi config tự động + tham số Adaptive

Ngày: 2026-12-30. Phạm vi: `app/` (schemas, engine, routers, config, cache),
WS protocol, SSE events, `GET /v1/config`. Giữ nguyên 7 hard constraints và
native output contract (48 kHz, nối bằng concatenation).

## 1. Nghiên cứu (nguồn đã đọc)

- **OpenAI `POST /v1/audio/speech`** (developers.openai.com, openai-python
  `resources/audio/speech.py`): tham số chuẩn duy nhất là `model`, `input`,
  `voice`, `response_format` (`mp3|opus|aac|flac|wav|pcm`), `speed`
  (`0.25..4.0`, mặc định `1.0`), `instructions` (chỉ gpt-4o-mini-tts). Không
  có `stream`, `stream_format`, `language`, `task_type`, `max_new_tokens`.
- **OpenAI Realtime WebSocket** (developers.openai.com/api/reference/resources/
  realtime): client gửi `session.update`; server trả `session.updated` chứa
  toàn bộ config hiệu dụng. Âm thanh ra bằng `response.output_audio.delta`
  (base64 PCM16) rồi `response.output_audio.done`, khép lại bằng
  `response.done` (status `completed|cancelled`). Barge-in là `response.cancel`.
  Đây là mẫu **trao đổi config tự động**: server thông báo, client thương
  lượng, server xác nhận lại — không có cấu hình thủ công ở giữa.
- **Adaptive chunk sizing** (vllm-omni `chunk_size_utils.AdaptiveChunkController`,
  vLLM `scheduler.py:796-811`): cỡ chunk tự điều chỉnh từ phản hồi độ sâu
  buffer/hàng đợi và EWMA thời gian frame; ngưỡng chỉ áp khi có contention,
  không bao giờ thấp hơn phần công bằng `budget // num_jobs`; khi rảnh thì
  lớn dần lên trần. vLLM giữ ngân sách cố định, chỉ co khi áp lực.
- **Mã hiện có**: engine đã có hai mảnh adaptive rời rạc — trần chunk theo
  contention (`max(100, 510 // inflight)`) và luật cứng "hàng đợi ≥ 16 thì co
  target xuống 100". Hai mảnh này hợp nhất vào một controller có EWMA.

## 2. Quyết định thiết kế

### 2.1 Bề mặt HTTP theo chuẩn OpenAI

`SpeechRequest` chỉ nhận: `model`, `input`, `voice`, `response_format`,
`speed`, `instructions` (chuẩn gpt-4o-mini-tts; backbone v3 Turbo không có
đường instruction nên server nhận và bỏ qua, ghi rõ trong docs). Hai trường
mở rộng có tài liệu của server này: `stream` + `stream_format` (`sse|audio`)
và `reference_audio` (nhập giọng clone). Xoá hết: `text`, `prompt`, `format`,
`enable_streaming`, `language`, `task_type`, `max_new_tokens`,
`use_speaker_embedding_only`, `ref_audio`, `ref_text`,
`transcript_of_reference_audio`. Trường lạ → bỏ qua (OpenAI bỏ qua trường lạ).

- `language` xoá end-to-end: sea-g2p tự phát hiện biên Vi/En, engine không
  dùng nó ngoài cache key; cache key bỏ trường `language`.
- `speed` kẹp theo hằng số chuẩn OpenAI `SPEED_MIN=0.25`, `SPEED_MAX=4.0`
  (không còn tunable `speed_max`).
- SSE đổi tên event theo Realtime: `response.output_audio.delta`,
  `response.output_audio.done`, giữ `data: [DONE]`.

### 2.2 WebSocket theo chuẩn Realtime (trao đổi config tự động)

Kết nối: server gửi ngay `session.created` kèm toàn bộ config server
(`sample_rate`, `response_formats`, `speed_range`, `voice` mặc định,
`max_text_chars`, số giọng, trạng thái adaptive). Client thương lượng bằng
`session.update {"session":{voice, speed, response_format}}`; server kiểm
nghiệm và trả `session.updated` kèm config hiệu dụng. Không còn
`PATCH /v1/config` làm cầu nối cấu hình thủ công.

Luồng một phiên:

| Client → server | Server → client |
|---|---|
| `session.update` | `session.updated` (config hiệu dụng) |
| `input_text.append {"text"}` | tự động: `response.created`, `response.output_audio.delta`, `response.output_audio.done`, `response.done` |
| `response.create` | ép hợp lưu buffer ngay (flush) |
| `response.cancel` | barge-in: huỷ job + queue, `response.done` status `cancelled` |
| `end` | drain rồi `closed` |

`keepalive {"type":"keepalive"}` giữ nguyên làm mở rộng cho proxy im lặng.
Xoá tên cũ: `start`, `append`, `flush`, `cancel`, `ready`,
`speech.audio.delta`, `speech.audio.done`. Bộ tích luỹ câu giữ nguyên
(tự hợp lưu ở dấu kết thúc câu, trần trong 400 ký tự là biên nội bộ).

### 2.3 Config: thông báo một chiều thay vì động

- `GET /v1/config` → thông báo chỉ đọc: `sample_rate`, `response_formats`,
  `speed_range`, số giọng, `max_text_chars`, trạng thái adaptive
  (`chunk_target`, `chunk_min`, `chunk_max`, `ttfa_ewma`, `queued`), và các
  trần (`max_inflight_requests`, `train_max_queue`, ...).
- `PATCH /v1/config` xoá. `RuntimeConfig.apply`, `_coerce`, `_check_range`,
  `RUNTIME_TUNABLES`, `HOT_SWAPPABLE`, `REQUIRES_RELOAD` xoá.
  `engine.apply_config` xoá (`reload_decoder` giữ cho đường env/restart).
- Env chỉ còn vai trò cấu hình khởi động; tham số decode tự chạy tự điều
  chỉnh trong phiên.

### 2.4 Adaptive controller (`app/adaptive.py`)

`AdaptiveController` sở hữu `chunk_target` (ngân sách rune mỗi nhóm):

- Trạng thái: `target`, EWMA của TTFA (`ttfa_ewma`), EWMA thời gian decode,
  EWMA RTF; một lock bảo vệ tất cả.
- `observe(ttfa, decode_seconds, audio_seconds, queued)` sau mỗi request:
  cập nhật EWMA (alpha 0.2) rồi chỉnh target:
  - **Co** về `max(CHUNK_MIN, target*0.75)` khi `queued >= 8` hoặc
    `ttfa_ewma > 0.30s`.
  - **Nở** lên `min(CHUNK_MAX, target*1.25)` khi `queued == 0` và
    `ttfa_ewma < 0.15s` và `rtf < 0.9`.
  - Ngược lại giữ nguyên (trễ hồi quy, không dao động).
- `_acquire()` trả về độ sâu hàng đợi thuần tuý (số job đã xếp hàng trước khi
  job này vào hàng), không cộng job đang chạy: request không phải chờ trả về
  `0`, nhờ đó nhánh **nở** của controller sống lại (trước đây `_acquire` trả
  `active + queued ≥ 1` nên target chỉ co xuống 100 rồi kẹt mãi).
- Trần: `CHUNK_MIN=100`, `CHUNK_MAX=510` (rune); giá trị khởi động từ hằng
  `CHUNK_TARGET_PHONEMES` (mặc định 200), kẹp trong [100, 510].
- Engine dùng `controller.target` trong `_chunks_for`; luật cứng
  "queued ≥ 16 → 100" xoá (controller thay thế). Trần chunk theo contention
  (`max(100, 510 // inflight)`) giữ nguyên: đó là sàn công bằng, không phải
  adaptive target.
- Trạng thái controller xuất ra `GET /v1/config` và `engine.info()`.

## 3. Kiểm định

- Test mới: controller co/nở/giữ theo EWMA + hàng đợi; WS `session.created`
  thông báo config; `session.update` → `session.updated` hiệu dụng;
  `response.cancel` → `response.done cancelled`; SSE event mới.
- Test sửa: bỏ `language` trong cache key; bỏ PATCH config; tên event mới.
- Cổng: `uv run ruff check app tests scripts`,
  `uv run ruff format --check app tests scripts`, `uv run pytest`.

## 4. Đồng bộ tài liệu

`docs/rules/tts.md` (API, WS, config, engine), `docs/api.md` (bảng tham số,
WS protocol, config), `docs/rules/native-output.md` không đổi (speed path
như cũ).