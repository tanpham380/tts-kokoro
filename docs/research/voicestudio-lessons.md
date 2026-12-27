# Bài học từ VoiceStudio (clone về đọc, 2026-12-27)

Kết luận: VoiceStudio là sản phẩm đầy đủ: một backend FastAPI với router
OpenAI tương thích CỘNG HƯỞNG các router native cho từng không gian làm việc,
và một UI (Electron) tiêu thụ chúng. Server của tôi hiện chỉ có lớp OpenAI
API; thiếu UI và thiếu các router native + lớp hạ tầng sản phẩm. Bài học
dưới đây rút từ code đã clone về (`backend/`, `electron/`, `docs/`).

## Cấu trúc họ (đã đọc)

- **Router OpenAI tương thích**: `backend/api/routers/openai_compat.py` và
  `tts_stream.py` tách riêng để tương thích OpenAI không lẫn logic sản phẩm.
- **Router native theo năng lực**: `generation`, `audiobook`, `batch`,
  `longform_jobs`, `stories`, `dictation`, `capture`, `capture_ws`,
  `dub_core`, `dub_generate`, `dub_translate`, `dub_export`,
  `describe_voice` (voice design), `personas`, `profiles`, `projects`,
  `engines` (model manager), `model_licenses`, `watermark`, `glossary`,
  `pronunciation`, `settings`, `sharing`, `gallery`, `marketplace`,
  `community`, `cloud_sync`, `telephony_twilio`, `sfx`, `music`,
  `voice_convert`, `media_tools`, `exports`, `project_bundles`,
  `api_activity`, `auth`, `setup`, `events`, `mcp_bindings`,
  `speech_platform` (local API), `tools`.
- **Lớp hạ tầng sản phẩm** (`backend/core/`): `auth`, `csrf`,
  `upload_limit`, `upload_copy`, `safe_archive`, `path_security`,
  `url_safety`, `gpu_inventory`, `gpu_self_test`, `device_caps`,
  `generate_budget`, `loop_stall_monitor`, `crash_diagnostics`,
  `stream_keepalive`, `audio_validation`, `spoken_text`, `engine_licenses`,
  `activity`, `render_trace`, `db` + `migrations` (alembic), `tasks` (job
  queue), `archetypes`, `onboarding`, `browser_guard`, `profile_images`.
- **UI** (`electron/src/renderer`): các workspace cloning, design, dubbing,
  dictation, narration/batch, model manager, settings, logs, gallery; có
  smoke test cho từng workspace (`electron/tests/*-smoke.mjs`).

## Bài học áp vào server này

1. **Tách router OpenAI tương thích khỏi router sản phẩm.** Giữ
   `/v1/audio/speech` sạch; thêm router native cho voices, train, config,
   activity, watermark.
2. **Thêm UI web tối giản do chính FastAPI phục vụ** tại `/ui`: danh sách
   giọng + nghe thử, form tổng hợp có streaming, upload train + trạng thái
   job, xem/sửa config, nhật ký hoạt động. Một trang tĩnh, không framework
   nặng.
3. **Hạ tầng upload an toàn**: giới hạn kích thước, sao chép vào thư mục job,
   giải nén an toàn, kiểm tra đường dẫn, chặn đường dẫn ngoài thư mục dữ liệu.
4. **Giữ sống stream**: keepalive cho SSE và WebSocket để proxy không cắt
   kết nối im lặng.
5. **Giám sát vòng lặp**: loop stall monitor báo khi event loop tắc; kết hợp
   tracing hiện có.
6. **Bền vững bằng DB + migration**: thay vì chỉ file JSON, dùng SQLite +
   alembic cho registry và job (khớp ưu tiên 2).
7. **Job queue dài hạn**: `tasks` + `longform_jobs` + `audiobook` là mẫu cho
   ưu tiên 6 (queue synthesise dài hạn).
8. **Model manager + license**: `engines` + `model_licenses` là mẫu cho việc
   liệt kê model và giấy phép từng giọng.
9. **Watermark router riêng**: `watermark.py` tách khỏi synth; ta gộp vào
   config và registry consent.
10. **Smoke test từng workspace**: UI phải có test khói như họ, không chỉ
    test API.

## Điều không học

- Đa nền tảng (Electron, mobile, snap, AUR): ngoài phạm vi server.
- Đa engine (hàng chục engine trong `backend/engines`): ta chỉ VieNeu.
- Marketplace, community, cloud sync, telephony: không cần cho serving.

## Nguồn

- Clone nông về `/private/var/folders/.../opencode/voicestudio` (sparse:
  `backend`, `docs`, `cli`, `electron`).
- https://github.com/debpalash/VoiceStudio
