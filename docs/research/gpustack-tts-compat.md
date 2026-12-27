# GPUStack TTS compatibility research (2026-12-27)

Kết luận: để chạy trên GPUStack, server phải thoả ba hợp đồng: (1) backend
tùy biến khai báo bằng YAML với `run_command` chứa placeholder, (2) sức khỏe
khai qua `health_check_path` (mặc định `/v1/models`), (3) API OpenAI tương
thích tại `/v1`, trong đó có Create Speech và Generic Proxy.

## Những gì GPUStack cung cấp

- **OpenAI-compatible `/v1`**: List Models, Create Completion, Create Chat
  Completion, Create Response, Create Embeddings, Create Image, Create Image
  Edit, **Create Speech** (`/v1/audio/speech`), Create Transcription.
- **Backend TTS tích hợp**: model được nhận diện là Text-to-Speech hoặc
  Speech-to-Text sẽ dùng backend **VoxBox**. Ảnh dùng SGLang.
- **Backend tùy biến**: khai báo trên trang Inference Backend bằng YAML:
  `backend_name`, `version_configs` (`image_name`, `run_command`,
  `custom_framework: cuda|cpu`), `default_version`, `health_check_path`
  (mặc định `/v1/models`). `run_command` nhận placeholder `{{model_path}}`,
  `{{port}}`, và tuỳ chọn `{{model_name}}`, `{{worker_ip}}`.
- **Generic Proxy**: bật khi deploy; đường `/model/proxy/<model_route_id>/<upstream-path>`
  chuyển nguyên văn body và response tới backend. Dạng header
  `X-GPUStack-Model` đã deprecated.
- **Ví dụ tham chiếu**: Kokoro-FastAPI được deploy làm backend tùy biến với
  `run_command: python -m uvicorn api.src.main:app --host 0.0.0.0 --port
  {{port}}`; lưu ý nó giới hạn `model_name` vào các khoá `tts-1`, `tts-1-hd`,
  `kokoro`.

## Hợp đồng tương thích của server này

1. **`GET /v1/models`** liệt kê tên phục vụ và các alias (`tts-1`, `tts-1-hd`,
   basename của model path, tên route GPUStack). GPUStack dùng đây làm
   health check mặc định.
2. **`POST /v1/audio/speech`** nhận đúng body Create Speech của OpenAI:
   `model`, `input`, `voice`, `speed`, `response_format`, `stream`,
   `stream_format` (`sse|audio`). GPUStack chuyển nguyên văn body.
3. **Sức khỏe**: `GET /health` và `GET /ready`; `health_check_path` trong
   manifest trỏ `/v1/models`.
4. **run_command**: `uvicorn app.server:app --host 0.0.0.0 --port {{port}}`;
   model mount tại `{{model_path}}` được đưa vào qua env (đường dẫn repo HF
   hoặc thư mục local cho `VIENEU_REPO`).
5. **custom_framework**: `cuda` cho ảnh GPU, `cpu` cho ảnh CPU.
6. **Generic Proxy**: mọi route `/v1/*` và `/v1/voices/train*` hoạt động
   nguyên văn dưới `/model/proxy/<route>/...` vì chúng ta không đổi đường dẫn
   theo prefix.
7. **Tên model**: chấp nhận tên phục vụ, model path, basename, `tts-1`,
   `tts-1-hd`; tên route GPUStack khác trả `404 model_not_found` như hiện
   nay, tránh lỗi "unsupported" kiểu Kokoro-FastAPI.

## Nguồn

- https://docs.gpustack.ai/2.3/integrations/inference-apis
- https://docs.gpustack.ai/2.0/tutorials/using-custom-backends/
- https://docs.gpustack.ai/2.0/user-guide/built-in-inference-backends
- https://docs.gpustack.ai/2.2/user-guide/inference-backend-management/
