# Nghiên cứu serving: vieneu==3.9.2 và các dự án tham khảo (2026-12-27)

Kết luận: SDK v3 Turbo đã có đủ ba tầng serving (static batching, continuous
batching stream, CUDA graph fusion); server của ta chưa khai thác đúng tầng
nào và có bốn lỗi hợp đồng P0 cần vá trước khi tối ưu. Các quyết định thiết
kế nằm ở `docs/specs/production-hardening.md`.

## A. Quy trình train & export giọng (đọc trực tiếp mã)

Nguồn: `pnnbao97/VieNeu-TTS` repo `finetune/` (wheel `vieneu` không kèm
`finetune/`; ta chạy chúng qua wrapper `vieneu_finetune/` bằng `runpy`).

- **`train_lora.py`**: LoRA rank 16, alpha 32, dropout 0.05, target
  `backbone`, lr 2e-4, 3 epochs, bf16 autocast, AdamW + cosine, grad accum 4,
  batch 4, max-length 1024. Cần CUDA (~6 GB mặc định). Output dưới
  `--output-dir/<run>`: `adapter/` (PEFT layout), `checkpoint-*/`, và
  `merged/` khi có `--merge`. Model chỉ điều kiện bằng speaker embedding,
  không có reference clip in-context.
- **`merge_lora.py`**: adapter + base → thư mục `merged/` phản chiếu layout
  repo chính thức, dùng được ngay làm `backbone_repo`. **Không ghi
  `voices_v3_turbo.json`.**
- **`make_voice.py`**: ghi/cập nhật `<out>/voices_v3_turbo.json` với
  `speaker_emb` (trích từ clip 3–8 s qua `encode_reference`, có denoise) và
  `codes` tùy chọn. SDK nạp file này từ thư mục model lúc khởi tạo
  (`_load_repo_voices`), giọng trained trở thành preset hợp lệ.
- **Lỗi hiện tại của `app/train.py`**: `register_voice` chỉ ghi
  `data/voices/<job>/voices.json` (chỉ embedding) và không ai đọc;
  `merged/voices_v3_turbo.json` không bao giờ được ghi. Decoder trained
  dựng từ `model_dir=merged/` → `_load_repo_voices` không thấy gì →
  `sdk.infer(voice=<tên>)` ném `ValueError`. Giọng trained **không nạp
  được**. Ngoài ra `register_voice tự dựng một `Vieneu(backend="onnx")`
  trong tiến trình chính chỉ để trích embedding: nhân đôi model trong RAM.
- **Sửa**: thêm subcommand `voice` vào `vieneu_finetune` chuyển tiếp
  `make_voice.py`; chạy nó như subprocess như train/merge; ghi thẳng
  `merged/voices_v3_turbo.json`; registry trỏ `model_dir=merged/`.

## B. `V3TurboBatchEngine` và `V3TurboStreamScheduler`

- **Batch engine** (`v3_turbo_serve/engine.py`, 429 dòng): static batching.
  `prefill(prompts)` rồi vòng `acoustic frame (B) → EOS check → backbone
  step (B)`; hàng xong bị mask nhưng vẫn chạy tới khi hết. `_infer_chunks`
  trong `v3turbo.py` nhóm chunk theo **length bucketing** (sắp theo độ dài
  phoneme) và group cap = trần của row dài nhất. Guard babble/silent:
  `babble_retries` sinh lại chunk "nói thêm" (nhiều cụm âm hơn số tiếng,
  chunk ≤ 3 tiếng). Trên CUDA, fused graph thắng cả khi B=1 (đo: 2.3 s →
  0.38 s một câu), nên mọi chunk qua batch engine.
- **Fused frame** (`fused.py`): một CUDA graph cho nguyên một frame audio
  (acoustic + sampling + repetition penalty trên device + EOS + backbone
  step). Graph theo `(batch bucket, cache-length bucket, sampling)`;
  `batch_bucket` làm tròn lên lũy thừa 2 (≤ ~7 graph), `cache_len_bucket`
  làm tròn 512. `StaticBackbone` giữ KV cache dạng ring, mask dạng float
  bias (đo 1.29 ms → 0.10 ms mỗi layer). `GpuRepHistory` không rời
  khỏi graph.
- **Stream scheduler** (`stream.py`, 537 dòng): continuous batching trên
  một CUDA graph (`StreamFrame`) với `max_streams` slot (mặc định 16).
  Hàng mới vào bằng `StaticBackbone.load_row` (right-align vào write index
  chung), sampling per-row tensor nên mỗi request giữ temperature/top-k/top-p
  riêng. `StreamHandle.close()` giải phóng slot. Đo trên RTX 3060: 8 luồng
  ~135 ms TTFA, 16 ~200 ms, 32 ~260 ms. Nút thắt còn lại là MOSS codec
  (decode từng khung 25 frame trên CPU; trên GPU dùng chung codec session).
  `v3turbo._stream_chunks_gpu` nộp chunk i+1 ngay khi chunk i sinh frame
  cuối; bỏ iterator là hủy những gì đang xếp hàng.
- **`CAPTURE_LOCK`** (`capture_lock.py`): readers-writer lock toàn tiến
  trình giữa capture graph và mọi việc GPU khác. Capture giữ exclusive;
  còn lại giữ shared. **Evict decoder hoặc đóng graph phải qua lock này**,
  nếu không một thread capture sẽ làm hỏng graph của thread khác
  (`cudaStreamEndCapture`fail để lại flag làm hỏng mọi lần sampling sau
  đó).
- **`close()`** của `V3TurboVieNeuTTS`: đóng scheduler rồi bỏ engine.
  Decoder trained evict phải gọi đúng đường này.

## C. Tham số `speed`

- **Không được hỗ trợ ở v3 Turbo.** `infer`, `infer_stream`, `infer_batch`
  của `V3TurboVieNeuTTS` không có tham số `speed`; `**kwargs` Nuốt nó
  im lặng. Chỉ `v3nano.py` có `speed` (chia độ dài chunk theo `exp(log_s)/speed`).
- Hệ quả hiện tại: `VieNeuDecoder.decode` truyền `speed=speed` → SDK bỏ
  qua → API nhận `speed` nhưng âm thanh không đổi. Cache key chứa speed nên
  các tốc độ khác nhau lưu các bản audio **giống hệt nhau**.
- Xử lý trung thực (quyết định ở spec): từ chối `speed != 1.0` bằng
  `400 unsupported_parameter`; không resample vì sẽ vi phạm native output
  contract (48 kHz nguyên bản, chỉ nối bằng concatenation).

## D. Double-phonemize và double-chunking

- **Double chunking (có thật).** Engine chia câu, nhóm theo ngân sách rune
  (200, trần 510 qua `fit_text`), rồi gọi `sdk.infer(nhóm)`. SDK bên trong
  chạy `normalize_to_chunks_v3_with_gaps(max_chars=256)` và cắt nhóm **lần
  hai** tại biên 256 ký tự, chèn im lặng theo loại ranh giới của chính nó.
  Nhóm 200–510 rune (~300–900 ký tự) bị SDK cắt lại, biên im lặng lệch với
  biên ngữ pháp ta chọn.
- **Sửa**: decoder truyền `max_chars` ≥ độ dài nhóm (1024) để mỗi nhóm =
  một chunk SDK; giữ grouping của engine làm đòn bẩy TTFA + throughput.
- **Double phonemize (nhẹ, chấp nhận được).** `VieNeuPhonemizer` chạy
  sea-g2p để đếm rune cho scheduler; SDK chạy `phonemize_text_with_emotions`
  để decode. Hai lần g2p mỗi chunk, nhưng sea-g2p là Rust và nhóm ≤ 510
  rune nên chi phí nhỏ; đường decode chỉ phonemize một lần. Không sửa,
  ghi vào spec để không ai "tối ưu" thành hai lần decode.
- **`dropped_words` đang gán cứng 0.** `VieNeuPhonemizer.dropped_words = 0`
  không bao giờ tăng, nhưng engine xuất nó vào metrics. Đo thật: số từ đầu
  vào trừ số nhóm phoneme không rỗng ở output sea-g2p (sea-g2p xuất một
  nhóm cách nhau mỗi từ; từ không sinh phoneme để lộ thành thiếu nhóm).

## E. Ý tưởng vay mượn (viết lại độc lập, không copy)

- **X-Square-Robot/Qwen3TTS-Streaming** (cùng backbone Qwen3): streaming
  token-level với vòng decode ba pha `prefill → stream-while-waiting →
  flush`, phiên treo ở `WAIT_TEXT` không mất KV; MLFQ ưu tiên phiên mới để
  bảo vệ TTFA; prefix cache cho reference audio; một graph fusion cho cả
  bốn pha decode. Ta vay: vòng ba pha cho micro-batcher offline và nguyên
  tắc "cancel phải dừng được giữa frame".
- **rekuenkdr/Qwen3-TTS-streaming**: two-phase streaming + prefix caching +
  CUDA graph batch streaming; xác nhận mô hình slot + ring KV là cách chuẩn
  cho nhiều listener trên một graph (SDK đã làm đúng, ta chỉ nối vào).
- **S-LoRA** (archived 2024): unified paging cho adapter + KV, heterogeneous
  batching nhiều adapter khác rank trên một batch. Đánh giá cho thuật toán
  1: hôm nay mỗi giọng trained là một **full merged model** (~1.1 GB VRAM
  mỗi cái); Multi-LoRA thật (1 base + swap adapter) cần backbone điều kiện
  adapter per-layer — SDK hiện merge sẵn nên chưa có đường adapter runtime;
  kết luận: giữ full-model pool có trần, thiết kế cửa cho adapter-swap sau.
- **vLLM / speaches / awesome-text-to-speech**: admission control có trần,
  backpressure 503 + Retry-After, metrics Prometheus; giữ nguyên mô hình
  hiện có của server.

## Nguồn đã đọc trực tiếp

- `.venv/lib/python3.13/site-packages/vieneu/`: `v3turbo.py` (916 dòng),
  `serve.py`, `v3_turbo_serve/{engine,stream,fused,batched_acoustic,
  batched_backbone,cudagraph}.py`, `_v3_turbo_engine/{capture_lock,
  onnx_runtime_lite}.py`, `vieneu_utils/phonemize_text.py`.
- `pnnbao97/VieNeu-TTS` `finetune/{train_lora,merge_lora,make_voice}.py`
  (raw GitHub, main).
- `vieneu_finetune/` của repo này (wrapper runpy).
- Mã hiện tại: `app/{engine,train,cache,server,backends/vieneu,config,
  voices,audio}.py`.