# So sánh các mã nguồn mở TTS tiếng Việt (2026-12-27)

Kết luận: không có một model "tối ưu nhất" tuyệt đối. Mỗi model tối ưu một
chiều khác nhau:

- **Tối ưu trên mỗi tham số và mỗi đồng (CPU, mô hình nhỏ, tiếng Việt thuần)**:
  **Kokoro-Vietnamese** (Kokoro-82M fine-tune, 82M tham số, 24 kHz). Đây là
  model repo này phục vụ.
- **Tối ưu chất lượng + tính năng + thông lượng GPU (48 kHz, nhân bản giọng,
  16 luồng đồng thời)**: **VieNeu-TTS v3 Turbo** (0.1B tham số, huấn luyện từ
  đầu trên ~10.000 giờ En-Vi).
- **Tối ưu nhỏ nhất có thể (6,1M tham số, chạy CPU/WASM)**: **ViFastTts**.
- **Chất lượng cao nhưng nặng và giấy phép phi thương mại**: **Viterbox**
  (Chatterbox 520M) và **F5-TTS-Vietnamese-ViVoice** (F5-TTS ~330M).

## Bảng so sánh

| Model | Kích thước | Sample rate | Kiến trúc | G2P | Giọng | Nhân bản giọng | GPU | CPU | Giấy phép |
|---|---|---|---|---|---|---|---|---|---|
| Kokoro-Vietnamese (contextboxai/iamdinhthuan) | 82M | 24 kHz | StyleTTS 2 + iSTFTNet, non-autoregressive | vig2p | 14 voicepack | Không | RTF thấp, batch được | RTF 0.25–0.50 trên runner 2 nhân (đo trong repo này) | Apache-2.0 |
| VieNeu-TTS v3 Turbo (pnnbao97/pnnbao-ump) | 0.1B | 48 kHz | Mạng riêng, train từ đầu, codec MOSS-Audio-Tokenizer-Nano, backbone Qwen3 | sea-g2p | 23–25 preset (Bắc/Trung/Nam) | Có (3–8s) | RTF 0.011–0.02 batched; 16 luồng, TTFA ~115 ms trên RTX 3060 (VRAM 1.1 GB) | RTF 0.55–0.62 fp32; 0.35–0.37 int8 (cần VNNI); TTFA 140–400 ms | Apache-2.0 |
| VieNeu-TTS v3 Nano (preview) | 48M | 24 kHz | Flow-matching, ONNX | sea-g2p | 11 preset | Có | Không | RTF 0.11–0.22, không stream từng frame | Apache-2.0 |
| ViFastTts (dvchd/vifast-oss) | 6.1M acoustic + 13.5M Vocos | 24 kHz | Acoustic nhỏ + vocoder Vocos, ONNX, WASM | tự có (số, ngày, viết tắt) | 1 (Ngọc Huyền) | Không | Không | RTF end-to-end ~0.045 | Tự do, bản tải chưa ký số |
| Viterbox (dolly-vn/iamdinhthuan) | T3 520M + S3Gen | 24 kHz (Chatterbox) | Chatterbox fine-tune trên 3000+ giờ | riêng | nhiều + clone 3–10s | Có | ~6 GB VRAM, FP16 | Chậm | CC BY-NC 4.0 |
| F5-TTS-Vietnamese-ViVoice (hynt/F5AI-Resources) | ~330M (F5-TTS) | 24 kHz | F5-TTS fine-tune trên 1000 giờ (ViVoice, VLSP21–23) | riêng | clone qua audio mẫu | Có | GPU | Chậm | cc-by-nc-sa-4.0 |
| VieNeu-TTS v1/v2 (pnnbao-ump, fork nhtha) | 0.5B (NeuTTS Air) / 0.3B | 24 kHz | NeuTTS Air fine-tune / train từ đầu; GGUF Q4/Q8 | espeak-ng | 7–10 preset | Có (3–5s) | Nhanh với lmdeploy | GGUF stream được | 0.5B Apache-2.0; 0.3B CC BY-NC 4.0; đã deprecated |

Số liệu đến từ trang mô hình và README của từng dự án, đo trên máy của tác giả
(VieNeu: i5 gen 12 + RTX 3060, Windows 11, tháng 9/2026). Số liệu của repo này
đo trên runner CPU 2 nhân (xem `production-cpu-gpu.md`). Không so sánh trực
tiếp giữa hai nhóm vì phần cứng khác nhau.

## Vì sao Kokoro-Vietnamese tối ưu trên mỗi tham số

- **Non-autoregressive**: một lần forward duy nhất cho cả câu, không vòng lặp
  token như các model codec/flow. Không có chi phí mỗi frame, nên câu ngắn
  không bị phạt.
- **82M tham số, 24 kHz**: graph ONNX nhỏ, nạp nhanh, chạy được trên CPU yếu.
  Repo này có sẵn biến thể fp16/int8 (`scripts/quantize.py`,
  `MODEL_PRECISION=fp32|fp16|int8`).
- **Đo trong repo này** (runner CPU 2 nhân, 8 request, mỗi câu ~3.3 s audio):
  RTF 0.2488 và 0.4966; latency trung bình 0.82–1.65 s; 8/8 thành công,
  0 dropped phonemes. WER offline 0.2539 (faster-whisper small int8).
- **Giấy phép Apache-2.0**, dùng thương mại tự do.
- Điểm yếu: không nhân bản giọng, không cảm xúc, tiếng Anh chỉ là fallback,
  24 kHz.

## Vì sao VieNeu v3 Turbo tối ưu về chất lượng và thông lượng

- **Train từ đầu trên ~10.000 giờ En-Vi**, không phải fine-tune: phát âm và
  prosody tiếng Việt tự nhiên hơn các bản fine-tune từ model gốc tiếng Anh.
- **48 kHz** qua codec MOSS-Audio-Tokenizer-Nano: chất lượng cao hơn rõ so với
  24 kHz của Kokoro.
- **23–25 giọng preset** ba vùng, **nhân bản giọng 3–8 s**, **cảm xúc**
  `[cười]` `[thở dài]` `[hắng giọng]`, **code-switching En-Vi**, chế độ
  conversation nhiều giọng.
- **GPU**: một CUDA graph phục vụ mọi luồng (continuous batching). RTF
  0.011–0.02 khi batch (~50 lần thời gian thực); 16 luồng đồng thời dưới
  200 ms trên RTX 3060, VRAM đỉnh 1.1 GB.
- **CPU không cần torch**: chạy ONNX, fp32 mặc định, int8 nhanh hơn ~1.6 lần
  nhưng cần CPU có VNNI.
- **API OpenAI tương thích + Docker** sẵn (`apps/openai_speech.py`,
  profile `api-gpu`/`api-cpu`).
- Điểm yếu: nặng hơn (0.1B + codec 48 kHz), nạp chậm (~19 s fp32 trên CPU),
  câu ngắn một luồng không tận dụng được batch (RTF ~0.10 trên GPU), cần
  VNNI cho int8, không có WER công bố.

## Vì sao ViFastTts nhỏ nhất nhưng kém đầy đủ nhất

- 6.1M tham số acoustic + 13.5M Vocos, 24 kHz, ONNX chạy CPU và WASM trong
  trình duyệt. RTF end-to-end ~0.045.
- Một giọng duy nhất, không nhân bản, repo trẻ, bản tải chưa ký số.
- Có sẵn chuẩn hóa số, ngày giờ, viết tắt trong model.

## Vì sao Viterbox và F5-TTS-Vietnamese không tối ưu cho serving nhẹ

- Cả hai đều là fine-tune từ model lớn (Chatterbox 520M, F5-TTS ~330M), cần
  GPU (~6 GB VRAM), không có đường ONNX CPU nhẹ.
- Giấy phép phi thương mại: CC BY-NC 4.0 (Viterbox), cc-by-nc-sa-4.0
  (F5-TTS-ViVoice).
- Phù hợp nghiên cứu hoặc sản phẩm trả phí có mua quyền, không phù hợp server
  công cộng cần giấy phép thoáng.

## Fine-tune v3 Turbo (LoRA) và trạng thái v4

- **v3 Turbo fine-tune được bằng LoRA**, pipeline chính thức nằm trong repo
  `pnnbao97/VieNeu-TTS`, thư mục `finetune/`:
  1. `uv sync --extra finetune` (torch, transformers, peft, accelerate; cần
     GPU CUDA, mặc định ~6 GB VRAM).
  2. Dữ liệu: `finetune/dataset/metadata.csv` (dòng `file_name|text`) và
     `raw_audio/`. Tất cả clip cùng một người nói, 3–15 giây, tổng 10–30 phút
     audio sạch (100–300 câu). Nhiều giọng = nhiều LoRA riêng.
  3. `uv run python finetune/prepare_dataset.py --dataset-dir finetune/dataset`
     (chạy CPU: sea-g2p phiên âm, codec MOSS mã hoá, speaker embedding 192
     chiều → `train.parquet`).
  4. `uv run python finetune/train_lora.py --data finetune/dataset/train.parquet
     --run my_voice --merge` (LoRA rank 16 trên attention + MLP, lr 2e-4,
     3 epoch, batch hiệu dụng 16, bf16).
  5. `uv run python finetune/merge_lora.py --adapter ... --out ...` (tuỳ chọn
     `--push-to-hub`), rồi `finetune/make_voice.py --audio ref.wav --name ...`
     đóng gói speaker embedding thành `voices_v3_turbo.json`.
  6. Dùng: `Vieneu(mode="v3turbo", backbone_repo="finetune/output/my_voice/merged")`.
- Có notebook Colab sẵn: `finetune/finetune_VieNeu-TTS.ipynb`.
- Hạn chế: model merge chỉ chạy GPU (PyTorch); đường CPU/ONNX dùng đồ thị
  export sẵn của model gốc nên không nhận model fine-tune. Int8/CPU không áp
  được cho giọng fine-tune.
- Nhẹ hơn fine-tune: nhân bản giọng tức thì từ clip 3–8 giây
  (`infer(ref_audio=...)`, `add_voice(...)`), không cần train.
- **v4 không fine-tune được**: đóng nguồn, chỉ chạy qua API hosted
  (`api.vieneu.io`, `vieneu.io`). Muốn giọng riêng trên v4 thì nhân bản qua
  web Studio hoặc API, không có đường train cục bộ.

## Khuyến nghị cho repo này

Repo này phục vụ Kokoro-Vietnamese trên GPUStack với FastAPI + EngineCore,
chunk grouping, length bucketing, cache LRU và backpressure. Với mục tiêu đó:

1. **Giữ Kokoro-Vietnamese làm model mặc định.** Nó tối ưu nhất cho CPU/GPU
   nhỏ, câu ngắn, độ trễ thấp, giấy phép Apache-2.0.
2. **Cân nhắc thêm VieNeu v3 Turbo như backend thứ hai** khi cần: 48 kHz,
   nhân bản giọng, nhiều giọng hơn, hoặc thông lượng GPU lớn (batch, nhiều
   luồng). Interface `Decoder`/`Phonemizer` của repo đã cho phép thêm backend
   mà không đổi API.
3. **Không chọn Viterbox/F5-TTS** cho serving mặc định vì giấy phép phi thương
   mại và trọng lượng GPU.
4. **ViFastTts** chỉ đáng theo dõi nếu cần chạy trên trình duyệt hoặc thiết bị
   rất yếu.

## Nguồn

- https://huggingface.co/contextboxai/Kokoro-Vietnamese
- https://github.com/iamdinhthuan/Kokoro-Vietnamese
- https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo
- https://github.com/pnnbao97/VieNeu-TTS
- https://pypi.org/project/vieneu/ (3.9.2, 2026-12-26)
- https://github.com/vifast-oss/ViFastTts và https://tts.vifast.org
- https://github.com/iamdinhthuan/viterbox-tts và https://huggingface.co/dolly-vn/viterbox
- https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice
- https://github.com/nhtha/vieneu-tts (fork VieNeu v1/v2)
- Đo nội bộ: `docs/research/production-cpu-gpu.md`
