# 🛡️ Kiến trúc Phòng thủ Đa tầng Chống Ảnh AI Thế Hệ Mới (ChatGPT, Gemini, FLUX, ...)

Tài liệu mô tả gói vá đã triển khai cho các ca `FALSE_NEGATIVE` ảnh **ChatGPT (GPT-Image-1)** / **Gemini (Imagen 3/4)** và vòng lặp tự động tìm kiếm công nghệ sinh ảnh AI mới để huấn luyện lại mô hình.

---

## 1. Sơ đồ Phòng thủ 5 Tầng & Vòng lặp Tự Huấn luyện Lại

```mermaid
flowchart LR
    I["Anh dau vao (File / MXH / Screenshot)"] --> S0["Tang 0: Provenance C2PA / XMP / EXIF + Unwrap Screenshot UI"]
    S0 -->|"Co chu ky AI"| OUT1["AI_PROVENANCE_CONFIRMED (Risk >= 0.995)"]
    S0 -->|"Bi xoa metadata"| S1["Tang 1: Dual-Stream ViT + 6D Physics (Kurtosis / PRNU / FFT / Heatmap)"]
    S1 --> S2["Tang 2: AIGeneratedImageSpecialist (HF GenAI vs Real)"]
    S2 --> S3["Tang 3: Gemini Vision Escalation (chi kich hoat vung xam)"]
    S3 --> OUT2["Ket luan hieu chuan + Chung thu CERT-DT-IMG (media_type=image)"]
    OUT2 --> Q["Hang doi Review /dfagent (HUMAN_REVIEW)"]
    Q --> SCOUT["Job/Agent: ai_generator_scout_agent.py (HF + arXiv + OpenAlex + Prod FN)"]
    SCOUT --> HARVEST["crawl_training_corpus.yml (them augmentation Screenshot & JPEG Q=65-90)"]
    HARVEST --> PLAN["scripts/agentic_mlops_planner.py (Hard Safety Gates)"]
    PLAN --> TRAIN["gpu_train_and_promote_general.yml (Kaggle/Colab GPU + Locked-Test Gate)"]
    TRAIN --> S1
```

## 2. Các Gói Vá Đã Triển khai

1. **`forensics_kernel/ai_provenance_and_screenshot.py`**
   - `ProvenanceMetadataInspector`: Quét nhị phân raw + EXIF/PNG info tìm `c2pa`, `jumb`, `trainedAlgorithmicMedia`, `OpenAI`/`ChatGPT`/`GPT-Image`, `Made with Google AI`/`Imagen`/`SynthID`, `Midjourney`, `FLUX`, `Seedream`, `Ideogram`, `Recraft`...
   - `SocialScreenshotUnwrapper`: Tự động phát hiện và cắt dải đen/UI bar của screenshot Facebook Story / Instagram Story / TikTok / Zalo trước khi đo `Laplacian`, `FFT`, `PRNU`, `kurtosis` và `SceneContext`.
2. **`forensics_kernel/ai_gen_specialist.py`**
   - `AIGeneratedImageSpecialist`: Lazy-load nhánh phân loại chuyên biệt AI-vs-Real (`Ateeqq/ai-vs-human-image-detector` → `umm-maybe/AI-image-detector` → `Organika/sdxl-detector`) độc lập với ViT face-swap.
   - `MultimodalVisionEscalator`: Kích hoạt có kiểm soát Gemini Vision REST API **chỉ khi** ảnh bị xóa metadata, không có EXIF máy ảnh thật, và xuất hiện bất thường (`kurtosis >= 14`, `PRNU >= 0.35`, `heatmap >= 0.85`, hoặc ảnh screenshot có bất thường).
3. **`web_ui/deepfake_detector.py`**
   - Khắc phục `skin_pct` bị thổi phồng trên nền nâu/be studio (tính kiểm tra chéo trong box khuôn mặt).
   - Vá điều kiện tự hủy cờ của `GenerativeAIDiffusionDetector` khi `kurtosis >= 17.5`, `PRNU >= 0.48`, `250 <= lap_var <= 650` (tránh false positive trên ảnh chụp điện thoại sắc nét `lap_var > 1200`).
   - Trả về đầy đủ `"media_type": "image"` và nhánh `dim7_ai_provenance_and_gen`.
4. **Sửa lỗi `media_type = "video"` cho ca ảnh `.jpg`:**
   - `web_ui/routes/feedback_routes.py` (`_infer_media_type`) và `web_ui/static/js/app.js` suy luận đúng `image` / `audio` / `video` theo mã `CERT-DT-IMG-` hoặc phần mở rộng file.
5. **Job/Agent Tự Động Theo Dõi Thế Hệ AI Mới & Retrain:**
   - `agents/ai_generator_scout_agent.py` + `.github/workflows/ai_generator_scout_and_retrain.yml`:
     - Chạy định kỳ hàng tuần (Chủ nhật 02:00 UTC) và sau mỗi đợt Feedback Review.
     - Tự động quét **HuggingFace Models**, **HuggingFace Datasets**, **arXiv `cs.CV`**, **OpenAlex** và **bảng `user_feedback_events` (False Negative thật)**.
     - Sinh `retrain_dispatch_manifest.json` và nối an toàn vào `crawl_training_corpus.yml` → `agentic_mlops_planner.py` → `gpu_train_and_promote_general.yml` (vẫn giữ **hard safety gates** và **locked-test promotion gate**).
