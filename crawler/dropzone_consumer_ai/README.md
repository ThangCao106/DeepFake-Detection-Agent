# 📥 Dropzone: Thư Mục Kéo Thả Mẫu Fake Đối Kháng (Consumer AI)

Thư mục này phục vụ cho việc tiếp nhận các mẫu Deepfake / Generative AI độc lạ được tạo trực tiếp từ giao diện web của các công cụ hàng đầu:
- **Canva Magic Media**
- **Meta AI Imagine**
- **Google Gemini (Imagen 3)**
- **ChatGPT Plus (DALL-E 3 / GPT-4o)**
- **Midjourney v6 / FLUX.1 Pro**

---

### Nhập mẫu có nguồn

Lưu media trong thư mục này và thêm từng mẫu vào `provenance.jsonl`. Mỗi dòng ghi tên tệp tương đối, nhóm can thiệp, công cụ và liên kết nguồn thực tế. Có thể nhập ảnh, video hoặc audio. Với nhiều biến thể của cùng một bản gốc, dùng chung `origin_id`.

```json
{"filename":"clip.mp4","subfolder":"04_manipulated_commercial_frontier","generator":"tên công cụ thực tế","source_url":"https://example.org/original-post","origin_id":"ma-ban-goc"}
```

Dùng `02_manipulated_faceswap`, `03_manipulated_openweight`, `04_manipulated_commercial_frontier` hoặc `05_manipulated_autoregressive` theo nguồn của mẫu. Trường `vietnamese_category` dành cho ảnh/video đã được phân nhóm. Tệp chưa có dòng nguồn sẽ chờ bổ sung metadata.

Job ngày lưu media theo SHA-256 tại `Thread_Data/YYYY-MM-DD/<nhóm>/`. Manifest gần nhất nằm ở `dataset_manifest.jsonl`; lịch sử các lô và số lượng thiếu nằm trong `batches/`. Track tiếng trích từ video dùng chung nguồn với video và được thống kê riêng. Job corpus đọc nguồn độc lập trong bảy ngày gần nhất và lưu gói tại `training_corpus/<dataset_version>/`.
