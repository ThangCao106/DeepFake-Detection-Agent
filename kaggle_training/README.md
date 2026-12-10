# Hướng Dẫn Bật Autostart GPU Miễn Phí (30 Giờ/Tuần) Với Kaggle API

Luồng autostart dùng [gpu_train_and_promote_general.yml](../.github/workflows/gpu_train_and_promote_general.yml) để tự động đẩy kernel headless ([kaggle_gpu_trainer.py](./kaggle_gpu_trainer.py)) lên GPU của Kaggle (`T4`/`P100`) ngay sau khi `crawl_training_corpus.yml` hoàn thành snapshot mới — **không cần mở trình duyệt Colab** và vẫn giữ nguyên [Colab_Pro_Scheduled_Runner.ipynb](../colab_training/Colab_Pro_Scheduled_Runner.ipynb) để chạy thủ công khi cần.

## Cài đặt 1 lần duy nhất (khoảng 3 phút)

### 1. Lấy Kaggle API Token
1. Đăng nhập https://www.kaggle.com/ (bật Phone Verification trong **Settings** để dùng GPU + Internet trên Kaggle).
2. Vào **Settings → API → Create New Token** (token mới bắt đầu bằng `KGAT_...`) hoặc dùng mục **Legacy API Key** nếu tải file `kaggle.json`.

### 2. Khai báo GitHub Repository Secrets & Variables
Vào **Repo Settings → Secrets and variables → Actions** trên GitHub:
- **Repository secrets** (khuyến nghị dùng chuẩn mới `KAGGLE_API_TOKEN`, đồng thời hỗ trợ tự động cả `KAGGLE_KEY`):
  - `KAGGLE_USERNAME` = tên handle profile Kaggle của bạn (phần `<username>` trong `https://www.kaggle.com/<username>`)
  - `KAGGLE_API_TOKEN` = chuỗi token `KGAT_...` mới tạo *(hoặc dùng `KAGGLE_KEY` nếu dùng key cũ / dán nhầm `KGAT_...` vào `KAGGLE_KEY` — script đều tự nhận)*
- **Repository variables**:
  - `ENABLE_KAGGLE_GPU_CI` = `true`
  - *(Tùy chọn)* `KAGGLE_KERNEL_SLUG` = `deeptrace-gpu-autotrainer`

### 3. Tạo Kaggle User Secrets (tuyệt đối không lưu secret vào Git)
Khi tạo/chạy thử kernel lần đầu trên Kaggle (**Add-ons → Secrets** trong giao diện Notebook/Script Kaggle) hoặc trong mục **Account → Secrets**, tạo các secret trùng tên sau:
- `HF_TOKEN`: Hugging Face token có quyền đọc/ghi `ThangCao106/*`
- `COLAB_CALLBACK_SECRET`: khớp với secret trên `deeptrace.io.vn`

## Vận hành
- **Tự động**: mỗi khi **Daily Facebook, Instagram and Threads Crawl** hoặc **Scheduled Multi-Source Training Corpus Crawler (Scale-Up)** hoàn thành thành công với dữ liệu mới (`+daily-<sha8>` hoặc `dataset_version` mới), GitHub Actions tự đẩy `kaggle kernels push` → Kaggle GPU tự tải snapshot từ Hugging Face Datasets, train Vision + Spectral + Human, kiểm định promotion gate trên `test_locked`, đẩy checkpoint có `revision` lên Hugging Face Models và gọi webhook hot-reload về `https://deeptrace.io.vn/api/colab/callback`.
- **Kiểm thử nhanh từ GitHub Actions**:
  1. Chạy **Actions → Daily Facebook, Instagram and Threads Crawl → Run workflow** để kiểm tra toàn chuỗi auto-trigger Crawl → Kaggle GPU Autostart.
  2. Hoặc chạy trực tiếp **Actions → GPU Train & Promote General Vision Checkpoint → Run workflow**, chọn `backend: kaggle`, bật `force_retrain: true` (và bật `wait_for_kaggle` nếu muốn GitHub Actions đợi đến khi Kaggle chạy xong).
- **Thủ công trên Google Colab Pro**: mở [Colab_Pro_Scheduled_Runner.ipynb](../colab_training/Colab_Pro_Scheduled_Runner.ipynb) và chạy từng cell như bình thường.
