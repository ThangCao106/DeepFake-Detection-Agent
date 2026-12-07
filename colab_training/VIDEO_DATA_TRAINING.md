# Chuẩn bị dữ liệu và huấn luyện mô hình thị giác cho video ngắn, livestream

Chạy lệnh từ thư mục `DeepFake-Detection-Agent`. Pipeline dùng PyTorch, NumPy, OpenCV và scikit-learn. Đầu ra là checkpoint ứng viên cho nghiên cứu. Bộ chấm video có thể ghi điểm ứng viên vào chứng thư để so sánh với quyết định hiện hành.

## Chọn dữ liệu theo câu hỏi

| Nguồn | Cách dùng |
| --- | --- |
| Clip Việt Nam có nguồn và quyền sử dụng xác minh được | Lấy video có người nói, bán hàng, tin tức và cả cảnh không có người. Lưu phiên bản gốc, bản cắt, bản nén và bản thực sự đã tải qua nền tảng. Giữ các phiên bản cùng nguồn trong một tập. Dành riêng một nền tảng hoặc giai đoạn thu thập để kiểm tra chuyển miền. |
| Video có mặt và tiếng | Gán hai nhãn độc lập cho bốn tổ hợp hình/tiếng thật–giả. Giữ cả lồng tiếng hợp lệ, người nói ngoài hình, nhạc nền và bộ lọc làm đẹp. Bộ chấm thị giác học từ nhãn hình. Âm thanh giả trên hình thật là ca âm tính đối với nhánh này. [MOZAIC](https://arxiv.org/abs/2611.31301) |
| Livestream Việt Nam | Lưu clip hoặc phiên có đồng hồ phương tiện, mốc bắt đầu/kết thúc thao tác hình giả và nhiều giờ luồng thật. Tách phiên ghi thực tế qua mạng với phát lại tệp. Cắt ở ranh giới đổi nguồn hoặc người khi đánh giá theo người. Ghi nhật ký mất hình, che mặt, chuyển cảnh và gián đoạn. |
| Dữ liệu đối chứng quốc tế | SLOP thích hợp cho bài toán sinh toàn khung trên mạng xã hội. VAVD cung cấp nguồn người nói tiếng Việt để kiểm tra bám mặt và chất lượng tín hiệu. Cần thẩm định nguồn trước khi gán nhãn xác thực. [SLOP](https://huggingface.co/datasets/matybohacek/slop) · [VAVD](https://huggingface.co/datasets/btlam/VAVD) |

## Manifest JSONL

Mỗi dòng đại diện một tệp. Chia thành `train`, `dev`, `calibration`, `test` theo nhóm **trước** khi tạo cửa sổ. Tệp gốc và các bản ghép cặp, bản tải lại hoặc đoạn cắt dùng chung `source_id`. Ghi mọi ID người nói đã biết. Các ID nguồn, người nói, tài khoản và phiên đã biết chỉ thuộc một tập. Ghi `[]` cho người nói chưa biết và `null` cho phiên hoặc tài khoản chưa biết. Thống kê tỷ lệ thiếu ID khi báo cáo. Hai tệp trùng SHA-256 bị từ chối dù tên khác nhau.

Ví dụ cấu trúc một dòng, với đường dẫn và SHA-256 minh họa cần thay bằng dữ liệu thật.

```json
{"clip_id":"clip-017-cut1","source_id":"recording-017","speaker_ids":["speaker-09"],"account_id":"creator-08","session_id":"session-017","platform":"youtube_shorts","file_path":"media/clip-017-cut1.mp4","sha256":"<SHA-256 của chính tệp>","duration_sec":12.0,"split":"train","visual_label":"fake","audio_label":"real","visual_segments":[[3.0,5.5]],"generator_family":"family-A","label_source":"review/017.json","data_kind":"empirical"}
```

- `file_path` tương đối so với vị trí manifest hoặc là đường dẫn tuyệt đối. Tính digest bằng `Get-FileHash -Algorithm SHA256` hoặc `sha256sum` và lưu chuỗi hex chữ thường. `duration_sec` là thời lượng media theo giây. Huấn luyện/đánh giá kiểm tra với đồng hồ khung giải mã.
- `visual_label` nhận `real` hoặc `fake`. `visual_segments` nhận `[]` cho hình thật, chuỗi `"full"` cho giả toàn thời lượng, hoặc các khoảng `[đầu, cuối)` theo giây kể từ khung đầu. Nếu chỉ biết clip có đoạn giả mà chưa biết biên, cần gán biên trước khi dùng cho TCN. `audio_label` nhận `real`, `fake` hoặc `unknown`.
- `label_source` trỏ đến biên bản thẩm định, hồ sơ gốc hoặc nhật ký thao tác có thể kiểm tra. Nội dung trường này do người lập dữ liệu xác minh. `generator_family` có thể nhận `null` nếu chưa biết. Dùng ID thống nhất giữa mọi biến thể của một họ.
- `data_kind=smoke` dành cho fixture kiểm thử. Bộ train từ chối trộn fixture với `empirical`. Mỗi tập cần có cả hai lớp hình. Lệnh validate thống kê số nguồn, tổ hợp nhãn hình/tiếng, số giờ hình thật khai báo và số clip thiếu ID người nói hoặc tài khoản. Lưu phiên bản manifest đã khóa cùng báo cáo và checkpoint. Các lát phương ngữ, điều kiện mạng, mức nén, kiểu reupload có thể lưu ở các cột bổ sung để phân tích sau.

## Train và đánh giá

Các đường dẫn dưới đây minh họa cho manifest do nhóm nghiên cứu lập. Chọn ngân sách báo nhầm trước khi mở tập test. Dùng tùy chọn `--holdout-generator TEN_HO` nếu muốn kiểm tra họ đó chỉ xuất hiện ở test.

```powershell
python -m colab_training.train_causal_video validate data/short_live_vi.jsonl
python -m colab_training.train_causal_video train data/short_live_vi.jsonl --checkpoint runs/candidates/visual_tcn.pt --epochs 12 --false-alerts-per-hour 1 --seed 2026
python -m colab_training.train_causal_video evaluate data/short_live_vi.jsonl --checkpoint runs/candidates/visual_tcn.pt
python -m colab_training.temporal_mil_video --manifest data/short_live_vi.jsonl --output-dir runs/candidates/mil --epochs 25
```

TCN dùng 48 giá trị màu và 16 giá trị phổ trên toàn khung, lấy mẫu 2 Hz. Hai lớp tích chập dùng 32 kênh, kernel 3 và dilation 1, 2 với đệm trái. Mỗi điểm nhìn tối đa 7 quan sát, từ khung hiện tại lùi ba giây khi lấy mẫu đều. Cross-entropy nhị phân dùng nhãn hình tại từng mốc. Chọn epoch theo BCE trung bình trên các clip dev. Trên calibration, thử ngưỡng từ 0 đến 1 với bước 0,01. Trong các ngưỡng đạt ngân sách báo nhầm, ưu tiên recall trong 5 giây, tiếp theo recall trong 2 giây, ít báo nhầm hơn, rồi ngưỡng cao hơn. Test dùng ngưỡng khóa, đối chiếu SHA-256 manifest và báo thêm kết quả theo nền tảng.

Một sự kiện cảnh báo bắt đầu khi điểm chuyển từ dưới hoặc bằng ngưỡng sang trên ngưỡng. Lần cảnh báo đầu trong khoảng giả quyết định độ trễ. Các sự kiện bị bỏ sót vẫn thuộc mẫu số recall. Báo tổng giờ clip **hình thật**, số lần báo nhầm, tỷ lệ quan sát có điểm, AP/AUROC cấp clip, số sự kiện bỏ sót và p50/p95 độ trễ đối với sự kiện phát hiện được. Ngưỡng được chọn với ngân sách thực nghiệm trên calibration. Khoảng tin cậy theo phiên, so sánh ghép cặp và độ trễ từ truyền mạng tới giao diện cần được đo thêm trước quyết định phát hành.

MIL dùng 24 vị trí trên toàn tệp và học nhãn cấp clip. Khi truyền `--manifest` hoặc đặt `DEEPTRACE_VIDEO_TRAIN_MANIFEST`, MIL chỉ lấy train/dev từ manifest. Job cũ dùng dữ liệu suy nhãn theo tên tệp mang nhãn `legacy_heuristic` trong metadata. Khi dùng Colab để huấn luyện ứng viên nghiên cứu, chạy các lệnh module bên trên trong checkout, lưu dưới `runs/candidates`. Lệnh hiệu chuẩn và đánh giá theo sự kiện ở trên dành cho TCN.

## Đọc điểm ứng viên

Đặt `DEEPTRACE_CAUSAL_VIDEO_CHECKPOINT` thành đường dẫn checkpoint TCN khi khởi động ứng dụng. Khi chấm tệp, trường `temporal_visual_candidate` ở kết quả và chứng thư ghi điểm cực đại, thời điểm, ngưỡng, nguồn dữ liệu train và SHA-256 checkpoint. Trường `temporal_mil_baseline` chứa điểm MIL nếu đã nạp checkpoint tương ứng. Hai trường là điểm nghiên cứu độc lập với phán quyết tổng hợp. Chạy kiểm thử mô hình và phép đo theo sự kiện bằng `python -m unittest discover -s tests -p test_causal_video.py`. Để tái lập kiểm tra chấm tệp và hai API Flask, chạy `python -m unittest discover -s tests -p test_live_visual_integration.py` trong môi trường ứng dụng có checkpoint ảnh cục bộ.

Đối với luồng, gửi JSON đến `POST /api/live-stream-audit/window` hoặc `/dfagent/api/live-stream-audit/window`. Trường `frames` chứa 1–7 phần tử `{"time_sec": 1.5, "image_base64": "..."}` theo thứ tự tăng dần của **cùng phiên, cùng cảnh**. Client giữ 7 quan sát gần nhất, lấy mẫu mỗi 0,5 giây và xóa bộ đệm khi đổi phiên, nguồn hoặc cảnh. Gửi JPEG/PNG thu nhỏ. API chấm điểm tại khung cuối. Một khung hoặc khung đầu sau gián đoạn trả `INSUFFICIENT_EVIDENCE`. Sai thứ tự trả HTTP 400. Thiếu checkpoint trả HTTP 503. Endpoint ảnh đơn đang dùng trên Android tiếp tục trả kết quả ảnh đơn. Để đánh giá livestream thực tế còn cần thu thời gian tại đầu nhận và lúc giao diện hiển thị cảnh báo.
