# Kiến trúc Agentic MLOps Khép kín có Ràng buộc An toàn (Bounded-Autonomy Agentic MLOps) cho Hệ thống Phát hiện Deepfake Đa phương thức

> [!NOTE]
> Tài liệu này chuẩn hóa kiến trúc vận hành thực tế của hệ thống **DeepTrace** thành mô hình **Agentic MLOps có Ràng buộc An toàn** (*Hybrid Deterministic-Agentic MLOps*) để đưa vào luận án Tiến sĩ và bài báo khoa học. Mọi mô-đun, lịch chạy (UTC+7), ngưỡng khóa (`test_locked`) và ràng buộc kỹ thuật được ánh xạ trực tiếp 1–1 tới mã nguồn thực thi trong kho lưu trữ.

---

## 1. Đặt vấn đề và Định vị Khoa học

Các đường ống MLOps truyền thống (*Static CI/CD MLOps*) thường vận hành theo kịch bản tuyến tính cứng nhắc: thu thập dữ liệu theo lịch cố định, huấn luyện với siêu tham số tĩnh và tự động phát hành khi đạt một ngưỡng tổng hợp trên tập kiểm thử tĩnh. Trong bài toán phát hiện Deepfake trên mạng xã hội Việt Nam (*in-the-wild*), cách tiếp cận này bộc lộ bốn điểm yếu nghiêm trọng:

1. **Rò rỉ danh tính theo ảnh gốc (*Origin/Identity Leakage*)**: Khi sinh biến thể giả lập *Self-Blended Images (SBI)* hoặc tăng cường dữ liệu, nếu chia tách tập dữ liệu theo từng tệp sau khi sinh biến thể, các mẫu xuất phát từ cùng một ảnh/video gốc sẽ nằm ở cả tập huấn luyện và tập kiểm thử.
2. **Che khuất lỗi bởi mô hình dự phòng (*Fallback Greenwashing*)**: Khi thiếu khóa xác thực hoặc tải sai trọng số tùy chỉnh, hệ thống suy luận rơi về mô hình nền công khai (`dima806/deepfake_vs_real_image_detection`) nhưng vẫn ghi nhận báo cáo hoàn tất trên CI nếu không có bộ kiểm toán nguồn gốc trọng số (`using_custom_weights`) và dữ liệu (`data_provenance`).
3. **Ngưỡng vận hành không ổn định và sụp đổ miền (*Domain Shift*)**: Đánh giá thuần bằng chỉ số `ROC-AUC` trên tập kiểm thử tổng hợp hoặc số lượng mẫu giả bằng `0` che khuất tỷ lệ bỏ sót (*False Negative*) và báo nhầm (*False Positive*) tại ngưỡng vận hành thực tế trên ảnh nén mạng xã hội.
4. **Rủi ro tự chủ không kiểm soát (*Unbounded Autonomy*)**: Nếu giao toàn quyền quyết định cập nhật trọng số hoặc thay đổi cấu hình huấn luyện cho tác nhân LLM mà không có cổng chặn tất định (*deterministic hard gate*), hệ thống có thể tự cập nhật bằng nhãn nhiễu, rò rỉ dữ liệu hoặc cạn kiệt hạn mức GPU.

Để giải quyết bài toán này, hệ thống **DeepTrace** đề xuất mô hình **Agentic MLOps Khép kín với Quyền Tự chủ Có Ràng buộc (*Bounded Hybrid Deterministic-Agentic MLOps*)**: các tác nhân thông minh thực hiện chu trình **Cảm nhận — Lập kế hoạch — Thực thi — Kiểm chứng — Quản trị** (*Sense–Plan–Act–Verify–Govern*) để thích nghi siêu tham số và ưu tiên nhóm dữ liệu yếu, **nhưng mọi hành động thay đổi trạng thái sản xuất đều bị chặn bởi tầng Cổng An toàn Tất định ($\mathcal{G}$) không thể vượt qua**.

---

## 2. Mô hình Hóa Toán học Hệ thống Agentic MLOps

Kiến trúc vòng lặp khép kín của **DeepTrace** được hình thức hóa bằng bộ 6 thành phần:

$$\mathcal{M}_{\text{Agentic}} = \langle \mathcal{O}, \mathcal{S}, \mathcal{M}, \Pi, \mathcal{T}, \mathcal{G} \rangle$$

trong đó:

1. **Không gian Quan sát $\mathcal{O}$ (*Observation Space*)**:
   Tại thời điểm quyết định $t$, tác nhân điều phối thu thập véc-tơ trạng thái đa luồng $o_t \in \mathcal{O}$ từ các nguồn thực tế:
   - Kết quả kiểm toán 4 luồng (`general`, `human`, `audio`, `short_video`) từ `scripts/audit_benchmark_health.py` gồm trạng thái trọng số (`using_custom_weights`, `using_human_weights`), nguồn gốc dữ liệu (`data_provenance`), `roc_auc`, số mẫu giả (`tp + fn`) và tập cảnh báo $\mathcal{W}_t$ (`FALLBACK_MODEL_IN_USE`, `ZERO_AUC_OR_MISSING_FAKES`, `SYNTHETIC_SMOKE_ONLY`).
   - Tóm tắt kho dữ liệu có phiên bản `report_colab/corpus/corpus_summary.json` chứa `dataset_version`, trạng thái sẵn sàng `snapshot_readiness`, kiểm toán rò rỉ `leakage_audit` và phân bố 5 nhóm bối cảnh người Việt `cohort_breakdown` (`vn_id_official`, `vn_mature_aging`, `vn_occlusion_glasses_mask`, `vn_selfie_lifestyle`, `vn_street_outdoor`).
   - Trạng thái cổng thăng hạng `report_colab/promotion_gate/general_promotion_gate_latest.json` (`ROC-AUC`, `ECE`, `TPR@FPR=1%`, `FPR@FPR=1%`).
   - Nhật ký điều phối GPU `report_colab/promotion_gate/kaggle_dispatch_state.json`, `kaggle_run_summary_latest.json` và hàng đợi phản hồi chuyên gia `report_colab/feedback_reviews/latest_feedback_review_job.json`.
   - Trạng thái dịch vụ trực tuyến tại `/api/colab/release-status` (`active_model_sha256`, `rollback_available`).

2. **Không gian Trạng thái $\mathcal{S}$ (*Operational State Space*)**:
   Hệ thống phân loại trạng thái toàn cục $s_t \in \mathcal{S}$:
   $$\mathcal{S} = \{\texttt{HEALTHY}, \texttt{DEGRADED}, \texttt{COOLDOWN}, \texttt{HOLD}, \texttt{PROMOTED}, \texttt{ROLLBACK\_READY}\}$$

3. **Bộ nhớ Dùng chung & Kho Hiện vật Phiên bản $\mathcal{M}$ (*Shared Memory & Versioned Artifacts*)**:
   Bao gồm các tệp JSON/JSONL trạng thái trong Git (`report_colab/**`), các kho lưu trữ trên Hugging Face Hub thuộc không gian `ThangCao/*` (`ThangCao/custom-deepfake-vit`, `ThangCao/human-deepfake-vit`, `ThangCao/deeptrace-training-corpus`, `ThangCao/Threads-DFBench-Vietnamese`), kho sao lưu Google Drive, và thư mục bản trước tại `custom_vit_model/_previous_release` phục vụ khôi phục tức thời.

4. **Chính sách Lập kế hoạch Có Ràng buộc $\Pi: \mathcal{O} \to \mathcal{A}_{\text{bounded}}$ (*Bounded Planning Policy*)**:
   Hiện thực hóa tại `scripts/agentic_mlops_planner.py`. Chính sách $\Pi$ ánh xạ quan sát $o_t$ thành kế hoạch thực thi có cấu trúc JSON/Markdown (`agentic_mlops_plan_latest.json`) gồm tập siêu tham số bị kẹp biên an toàn:
   $$\text{epochs}_t = \operatorname{clip}\!\big(e_{\text{prop}}(o_t), 2, 6\big), \quad \text{batch\_size}_t = \arg\min_{b \in \{8, 16, 32\}} |b - b_{\text{prop}}(o_t)|, \quad p^{\text{SBI}}_t = \operatorname{clip}\!\big(p_{\text{prop}}(o_t), 0.10, 0.35\big)$$
   cùng danh sách xếp hạng ưu tiên nhóm dữ liệu thiếu hụt (`priority_cohorts`), các khuyến nghị khắc phục (`remediation_actions`) và chữ ký băm toàn vẹn `plan_sha256`. Các tư vấn bằng mô hình ngôn ngữ lớn (nếu được kích hoạt) chỉ đóng vai trò mô tả/giải thích không ràng buộc (*non-binding advisory*), tuyệt đối không thay đổi cờ cổng an toàn hay vượt biên kẹp.

5. **Tập Công cụ Thực thi $\mathcal{T}$ (*Tool & Execution Plane*)**:
   Gồm bộ điều phối GitHub Actions, trình đẩy hạt nhân GPU tự động không giao diện trên Kaggle miễn phí 30 giờ/tuần (`scripts/dispatch_kaggle_gpu_train.py`, `kaggle_training/kaggle_gpu_trainer.py`), trình huấn luyện liên tục (`colab_training/train_threads_continual.py`, `train_general.py`, `train_human.py`, `train_audio_fusionnet.py`, `temporal_mil_video.py`), bộ đồng bộ kết quả Kaggle về Git (`scripts/sync_kaggle_results.py`), và API phát hành/khôi phục nguyên tử (`web_ui/routes/colab_routes.py`, `forensics_kernel/release_gate.py`).

6. **Tầng Cổng An toàn Tất định $\mathcal{G}$ (*Deterministic Hard Safety Gates*)**:
   Là tập điều kiện tiên quyết bất biến $\mathcal{G}(o_t, a_t) \in \{0, 1\}$. Một hành động chuyển giao đoạn $a_t$ chỉ được phép thực thi khi thỏa mãn đồng thời 6 bất biến an toàn sau:
   - **Bất biến $\mathcal{G}_1$ (Không rò rỉ theo gốc)**: `snapshot_ready == True`, `zero_leakage == True` và `train_test_overlap == 0` theo giao thức tách nhóm theo danh tính/gốc 70/15/15 (`ORIGIN_GROUPED_DISJOINT_70_15_15`).
   - **Bất biến $\mathcal{G}_2$ (Chống trùng lặp & Bảo vệ hạn mức GPU)**: Ngăn huấn luyện lặp cùng `dataset_version` đã thăng hạng và tuân thủ thời gian làm nguội `KAGGLE_COOLDOWN_HOURS = 12` giờ (trừ khi có lệnh `force_retrain` chủ động từ người vận hành, song vẫn bị khóa nếu $\mathcal{G}_1$ không đạt).
   - **Bất biến $\mathcal{G}_3$ (Chống báo cáo giả tạo)**: Chặn phát hành nếu `using_custom_weights == False` hoặc phát hiện luồng chỉ chạy mẫu sinh tổng hợp (`SYNTHETIC_SMOKE_ONLY`).
   - **Bất biến $\mathcal{G}_4$ (Ngưỡng khóa trên `test_locked`)**: Bắt buộc ứng viên đạt `ROC-AUC >= 0.70` và `ECE <= 0.15` trên tập `cal_val`/`test_locked` cố định trước khi cho phép tải trọng số lên Hugging Face.
   - **Bất biến $\mathcal{G}_5$ (Gắn phiên bản SHA-256 & Staging nguyên tử)**: Trọng số phát hành phải ghim `hf_revision` (commit SHA cụ thể), kiểm tra SHA-256 trong vùng đệm trước khi hoán đổi với `_previous_release`.
   - **Bất biến $\mathcal{G}_6$ (Phê duyệt Con người trong Vòng lặp — HITL)**: Phản hồi từ người dùng cuối và phân tích sơ bộ từ `/dfagent` chỉ được phép đưa vào huấn luyện khi có phê duyệt thủ công (`approved_ready_for_weights > 0`), và không gắn nhãn "chứng nhận tuân thủ tự động" từ hội đồng LLM.

---

## 3. Phân rã 6 Tác nhân Chức năng (*Multi-Agent Role Decomposition*)

| STT | Tác nhân (*Agent Role*) | Mô-đun / Workflow Hiện thực | Đầu vào Chính | Đầu ra & Hành động | Bất biến An toàn Bắt buộc ($\mathcal{G}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Data Curator & Leakage Guard Agent** | `crawler/daily_pentest_pipeline.py`, `crawler/training_corpus_harvester.py`, `crawl_training_corpus.yml`, `threads_crawler_data_ingestion.yml` | Nguồn ảnh thật VN, luồng Threads/FB/IG, phản hồi `/dfagent` | Snapshot phiên bản `vYYYYMMDD-<hash>`, `training_corpus_manifest.jsonl`, `corpus_summary.json` | Chia nhóm theo gốc 70/15/15 (`train_test_overlap == 0`), đường dẫn tương đối di động |
| 2 | **Meta-Planner & Orchestrator Agent** | `scripts/agentic_mlops_planner.py`, `gpu_train_and_promote_general.yml` | Quan sát 4 luồng, `corpus_summary.json`, `general_promotion_gate_latest.json`, `kaggle_dispatch_state.json`, `latest_feedback_review_job.json` | `agentic_mlops_plan_latest.json`/`.md`, `should_train`, tham số kẹp biên (`epochs`, `batch_size`, `sbi_prob`), `priority_cohorts` | Kẹp biên cứng $[2,6] \times \{8,16,32\} \times [0.10, 0.35]$, `cooldown 12h`, bất biến $\mathcal{G}_1,\mathcal{G}_2$ |
| 3 | **Continual Training & Calibration Agent** | `scripts/dispatch_kaggle_gpu_train.py`, `kaggle_training/kaggle_gpu_trainer.py`, `colab_training/train_threads_continual.py`, `train_general.py`, `train_human.py`, `train_audio_fusionnet.py`, `temporal_mil_video.py`, `scripts/sync_kaggle_results.py` | Gói `dataset_version` trên HF, tham số từ Meta-Planner | Trọng số `model.safetensors`, `weights_general.pt`, `weights_human.pt`, hiệu chỉnh Platt/nhiệt độ, `kaggle_run_summary_latest.json` | Không rò rỉ tệp `.env`/bí mật vào kernel công khai; tự thu hồi log khi lỗi |
| 4 | **Adversarial Verifier & Anti-Fallback Auditor Agent** | `benchmark/eval_general_promotion_gate.py`, `scripts/audit_benchmark_health.py`, `daily_benchmark_general.yml`, `daily_benchmark_human.yml`, `daily_short_video_pentest.yml`, `daily_audio_pentest.yml`, `daily_benchmark.yml`, `threads_pentest_job.yml` | Ứng viên checkpoint, tập `test_locked`, báo cáo pentest 4 luồng | `general_promotion_gate_latest.json`, cảnh báo `::warning::` (`FALLBACK_MODEL_IN_USE`, `SYNTHETIC_SMOKE_ONLY`, `ZERO_AUC_OR_MISSING_FAKES`) | Cấm thăng hạng nếu thiếu trọng số tùy chỉnh hoặc không đạt `AUC >= 0.70`, `ECE <= 0.15` |
| 5 | **Release, Deployment & Rollback Agent** | `forensics_kernel/release_gate.py`, `web_ui/routes/colab_routes.py`, `web_ui/benchmark_aggregator.py` | Callback có ký HMAC từ HF commit SHA đã duyệt, `/api/colab/release-status` | Tải staging kiểm tra SHA-256, hoán đổi `custom_vit_model/`, hiển thị trực tiếp lên `/benchmark/` | Bắt buộc khóa `hf_revision`, xác minh chữ ký callback và lưu `_previous_release` để rollback |
| 6 | **HITL Feedback Triage & Governance Agent** | `feedback_review_job.yml`, `/dfagent`, `training_digest_scheduler.yml` | Mẫu nghi ngờ do người dùng báo cáo, log kiểm định hàng ngày | `latest_feedback_review_job.json`, báo cáo tổng hợp hàng ngày/tuần/tháng | Tách biệt giai đoạn phân loại sơ bộ và phê duyệt con người; ký số báo cáo chỉ nhằm xác minh toàn vẹn dữ liệu |

---

## 4. Sơ đồ Luồng Điều phối Khép kín (*Architecture Diagram*)

```mermaid
flowchart LR
    subgraph SENSE["1. Sense & Data Curation (O)"]
        CRAWL["Data Curator Agent\n(crawl_training_corpus & threads)"]
        AUDIT["Anti-Fallback Auditor\n(scripts/audit_benchmark_health.py)"]
        HITL["HITL Queue & /dfagent\n(latest_feedback_review_job.json)"]
    end

    subgraph PLAN["2. Bounded Meta-Planner (Pi)"]
        PLANNER["Meta-Planner Agent\n(scripts/agentic_mlops_planner.py)\nClip: epochs[2..6], bs{8,16,32}, sbi[0.10..0.35]"]
    end

    subgraph GATE1["3. Hard Safety Gates (G1, G2)"]
        G_IN{"Snapshot Ready &\nZero Leakage &\nCooldown >= 12h?"}
    end

    subgraph ACT["4. Act & Verify (T)"]
        KAGGLE["Kaggle GPU AutoTrainer\n(dispatch_kaggle_gpu_train.py)"]
        PROMO["Locked Gate Verifier\n(eval_general_promotion_gate.py)\nAUC >= 0.70, ECE <= 0.15"]
        SYNC["Result Synchronizer\n(sync_kaggle_results.py)"]
    end

    subgraph GATE2["5. Release Gate & Governance (G3-G6)"]
        REL["Atomic Staging & Rollback\n(release_gate.py / colab_routes.py)\nHF Commit SHA + SHA-256 Check"]
        UI["Benchmark Telemetry\n(/benchmark & audit_benchmark_health.py)"]
    end

    CRAWL -->|"dataset_version + 70/15/15 split"| PLANNER
    AUDIT -->|"4-stream warnings"| PLANNER
    HITL -->|"approved_ready count"| PLANNER
    PLANNER -->|"agentic_mlops_plan_latest.json"| G_IN
    G_IN -->|"Hold (Record Plan Only)"| UI
    G_IN -->|"Pass"| KAGGLE
    KAGGLE --> PROMO
    PROMO -->|"Fail Gate (Keep Prod Unchanged)"| SYNC
    PROMO -->|"Pass Gate + Pin HF SHA"| REL
    KAGGLE --> SYNC
    SYNC --> UI
    REL -->|"Live /api/colab/release-status"| UI
    UI -->|"Closed-Loop Feedback State"| AUDIT
```

---

## 5. Lịch Vận hành Khép kín 24 Giờ (Giờ Việt Nam — UTC+7)

Toàn bộ các tác nhân được đồng bộ hóa theo chuỗi nhân quả trong ngày để đảm bảo dữ liệu mới được thu thập, huấn luyện trên GPU, đồng bộ kết quả về Git, kiểm chuẩn 4 luồng và tổng hợp báo cáo trong cùng một chu kỳ 24 giờ:

| Giờ (UTC+7) | Biểu thức Cron (UTC) | Workflow GitHub Actions | Tác nhân Thực thi & Vai trò |
| :--- | :--- | :--- | :--- |
| **06:30 / 06:35** (T2, T4, T6) | `30 23 * * 0,2,4` / `35 23 * * 0,2,4` | `test_hf_token.yml` & `test_gdrive_oauth.yml` | Kiểm tra sức khỏe sớm khóa `HF_TOKEN` (`ThangCao/*`) và `GDRIVE_REFRESH_TOKEN` |
| **07:00** (Hằng ngày) | `0 0 * * *` | `threads_crawler_data_ingestion.yml` | Data Curator thu thập dữ liệu mạng xã hội tiếng Việt trên Threads/FB/IG |
| **07:30 & 19:30** | `30 0,12 * * *` | `crawl_training_corpus.yml` | Tạo snapshot `dataset_version` không rò rỉ (70/15/15) & xuất bản lên HF/Drive |
| **Sau Scale-Up (~07:40 & 19:40)** | `workflow_run` | `gpu_train_and_promote_general.yml` | **Meta-Planner Agent** lập kế hoạch kẹp biên -> **Kaggle GPU Agent** huấn luyện & kiểm cổng |
| **09:30 & 21:30** | `30 2,14 * * *` | `sync_kaggle_results.yml` | Kéo `kaggle_run_summary.json` & `general_promotion_gate_latest.json` từ Kaggle về Git |
| **10:30** | `30 3 * * *` | `daily_benchmark_general.yml` | Kiểm chuẩn General Vision (sau sync 09:30) + Audit chống fallback |
| **10:45** | `45 3 * * *` | `daily_benchmark_human.yml` | Kiểm chuẩn Human Multimodal (sau sync 09:30) + Audit chống fallback |
| **11:00 & 23:00** | `0 4,16 * * *` | `daily_short_video_pentest.yml` | Pentest Video ngắn đa nền tảng + Audit chống mẫu giả tổng hợp |
| **11:15 & 23:15** | `15 4,16 * * *` | `daily_audio_pentest.yml` | Pentest Audio đa kênh + Audit tỷ lệ mẫu manifest thực |
| **11:30** | `30 4 * * *` | `daily_benchmark.yml` | Đối sánh công cụ thương mại & kiểm tra trạng thái sản xuất live |
| **20:00** | `0 13 * * *` | `threads_pentest_job.yml` | Pentest ngoài miền ban tối trên mẫu Threads vừa thu thập (`--mode eval_only`) |
| **Mỗi 4 giờ** | `0 */4 * * *` | `feedback_review_job.yml` | Phân loại sơ bộ hàng đợi phản hồi `/dfagent` chờ con người duyệt |
| **23:30** (+ CN 23:45, mùng 1 23:55) | `30 16 * * *` | `training_digest_scheduler.yml` | Tổng hợp nhật ký huấn luyện & sức khỏe hệ thống cuối ngày |

---

## 6. Đối sánh với MLOps Tĩnh & Vị thế Bảo vệ Luận án

### 6.1. So sánh Static CI/CD MLOps vs. DeepTrace Bounded Agentic MLOps

| Tiêu chí Kỹ thuật | Static CI/CD MLOps (Truyền thống) | DeepTrace Bounded-Autonomy Agentic MLOps |
| :--- | :--- | :--- |
| **Lập lịch siêu tham số** | Giá trị cứng trong YAML (`epochs=4, sbi=0.15`) | **Meta-Planner** tự điều chỉnh theo `ROC-AUC`, `ECE`, hàng đợi `/dfagent` trong biên kẹp an toàn $\Pi$ |
| **Ưu tiên thu thập dữ liệu** | Crawl đồng đều hoặc ngẫu nhiên | **Rank Priority Cohorts** xếp hạng nghịch đảo theo kích thước 5 nhóm bối cảnh VN |
| **Phát hiện báo cáo sai lệch** | Chỉ kiểm tra mã thoát tiến trình (`exit code 0`) | **Anti-Greenwashing Auditor** phát hiện `FALLBACK_MODEL_IN_USE`, `ZERO_AUC_OR_MISSING_FAKES`, `SYNTHETIC_SMOKE_ONLY` |
| **Phân tách dữ liệu & chống rò rỉ** | Dễ rò rỉ khi sinh SBI trước khi split | Bất biến $\mathcal{G}_1$: khóa chia theo danh tính/ảnh gốc 70/15/15 trước khi tạo biến thể |
| **Cơ chế phát hành & khôi phục** | Ghi đè trực tiếp trọng số khi xong job | Ghim `hf_revision`, staging + kiểm tra SHA-256 + lưu `_previous_release` để rollback |
| **Vai trò con người & LLM** | Thủ công toàn bộ hoặc tự động mù quáng | **HITL `/dfagent`**: AI gợi ý/lọc sơ bộ, chỉ con người duyệt mới được nạp trọng số |

### 6.2. Giới hạn Nghiên cứu Trung thực (*Honest Limitations for PhD Defense*)

Để bảo đảm tính chặt chẽ khoa học khi bảo vệ luận án Tiến sĩ, kiến trúc này xác định rõ các giới hạn hiện tại:
1. **Ràng buộc tài nguyên tính toán miễn phí**: Việc huấn luyện tự động phụ thuộc hạn mức 30 giờ/tuần của Kaggle GPU miễn phí, do đó bắt buộc duy trì cửa sổ làm nguội 12 giờ (`KAGGLE_COOLDOWN_HOURS`) và kích thước lô tối đa trong tập $\{8, 16, 32\}$.
2. **Độ trễ đồng bộ dữ liệu đa phương thức thực tế**: Trong giai đoạn luồng Audio/Video chưa thu thập đủ mẫu gán nhãn ngoài miền đã xác minh nguồn, `audit_benchmark_health.py` chủ động gắn cờ `SYNTHETIC_SMOKE_ONLY` để ngăn đưa nhầm số liệu kiểm thử khói vào bảng kết quả chính của luận án.
3. **Phạm vi chữ ký số và tư vấn LLM**: Chữ ký mật mã trên báo cáo giám định chỉ chứng minh tính toàn vẹn dữ liệu (*integrity verification*) kể từ lúc xuất báo cáo; các đề xuất từ LLM (nếu dùng) chỉ là gợi ý tham khảo, không cấu thành chứng nhận tuân thủ pháp lý tự động.
