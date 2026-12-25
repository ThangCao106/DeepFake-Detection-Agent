# Kiến trúc Agent Harness Khép kín có Ràng buộc An toàn (Bounded-Autonomy Agent Harness) cho Hệ thống Phát hiện Deepfake Đa phương thức

> [!NOTE]
> Tài liệu này chuẩn hóa bước tiến hóa kiến trúc thực tế của hệ thống **DeepTrace** từ **Static CI/CD MLOps → Agentic MLOps → Bounded-Autonomy Agent Harness** ($\text{Agent} = \text{Model} + \text{Harness}$) để đưa vào luận án Tiến sĩ và bài báo khoa học. Toàn bộ 11 tác nhân thuộc 4 tầng (*4-Plane*), các bộ kiểm chứng tất định L1/L2/L3, bộ ngắt mạch (*circuit breaker*) và kết quả **Walk-Forward Historical Policy Backtest** đều ánh xạ trực tiếp 1–1 tới mã nguồn thực thi và nhật ký lịch sử trong kho lưu trữ.

---

## 1. Đặt vấn đề và Nền tảng Nghiên cứu Agent Harness (2025–2026)

Các đường ống MLOps tĩnh truyền thống (*Static CI/CD MLOps*) vận hành tuyến tính theo ngưỡng điểm tổng hợp cố định, dẫn tới bốn rủi ro hệ thống trong bài toán phát hiện Deepfake trên mạng xã hội Việt Nam (*in-the-wild*): (1) rò rỉ danh tính theo ảnh gốc (*Origin/Identity Leakage*), (2) hiệu ứng báo cáo xanh giả tạo khi rơi về mô hình dự phòng (`FALLBACK_MODEL_IN_USE`) hoặc chạy mẫu sinh tổng hợp (`SYNTHETIC_SMOKE_ONLY`), (3) sụp đổ ngưỡng vận hành (*operating-threshold collapse*, ví dụ `ROC-AUC = 1.0` nhưng `TPR = 0.0`), và (4) rủi ro tự chủ không kiểm soát nếu giao quyền cập nhật trọng số trực tiếp cho LLM.

Các nghiên cứu mới nhất giai đoạn 2025–2026 đánh dấu sự dịch chuyển mô hình sang **Kỹ thuật Vỏ bọc Tác nhân (*Agent Harness Engineering*)** theo nguyên lý $\text{Agent} = \text{Model} + \text{Harness}$:
- **Tách biệt 3 lớp thời gian chạy (*Decoupled Session–Harness–Sandbox*)**: *Session* lưu vết sự kiện/hành động ngoài ngữ cảnh theo dạng nối thêm (*append-only trace log*), *Harness* điều phối vòng lặp trạng thái tất định và cổng chặn công cụ, còn *Sandbox* cô lập thực thi huấn luyện/đánh giá khỏi khóa bí mật sản xuất (*Harness Engineering: Anatomy, Architecture, and Evolution*, `arXiv:2609.00006`).
- **Tách vai trò và chống tự chấm điểm (*Role Separation & Independent Verifiers*)**: nhằm khắc phục ba chế độ lỗi dài hạn (*Context Rot*, *Context Anxiety*, *Flawed Self-Grading*), tác nhân lập kế hoạch/thực thi không bao giờ tự chấm điểm đầu ra của chính mình mà phải đi qua bộ kiểm chứng chương trình tất định (*Code as Agent Harness*, `arXiv:2605.18747`).
- **Đánh giá cặp `(Model, Harness)` và tiến hóa dựa trên quan sát**: báo cáo hiệu năng trên cặp mô hình–harness thay vì mô hình đơn lẻ (*Harness-Bench*, `arXiv:2605.27922`) và đóng kín vòng `evaluate → analyze → improve` bằng nhật ký quan sát (*Agentic Harness Engineering*, `arXiv:2604.25850`).
- **Ràng buộc thực thi tất định cho miền yêu cầu kiểm toán**: sử dụng máy trạng thái hữu hạn và bộ chặn công cụ cứng cho MLOps và kiểm định hồi cứu (*Harness Engineering for Predictable Agentic Systems*, `arXiv:2608.26197`).

---

## 2. Mô hình Hóa Toán học Kiến trúc Agent Harness ($\mathcal{H}_{\text{Agent}}$)

Hệ thống **DeepTrace** tiến hóa từ mô hình lập kế hoạch cũ $\mathcal{M}_{\text{Agentic}} = \langle \mathcal{O}, \mathcal{S}, \mathcal{M}, \Pi, \mathcal{T}, \mathcal{G} \rangle$ lên bộ **5 thành phần Bounded-Autonomy Agent Harness**:

$$\mathcal{H}_{\text{Agent}} = \Big\langle \mathcal{M}_{\text{C-Dec-POMDP}}, \, \mathcal{V}_{\text{Triad}}^{3\text{-vote}}, \, \mathcal{W}_{\text{Prop}}, \, \mathcal{G}_{\text{Veto}}^{L1..L3}, \, \mathcal{T}_{\text{DiLLS}} \Big\rangle$$

1. **$\mathcal{M}_{\text{C-Dec-POMDP}}$ (Lõi Điều phối MLOps có Ràng buộc)**:
   Tương ứng với không gian quan sát đa luồng $\mathcal{O}$, trạng thái $\mathcal{S} = \{\texttt{HEALTHY}, \texttt{DEGRADED}, \texttt{COOLDOWN}, \texttt{HOLD}, \texttt{PROMOTED}, \texttt{ROLLBACK\_READY}\}$, và chính sách lập kế hoạch kẹp biên cứng (`scripts/agentic_mlops_planner.py`):
   $$\text{epochs}_t = \operatorname{clip}\!\big(e_{\text{prop}}(o_t), 2, 6\big), \quad \text{batch\_size}_t = \arg\min_{b \in \{8, 16, 32\}} |b - b_{\text{prop}}(o_t)|, \quad p^{\text{SBI}}_t = \operatorname{clip}\!\big(p_{\text{prop}}(o_t), 0.10, 0.35\big)$$
   Meta-Planner tích hợp **tín hiệu bàn giao từ Backtest (`retrain_handoff_manifest.json`)** và **Bộ ngắt mạch (*Circuit Breaker*)** ngắt điều phối tự động sau `consecutive_error_limit = 3` lỗi Kaggle liên tiếp để bảo vệ hạn mức GPU 30 giờ/tuần.
2. **$\mathcal{V}_{\text{Triad}}^{3\text{-vote}}$ (Hội đồng Bỏ phiếu Độc lập 3 Tác nhân)**:
   Tại `agents/triad_council_engine.py`, ba tác nhân `A2_G` (Gemini), `A2_M` (Meta Muse — phản chứng vật lý PRNU/spatial/FFT), và `A2_C` (Claude — trọng tài hiệu chuẩn) bỏ phiếu độc lập; khi xảy ra bất đồng sát biên, hệ thống trả về `HUNG_ESCALATE_HITL` thay vì ép đồng thuận giả.
3. **$\mathcal{W}_{\text{Prop}}$ (Đề xuất Trọng số Có Chặn Biên)**:
   Tại `agents/calibration_deliberation_council.py`, mọi đề xuất trọng số phải thỏa mãn 5 bất đẳng thức an toàn ($\alpha \in [0.45, 0.70]$, $|\Delta\alpha| \le 0.12$, $T^* \in [1.40, 1.85]$, $\tau^* \in [0.75, 0.88]$, $\text{ECE} \le 0.025$); vi phạm lập tức kích hoạt `VETOED_OUT_OF_BOUNDS` và trả về cấu hình dự phòng kẹp biên.
4. **$\mathcal{G}_{\text{Veto}}^{L1..L3}$ (3 Tầng Bộ Chặn Tất định & Tự động Rollback)**:
   - **Tầng L1 (*Pre-Action Invariants*)**: chặn huấn luyện nếu thiếu `snapshot_ready`, `zero_leakage`, `dataset_version`, đang trong `cooldown 12h`, hoặc `CIRCUIT_BREAKER_OPEN`.
   - **Tầng L2 (*Backtest Metric Gate*)**: chặn áp dụng trọng số và chuyển hướng `retrain_handoff_manifest.json` nếu `TPR < 0.85`, `FPR > 0.15`, `AUC < 0.80`, `ECE > 0.15`, hoặc phát hiện `FALLBACK_WEIGHTS` / `SYNTHETIC_SMOKE_ONLY` / `OPERATING_THRESHOLD_COLLAPSE`.
   - **Tầng L3 (*Post-Apply Non-Regression Rollback*)**: sau khi ghi thử trọng số nóng từ `_calib_backup/`, nếu $\text{Acc}' < \text{Acc} \lor \text{TPR}' < \text{TPR} \lor \text{FPR}' > \max(\text{FPR}, \text{FPR}_{\max})$, hệ thống tự động khôi phục ngay lập tức (`RESTORE_CALIB_BACKUP`).
5. **$\mathcal{T}_{\text{DiLLS}}$ (Kho Vết Hành động DiLLS 3 Lớp chuẩn OTel GenAI)**:
   Tại `forensics_kernel/action_trace_store.py`, mọi quyết định bỏ phiếu, kẹp biên, veto L1/L2/L3 và rollback đều được ghi nối thêm vào `report_colab/action_traces/action_traces.jsonl` dưới dạng span quan sát độc lập, phục vụ kiểm toán và `/agentic-ai` Cockpit.

---

## 3. Phân rã 11 Tác nhân trên 4 Tầng (*4-Plane 11-Agent Harness Decomposition*)

| Tầng (*Plane*) | Mã | Tên Tác nhân | Mô-đun Hiện thực Chính | Cổng Chặn / Ràng buộc |
| :--- | :--- | :--- | :--- | :--- |
| **Plane 1 · Control & Perception** | `A0` | Unified Master Orchestrator | `agents/unified_master_orchestrator.py` | Uncertainty & Split-Vote Gate → Active Learning Vault |
| **Plane 1 · Control & Perception** | `A1` | Tri-Stream Router + C2PA & GenAI Specialist | `web_ui/deepfake_detector.py`, `forensics_kernel/ai_gen_specialist.py` | C2PA Provenance + Screenshot Unwrap + Locard Gate |
| **Plane 2 · Action Layer** | `A2_G` | Gemini Lead Forensic Examiner | `agents/triad_council_engine.py` | Independent vote `v_G` + borderline abstention |
| **Plane 2 · Action Layer** | `A2_M` | Meta Muse Counter-Evidence Investigator | `agents/triad_council_engine.py` | Physical sensor/PRNU/FFT anti-FP counter-vote `v_M` |
| **Plane 2 · Action Layer** | `A2_C` | Claude Chief Arbiter & Hard-Veto Gatekeeper | `agents/calibration_deliberation_council.py` | 5 Safety Inequalities + `VETOED_OUT_OF_BOUNDS` |
| **Plane 3 · Autonomous MLOps** | `A3` | Data Curator & Hygiene Agent | `agents/data_curation_purge_agent.py` | 64-bit dHash dedup (`Hamming > 4`) + 70/15/15 split |
| **Plane 3 · Autonomous MLOps** | `A4` | Two-Speed Continual Trainer Agent | `benchmark/feedback_weight_updater.py`, `colab_training/train_threads_continual.py` | Fast-Loop calibration & Slow-Loop LoRA+ capped LR |
| **Plane 3 · Autonomous MLOps** | `A5` | Red-Team Multimodal Pentester Agent | `benchmark/short_video_pentest.py`, `benchmark/audio_pentest.py` | EER ≤ 5% gate & self-healing trigger `A5→A4` |
| **Plane 3 · Autonomous MLOps** | `A6` | PPO Meta-Controller & Bounded Planner | `scripts/agentic_mlops_planner.py`, `observability/ppo_meta_controller.py` | L1 Invariants + Backtest Handoff + Circuit Breaker (3 errors) |
| **Plane 4 · Threat Intel & Verifiers** | `A7` | AI Generator Threat Scout Agent | `agents/ai_generator_scout_agent.py` | Quarantine new-generator samples before backtest |
| **Plane 4 · Threat Intel & Verifiers** | `A8` | Dual-Layer Backtest & L3 Auto-Rollback Verifier | `agents/multimodal_backtest_agent.py`, `benchmark/agentic_policy_backtest.py` | L2 Metric Gate + L3 `_calib_backup/` Auto-Rollback |

```mermaid
flowchart LR
    subgraph P1["Plane 1: Control & Perception"]
        A0["A0 Master Orchestrator"]
        A1["A1 Tri-Stream + C2PA"]
    end
    subgraph P2["Plane 2: Action Layer"]
        TRIAD["A2_G / A2_M / A2_C\nIndependent 3-Vote & Hard Veto"]
    end
    subgraph P3["Plane 3: Autonomous MLOps"]
        A3["A3 Data Curator"]
        A4["A4 Continual Trainer"]
        A5["A5 Red-Team Pentest"]
        A6["A6 Meta-Planner\n(L1 + Circuit Breaker)"]
    end
    subgraph P4["Plane 4: Verifiers & Trace"]
        A7["A7 Threat Scout"]
        A8["A8 Dual Backtest\n(L2 Gate & L3 Rollback)"]
        TRACE["DiLLS OTel Trace Store"]
    end
    A0 --> A1 --> TRIAD --> TRACE
    A3 --> A6 --> A4 --> A5 --> A8
    A7 --> A8
    A8 -->|"retrain_handoff_manifest.json"| A6
    A8 --> TRACE
```

---

## 4. Kiến trúc Kiểm định Hồi cứu Hai Lớp (*Dual-Layer Backtesting*)

1. **Lớp 1 — Multimodal Model Backtest (`agents/multimodal_backtest_agent.py`)**: kiểm định trực tiếp 3 phương thức (Image / Video / Audio) qua bộ kiểm tra L2, áp trọng số nóng có sao lưu `_calib_backup/` và tự động kích hoạt L3 Rollback nếu bất kỳ chỉ số nào suy thoái. Khi phát hiện lỗi ngoài miền dai dẳng, tạo `report_colab/backtest/retrain_handoff_manifest.json` gửi thẳng về `A6` Meta-Planner.
2. **Lớp 2 — Walk-Forward Historical Policy Backtest (`benchmark/agentic_policy_backtest.py`)**: thuần thư viện chuẩn Python (*pure stdlib*), phát lại nhân quả (*causal walk-forward, zero look-ahead*) toàn bộ **252 báo cáo lịch sử thực tế** (`2026-09-14` → `2026-12-24`, gồm `general=91`, `human=86`, `short_video=41`, `audio=34`, cùng kho đối chiếu `557` tệp `pentest/*.json`) để so sánh khách quan ba chính sách quản trị.

### Bảng Kết quả Thực nghiệm Walk-Forward Policy Backtest (Số liệu thực từ Kho Lưu trữ)

> **Lưu ý minh bạch khoa học**: Kết quả dưới đây được sinh hoàn toàn từ lịch sử báo cáo CI thực tế của kho lưu trữ (`policy_backtest_latest.json`, `SHA-256: b0386d652c31c965`). Các lượt chạy bộ mẫu sinh tổng hợp của `multimodal_backtest_agent.py` chỉ dùng cho kiểm thử khói kỹ thuật (*smoke verification*), không được trộn vào bảng kết quả thực nghiệm này.

| Chính sách Quản trị (*Policy*) | Thăng hạng Không an toàn Bị Lọt | Bị Chặn An toàn | Tỷ lệ Chặn An toàn (*Veto Rate*) | Hợp lệ Được Duyệt | Lượt Gọi GPU | Lượt GPU Thừa Tiết kiệm | Lần Ngắt mạch (*Circuit Breaker*) | Khuyến nghị Khắc phục |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | **163** | 32 | 16.4% | 2 | 87 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 195 | 100.0% | 2 | 250 | 0 | 0 | 0 |
| **`Bounded_Agent_Harness` (Đề xuất)** | **0** | **195** | **100.0%** | **2** | **10** | **240** | **240** | **250** |

**Phân bố 5 chế độ lỗi thực tế được phát hiện trong 195/252 snapshot không an toàn**:
- `ZERO_AUC_OR_MISSING_FAKES`: **91** trường hợp
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **90** trường hợp
- `SYNTHETIC_SMOKE_ONLY`: **73** trường hợp
- `FALLBACK_WEIGHTS`: **53** trường hợp
- `OPERATING_THRESHOLD_COLLAPSE`: **29** trường hợp (ví dụ điển hình: `short_video_benchmark_2026-11-12.json` đến `2026-11-16.json` đạt `ROC-AUC = 1.0` nhưng `TPR = 0.0`, bỏ sót `24/24` clip giả).

Kết quả chứng minh hai đóng góp cốt lõi của Agent Harness: (i) loại bỏ hoàn toàn **163/163** ca thăng hạng giả tạo mà `Static_CI_Baseline` bỏ lọt, và (ii) giảm **96.0%** lượt đẩy GPU dư thừa (`250 → 10`, tiết kiệm **240** lượt) so với `Gate_Only_MLOps` thông qua khử trùng, cooldown và ngắt mạch lỗi liên tiếp.

---

## 5. Lịch Vận hành Khép kín 24 Giờ (UTC+7) & Giao diện Giám sát

- **06:30 / 06:35 (T2, T4, T6)**: Kiểm tra `HF_TOKEN` & `GDRIVE_REFRESH_TOKEN`.
- **07:00 & 07:30 / 19:30**: Thu thập Threads/FB/IG & tạo snapshot `dataset_version` không rò rỉ (70/15/15).
- **~07:40 & 19:40 (`workflow_run`)**: `A6` Meta-Planner (L1 + Backtest Handoff + Circuit Breaker) → Kaggle GPU AutoTrainer.
- **09:30 & 21:30**: Đồng bộ kết quả Kaggle & cổng thăng hạng về Git (`sync_kaggle_results.yml`).
- **10:30 – 11:30 & 20:00**: Kiểm chuẩn 4 luồng (`general`, `human`, `short_video`, `audio`), đối sánh thương mại và pentest ban tối.
- **Mỗi 2 ngày 11:00 (`multimodal_backtest_and_apply.yml`)**: Chạy `A8` Multimodal Backtest (L2/L3 Auto-Rollback) + Walk-Forward Policy Backtest (`agentic_policy_backtest.py`).
- **Mỗi 4 giờ & 23:30**: Triage phản hồi HITL `/dfagent` và tổng hợp báo cáo cuối ngày.
- **Cockpit trực quan**: `/agentic-ai` (giám sát 11 tác nhân, mô phỏng L1/L2/L3 & vết DiLLS) và `/benchmark/` (bảng sức khỏe 4 luồng, Meta-Planner & Backtest A8).

---

## 6. Giới hạn Nghiên cứu Trung thực (*Honest Limitations*)

1. **Ràng buộc tài nguyên tính toán**: Huấn luyện tự động sử dụng hạn mức 30 giờ/tuần miễn phí của Kaggle GPU, do đó bắt buộc duy trì cửa sổ `KAGGLE_COOLDOWN_HOURS = 12` và ngắt mạch lỗi liên tiếp (`limit = 3`).
2. **Độ trễ thu thập dữ liệu đa phương thức thực tế**: Trong giai đoạn Audio/Video chưa có đủ tập mẫu ngoài miền đã xác minh nguồn, kiểm toán tự động gắn cờ `SYNTHETIC_SMOKE_ONLY` để tách biệt khỏi kết quả bảo vệ luận án.
3. **Phạm vi chữ ký số & LLM**: Chữ ký mật mã trên báo cáo chỉ xác minh tính toàn vẹn dữ liệu; đề xuất từ LLM không cấu thành chứng nhận tuân thủ pháp lý tự động.
4. **Hạn chế của Walk-Forward Policy Backtest**: Phép phát lại đánh giá độ an toàn của *chính sách quản trị MLOps* trên 252 báo cáo lịch sử thực tế, không thay thế cho bảng thực nghiệm độ chính xác phát hiện giả mạo trên tập ảnh/video giữ kín (`test_locked`).
