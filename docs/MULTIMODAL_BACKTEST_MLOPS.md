# 🧪 Multimodal MLOps Backtest & Closed-Loop Weight-Apply Architecture

Tài liệu mô tả **Agent Backtest đa phương thức (Image / Video / Audio)** trong `DeepFake-Detection-Agent` nhằm đảm bảo mọi mẫu tạo sinh từ AI mới (ChatGPT, Gemini, FLUX, Sora/Veo, ElevenLabs/TTS…) đều được phát hiện đúng, tự động review kết quả, áp dụng trọng số an toàn có rollback và chuyển tiếp retrain GPU khi cần.

---

## 1. Vòng lặp MLOps Khép kín

```mermaid
flowchart LR
    S["1. ai_generator_scout_agent.py (San AI moi: HF / arXiv / Prod FN)"] --> BT["2. multimodal_backtest_agent.py (Test Image + Video + Audio)"]
    BT --> REV["3. BacktestReviewer (TPR / FPR / FNR / AUC / ECE theo tung ho AI)"]
    REV -->|"PASS_ALL"| OK["Giu nguyen mo hinh Production"]
    REV -->|"NEEDS_WEIGHT_APPLY"| BAK["Backup calibration JSONs"]
    BAK --> APP["FeedbackWeightUpdater (Image / Video / Audio Fast-Loop)"]
    APP --> RE["Re-backtest kiem chung non-regression"]
    RE -->|"Regression (FPR/Acc xau hon)"| RB["AUTO-ROLLBACK ve ban backup"]
    RE -->|"Cai thien / On dinh"| OK
    REV -->|"NEEDS_LORA_AND_GPU_RETRAIN"| HO["retrain_handoff_manifest.json + Slow-Loop LoRA"]
    HO --> GATE["scripts/agentic_mlops_planner.py (Hard Safety Gates)"]
    GATE --> GPU["gpu_train_and_promote_general.yml (Kaggle / Colab GPU)"]
    GPU --> BT
```

## 2. Chốt chặn An toàn (Hard Gates)
- Ngưỡng mặc định cho từng modality: `min_tpr = 0.85`, `max_fpr = 0.15`, `min_auc = 0.80`, `max_ece = 0.15`.
- **Pre-apply backup + Auto-rollback:** trước khi sửa `calibration_params.json`, `video_calibration_params.json`, `audio_calibration_params.json`, agent luôn sao lưu vào `_calib_backup/`. Nếu sau khi apply và re-backtest mà `accuracy` giảm, `tpr` giảm, hoặc `fpr` tăng vượt ngưỡng → tự động hoàn nguyên ngay.
- **Tách biệt nguồn dữ liệu:** mẫu lỗi từ backtest được gắn `source_type = "BACKTEST_VERIFIED"` (chỉ từ manifest đã kiểm duyệt), tách hẳn khỏi `HUMAN_REVIEW` công khai.

## 3. Lệnh Thực thi

```powershell
# 1. Smoke test cả 3 modality (Image, Video, Audio) an toàn (không ghi đè trọng số thật)
py -3 agents/multimodal_backtest_agent.py --generate-synthetic-suite --apply-weights --restore-after-test --disable-vision-llm

# 2. Chạy backtest trên manifest thật (copy từ benchmark/backtest_manifest.example.json)
py -3 agents/multimodal_backtest_agent.py --manifest benchmark/backtest_manifest.json --apply-weights

# 3. Kèm Slow-Loop LoRA khi phát hiện FN ảnh dai dẳng
py -3 agents/multimodal_backtest_agent.py --manifest benchmark/backtest_manifest.json --apply-weights --trigger-lora
```
