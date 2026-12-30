# Multi-Platform Short-Video Benchmark & Adversarial Pentest Report (`SVP-20261230_114736_5f89d`)
- **Timestamp (UTC)**: 2026-12-30T11:47:36Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Model Loaded**: `/home/runner/work/DeepFake-Detection-Agent/DeepFake-Detection-Agent/custom_vit_model` (`using_custom_weights=True`) | **Thesis Eligible**: `False`
- **Platforms**: threads, instagram_reels, youtube_shorts, tiktok
- **Download URLs**: `True` | **Auto-Feedback**: `True` (Skipped Reason: `None`) | **Manifest Clips Evaluated**: 0
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9124, 1.0]) | TPR=100.00% (95% CI [0.862, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1936]) | Ranking ROC-AUC=1.0 | ECE=0.0629

## 0. Audit Warnings (Operating Threshold & Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips loaded from empirical manifest; metrics reflect synthetic adversarial smoke suite only.

## 1. Per-Platform Metrics
| Platform | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) | Dur Err (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `threads` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0603 | 2752.57 | 0.0 |
| `instagram_reels` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0667 | 2753.37 | 0.0 |
| `youtube_shorts` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0643 | 2528.56 | 0.0 |
| `tiktok` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0603 | 2635.71 | 0.0 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ai_generative_short` | 4 | 100.0% | 0.0% | 0.0% | 2612.27 |
| `caption_sticker` | 8 | 100.0% | 0.0% | 0.0% | 2668.93 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 2602.12 |
| `h264_heavy_reencode` | 8 | 100.0% | 0.0% | 0.0% | 2774.97 |
| `partial_splicing` | 4 | 100.0% | 0.0% | 0.0% | 2644.11 |
| `vfr_fps_mismatch` | 8 | 100.0% | 0.0% | 0.0% | 2663.54 |
