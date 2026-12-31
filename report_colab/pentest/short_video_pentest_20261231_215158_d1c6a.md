# Multi-Platform Short-Video Benchmark & Adversarial Pentest Report (`SVP-20261231_215158_d1c6a`)
- **Timestamp (UTC)**: 2026-12-31T21:51:58Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Model Loaded**: `/home/runner/work/DeepFake-Detection-Agent/DeepFake-Detection-Agent/custom_vit_model` (`using_custom_weights=True`) | **Thesis Eligible**: `False`
- **Platforms**: threads, instagram_reels, youtube_shorts, tiktok
- **Download URLs**: `True` | **Auto-Feedback**: `True` (Skipped Reason: `None`) | **Manifest Clips Evaluated**: 0
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9124, 1.0]) | TPR=100.00% (95% CI [0.862, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1936]) | Ranking ROC-AUC=1.0 | ECE=0.0629

## 0. Audit Warnings (Operating Threshold & Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips loaded from empirical manifest; metrics reflect synthetic adversarial smoke suite only.

## 1. Per-Platform Metrics
| Platform | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) | Dur Err (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `threads` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0603 | 1838.76 | 0.0 |
| `instagram_reels` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0667 | 1853.32 | 0.0 |
| `youtube_shorts` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0643 | 1826.77 | 0.0 |
| `tiktok` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0603 | 1839.38 | 0.0 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ai_generative_short` | 4 | 100.0% | 0.0% | 0.0% | 1874.83 |
| `caption_sticker` | 8 | 100.0% | 0.0% | 0.0% | 1817.31 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 1837.08 |
| `h264_heavy_reencode` | 8 | 100.0% | 0.0% | 0.0% | 1839.65 |
| `partial_splicing` | 4 | 100.0% | 0.0% | 0.0% | 1831.95 |
| `vfr_fps_mismatch` | 8 | 100.0% | 0.0% | 0.0% | 1850.36 |
