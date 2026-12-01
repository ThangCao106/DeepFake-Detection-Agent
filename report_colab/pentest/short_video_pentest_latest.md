# Multi-Platform Short-Video Benchmark & Adversarial Pentest Report (`SVP-20261201_040927_51945`)
- **Timestamp (UTC)**: 2026-12-01T04:09:27Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Model Loaded**: `dima806/deepfake_vs_real_image_detection` (`using_custom_weights=False`) | **Thesis Eligible**: `False`
- **Platforms**: threads, instagram_reels, youtube_shorts, tiktok
- **Download URLs**: `True` | **Auto-Feedback**: `False` (Skipped Reason: `fallback_model_weights`) | **Manifest Clips Evaluated**: 0
- **Operating Point Audit**: Accuracy=40.00% (95% CI [0.2635, 0.554]) | TPR=0.00% (95% CI [0.0, 0.138]) | FPR=0.00% (95% CI [0.0, 0.1936]) | Ranking ROC-AUC=1.0 | ECE=0.4655

## 0. Audit Warnings (Operating Threshold & Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips loaded from empirical manifest; metrics reflect synthetic adversarial smoke suite only.
- ⚠️ FALLBACK_WEIGHTS_ACTIVE: detector using fallback 'dima806/deepfake_vs_real_image_detection', not custom trained weights.
- ⚠️ ZERO_RECALL_AT_OPERATING_THRESHOLD: TPR=0.0% (24/24 fakes missed) despite ROC-AUC=1.0! Threshold tau or fallback backbone failed.

## 1. Per-Platform Metrics
| Platform | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) | Dur Err (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `threads` | 10 | 40.0% | 0.0% | 0.0% | 100.0% | 1.0 | 0.0% | 0.4673 | 1834.81 | 0.0 |
| `instagram_reels` | 10 | 40.0% | 0.0% | 0.0% | 100.0% | 1.0 | 0.0% | 0.4638 | 1823.26 | 0.0 |
| `youtube_shorts` | 10 | 40.0% | 0.0% | 0.0% | 100.0% | 1.0 | 0.0% | 0.4692 | 1845.83 | 0.0 |
| `tiktok` | 10 | 40.0% | 0.0% | 0.0% | 100.0% | 1.0 | 0.0% | 0.4618 | 1828.63 | 0.0 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ai_generative_short` | 4 | 0.0% | 0.0% | 100.0% | 1860.6 |
| `caption_sticker` | 8 | 50.0% | 0.0% | 100.0% | 1828.09 |
| `clean_baseline` | 8 | 50.0% | 0.0% | 100.0% | 1827.39 |
| `h264_heavy_reencode` | 8 | 50.0% | 0.0% | 100.0% | 1824.13 |
| `partial_splicing` | 4 | 0.0% | 0.0% | 100.0% | 1840.46 |
| `vfr_fps_mismatch` | 8 | 50.0% | 0.0% | 100.0% | 1835.52 |
