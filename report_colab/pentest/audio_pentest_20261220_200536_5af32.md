# Multi-Channel Audio Benchmark & Adversarial Pentest Report (`AUDP-20261220_200536_5af32`)
- **Timestamp (UTC)**: 2026-12-20T20:05:36Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Audio Backbone**: `ENHANCED_FUSIONNET_HYBRID` | **Channels**: zalo_voice, tiktok_audio, threads_voice, phone_8khz | **Thesis Eligible**: `False`
- **Manifest & Cache Evaluated**: 0 | **Auto-Feedback**: `False`
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9542, 1.0]) | TPR=100.00% (95% CI [0.9259, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1072]) | ROC-AUC=1.0 | EER=0.0% | ECE=0.0542

## 0. Audit Warnings (Data Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips evaluated from manifest or real media cache; treat as smoke regression only.

## 1. Per-Channel Metrics
| Channel | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zalo_voice` | 20 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0547 | 119.54 |
| `tiktok_audio` | 20 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0541 | 118.83 |
| `threads_voice` | 20 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 117.35 |
| `phone_8khz` | 20 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 116.61 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ambient_noise_anti_fp` | 4 | 100.0% | 0.0% | 0.0% | 92.56 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 121.29 |
| `corpus_audio_snapshot` | 40 | 100.0% | 0.0% | 0.0% | 118.96 |
| `hf_dither_bypass` | 4 | 100.0% | 0.0% | 0.0% | 120.51 |
| `jitter_spoof` | 4 | 100.0% | 0.0% | 0.0% | 119.45 |
| `partial_audio_splice` | 4 | 100.0% | 0.0% | 0.0% | 119.95 |
| `pitch_speed_shift` | 8 | 100.0% | 0.0% | 0.0% | 119.15 |
| `telephony_8khz_codec` | 8 | 100.0% | 0.0% | 0.0% | 119.37 |
