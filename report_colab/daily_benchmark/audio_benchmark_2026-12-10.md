# Multi-Channel Audio Benchmark & Adversarial Pentest Report (`AUDP-20261210_044235_24ab0`)
- **Timestamp (UTC)**: 2026-12-10T04:42:35Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Audio Backbone**: `ENHANCED_FUSIONNET_HYBRID` | **Channels**: zalo_voice, tiktok_audio, threads_voice, phone_8khz | **Thesis Eligible**: `False`
- **Manifest & Cache Evaluated**: 0 | **Auto-Feedback**: `False`
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9124, 1.0]) | TPR=100.00% (95% CI [0.862, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1936]) | ROC-AUC=1.0 | EER=0.0% | ECE=0.0542

## 0. Audit Warnings (Data Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips evaluated from manifest or real media cache; treat as smoke regression only.

## 1. Per-Channel Metrics
| Channel | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zalo_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0547 | 120.27 |
| `tiktok_audio` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0541 | 118.59 |
| `threads_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 118.23 |
| `phone_8khz` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 119.81 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ambient_noise_anti_fp` | 4 | 100.0% | 0.0% | 0.0% | 94.79 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 123.87 |
| `hf_dither_bypass` | 4 | 100.0% | 0.0% | 0.0% | 121.02 |
| `jitter_spoof` | 4 | 100.0% | 0.0% | 0.0% | 120.78 |
| `partial_audio_splice` | 4 | 100.0% | 0.0% | 0.0% | 120.72 |
| `pitch_speed_shift` | 8 | 100.0% | 0.0% | 0.0% | 122.64 |
| `telephony_8khz_codec` | 8 | 100.0% | 0.0% | 0.0% | 120.96 |
