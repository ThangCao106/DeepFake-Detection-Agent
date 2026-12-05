# Multi-Channel Audio Benchmark & Adversarial Pentest Report (`AUDP-20261205_213522_4b889`)
- **Timestamp (UTC)**: 2026-12-05T21:35:22Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Audio Backbone**: `ENHANCED_FUSIONNET_HYBRID` | **Channels**: zalo_voice, tiktok_audio, threads_voice, phone_8khz | **Thesis Eligible**: `False`
- **Manifest & Cache Evaluated**: 0 | **Auto-Feedback**: `False`
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9124, 1.0]) | TPR=100.00% (95% CI [0.862, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1936]) | ROC-AUC=1.0 | EER=0.0% | ECE=0.0542

## 0. Audit Warnings (Data Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips evaluated from manifest or real media cache; treat as smoke regression only.

## 1. Per-Channel Metrics
| Channel | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zalo_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0547 | 50.81 |
| `tiktok_audio` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0541 | 48.6 |
| `threads_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 49.22 |
| `phone_8khz` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 48.81 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ambient_noise_anti_fp` | 4 | 100.0% | 0.0% | 0.0% | 39.54 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 52.39 |
| `hf_dither_bypass` | 4 | 100.0% | 0.0% | 0.0% | 49.89 |
| `jitter_spoof` | 4 | 100.0% | 0.0% | 0.0% | 49.72 |
| `partial_audio_splice` | 4 | 100.0% | 0.0% | 0.0% | 49.81 |
| `pitch_speed_shift` | 8 | 100.0% | 0.0% | 0.0% | 50.32 |
| `telephony_8khz_codec` | 8 | 100.0% | 0.0% | 0.0% | 49.62 |
