# Multi-Channel Audio Benchmark & Adversarial Pentest Report (`AUDP-20261130_104207_afef2`)
- **Timestamp (UTC)**: 2026-11-30T10:42:07Z | **Mode**: `EMPIRICAL_LIVE_INFERENCE` | **Data Provenance**: `SYNTHETIC_SMOKE_TEST`
- **Audio Backbone**: `ENHANCED_FUSIONNET_HYBRID` | **Channels**: zalo_voice, tiktok_audio, threads_voice, phone_8khz | **Thesis Eligible**: `False`
- **Manifest & Cache Evaluated**: 0 | **Auto-Feedback**: `False`
- **Operating Point Audit**: Accuracy=100.00% (95% CI [0.9124, 1.0]) | TPR=100.00% (95% CI [0.862, 1.0]) | FPR=0.00% (95% CI [0.0, 0.1936]) | ROC-AUC=1.0 | EER=0.0% | ECE=0.0542

## 0. Audit Warnings (Data Provenance)
- ⚠️ SYNTHETIC_ONLY_NO_MANIFEST_MEDIA: 0 clips evaluated from manifest or real media cache; treat as smoke regression only.

## 1. Per-Channel Metrics
| Channel | Samples | Accuracy | TPR | FPR | FNR | ROC-AUC | EER (%) | ECE | Latency (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zalo_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0547 | 115.31 |
| `tiktok_audio` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0541 | 108.9 |
| `threads_voice` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 111.14 |
| `phone_8khz` | 10 | 100.0% | 100.0% | 0.0% | 0.0% | 1.0 | 0.0% | 0.0539 | 109.13 |

## 2. Per-Attack Vector Robustness
| Attack Vector | Samples | Accuracy | FPR | FNR | Mean Latency (ms) |
|:---|---:|---:|---:|---:|---:|
| `ambient_noise_anti_fp` | 4 | 100.0% | 0.0% | 0.0% | 88.78 |
| `clean_baseline` | 8 | 100.0% | 0.0% | 0.0% | 116.01 |
| `hf_dither_bypass` | 4 | 100.0% | 0.0% | 0.0% | 112.19 |
| `jitter_spoof` | 4 | 100.0% | 0.0% | 0.0% | 112.13 |
| `partial_audio_splice` | 4 | 100.0% | 0.0% | 0.0% | 110.31 |
| `pitch_speed_shift` | 8 | 100.0% | 0.0% | 0.0% | 114.96 |
| `telephony_8khz_codec` | 8 | 100.0% | 0.0% | 0.0% | 112.93 |
