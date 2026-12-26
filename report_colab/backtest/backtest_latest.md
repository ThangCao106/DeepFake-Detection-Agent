# 🧪 Multimodal MLOps Backtest Report (Image / Video / Audio)

- **Generated (UTC):** `2026-12-26T06:30:48Z`
- **Overall Verdict:** **`NEEDS_LORA_AND_GPU_RETRAIN`**
- **Needs Full GPU Retrain:** **`True`**
- **Weight Apply Status:** `APPLIED_VERIFIED`

## 1. Per-Modality Backtest Metrics

| Modality | N | TP/TN/FP/FN | Acc | TPR (AI Recall) | FPR | AUC | ECE | Mean ms | Pass? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `image` | 2 | 1/1/0/0 | 1.0 | **1.0** | 0.0 | 1.0 | 0.1626 | 500.66 | ❌ ECE=0.163>0.15 |
| `video` | 2 | 0/1/0/1 | 0.5 | **0.0** | 0.0 | 0.0 | 0.5042 | 2747.07 | ❌ TPR=0.000<0.85,AUC=0.000<0.80,ECE=0.504>0.15 |
| `audio` | 2 | 0/1/0/1 | 0.5 | **0.0** | 0.0 | 1.0 | 0.2906 | 106.41 | ❌ TPR=0.000<0.85,ECE=0.291>0.15 |

## 2. Per-Generator Family Breakdown

| Generator Family | N | Acc | TPR | FPR | FN | FP |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `Authentic_Real` | 3 | 1.0 | None | 0.0 | 0 | 0 |
| `ElevenLabs_TTS` | 1 | 0.0 | 0.0 | None | 1 | 0 |
| `OpenAI_GPT_Image` | 1 | 1.0 | 1.0 | None | 0 | 0 |
| `Sora_Veo_VideoGen` | 1 | 0.0 | 0.0 | None | 1 | 0 |

## 3. Weight-Apply & Auto-Rollback Audit
- **Status:** `APPLIED_VERIFIED` | **Rolled Back:** `False`
- **Hard Samples Ingested:** `2`
- **Before -> After Acc:** `0.6667` -> `0.6667`
- **Before -> After TPR:** `0.3333` -> `0.3333`
- **Before -> After FPR:** `0.0` -> `0.0`

## 4. Retrain Handoff
- **Target Modalities:** `['image', 'video', 'audio']`
- **Priority Generators:** `['ElevenLabs_TTS', 'Sora_Veo_VideoGen']`
- **Recommended Scripts:** `['colab_training/train_general.py', 'colab_training/train_causal_video.py', 'colab_training/train_audio_fusionnet.py']`
- **Safety Gate:** `python scripts/agentic_mlops_planner.py`
