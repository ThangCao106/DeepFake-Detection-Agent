# 🛡️ Autonomous AI Image Generator Threat & Retrain Report

- **Updated (UTC):** `2026-12-24T07:25:21Z`
- **Should Dispatch Retrain:** **`True`** (`emerging_uncovered_hf_generators`)
- **Production Human False Negatives Mined:** `0`
- **Discovered HF Generators / Datasets / Papers:** `10` / `7` / `5`

## 1. Priority Generator Coverage Gaps

| Generator Family | Prod FN | HF Trending Models | In Corpus? | Gap Score | Action |
|:---|:---:|:---:|:---:|:---:|:---|
| `FLUX_BFL` | 0 | 6 | ❌ | **50** | `HARVEST_AND_BENCHMARK` |
| `Qwen_Image` | 0 | 2 | ❌ | **41** | `HARVEST_AND_BENCHMARK` |
| `Google_Gemini_Imagen` | 0 | 0 | ❌ | **25** | `HARVEST_AND_BENCHMARK` |
| `OpenAI_GPT_Image` | 0 | 0 | ❌ | **25** | `HARVEST_AND_BENCHMARK` |

## 2. Candidate Open Datasets (Auto-Ingestion)

- [`winrisef/gpt-generated-image-collection`](https://huggingface.co/datasets/winrisef/gpt-generated-image-collection) — downloads: 96252, updated: 2026-12-24
- [`Goku-OpenLab/gpt-image-2-prompts-datasets`](https://huggingface.co/datasets/Goku-OpenLab/gpt-image-2-prompts-datasets) — downloads: 46724, updated: 2026-10-06
- [`ts0pwo/20K_real_and_deepfake_images_ELA`](https://huggingface.co/datasets/ts0pwo/20K_real_and_deepfake_images_ELA) — downloads: 3030, updated: 2025-11-13
- [`JoyCN/ai-generated-ecommerce-images`](https://huggingface.co/datasets/JoyCN/ai-generated-ecommerce-images) — downloads: 2640, updated: 2026-05-08
- [`Tigger-jpeg/ai-generated-images-classifier`](https://huggingface.co/datasets/Tigger-jpeg/ai-generated-images-classifier) — downloads: 2327, updated: 2025-10-08
- [`ts0pwo/20K_real_and_deepfake_images`](https://huggingface.co/datasets/ts0pwo/20K_real_and_deepfake_images) — downloads: 835, updated: 2025-11-13
- [`lucky-tomato1122/Diffusion-Forensics`](https://huggingface.co/datasets/lucky-tomato1122/Diffusion-Forensics) — downloads: 7, updated: 2025-11-08

## 3. Latest AI-Image Detection Papers (2025–2026)

- **[arXiv]** [One Free Knob: Sampling Temperature as an Untested Axis in Speech Deepfake Detection](http://arxiv.org/abs/2612.35993v1) (2026)
- **[arXiv]** [DNPMorph: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing](http://arxiv.org/abs/2612.33102v1) (2026)
- **[arXiv]** [EASSA: Environment-Adaptive Shared Subspace Alignment for Generalizable Deepfake Detection](http://arxiv.org/abs/2612.32159v1) (2026)
- **[arXiv]** [TIVI: Internalizing Visual Inspection through Tool-Guided Exploration for AI-Generated Image Detection](http://arxiv.org/abs/2612.31972v1) (2026)
- **[arXiv]** [Diffusion Generative Retrieval of Ordered Slates](http://arxiv.org/abs/2612.31790v1) (2026)

## 4. Recommended Retraining Recipes

- Include C2PA-stripped & JPEG Q=65-90 recompressed copies of every AI generator class
- Add synthetic mobile screenshot augmentation (top/bottom dark UI bars, status bar, caption text overlay)
- Include identity-preserving I2I portraits (ChatGPT GPT-Image-1, Gemini Imagen, PuLID, InstantID) as hard fakes
- Balance warm studio brown/amber real portraits as hard negatives to prevent false positives
- Dual-backbone strategy: keep ViT face-swap branch + fine-tune modern AI-gen specialist (ConvNeXt/SigLIP/DINOv2 LoRA)
