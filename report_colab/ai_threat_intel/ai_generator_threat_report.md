# 🛡️ Autonomous AI Image Generator Threat & Retrain Report

- **Updated (UTC):** `2026-12-27T07:58:39Z`
- **Should Dispatch Retrain:** **`True`** (`emerging_uncovered_hf_generators`)
- **Production Human False Negatives Mined:** `0`
- **Discovered HF Generators / Datasets / Papers:** `12` / `10` / `12`

## 1. Priority Generator Coverage Gaps

| Generator Family | Prod FN | HF Trending Models | In Corpus? | Gap Score | Action |
|:---|:---:|:---:|:---:|:---:|:---|
| `FLUX_BFL` | 0 | 6 | ❌ | **50** | `HARVEST_AND_BENCHMARK` |
| `Qwen_Image` | 0 | 2 | ❌ | **41** | `HARVEST_AND_BENCHMARK` |
| `Google_Gemini_Imagen` | 0 | 0 | ❌ | **25** | `HARVEST_AND_BENCHMARK` |
| `OpenAI_GPT_Image` | 0 | 0 | ❌ | **25** | `HARVEST_AND_BENCHMARK` |

## 2. Candidate Open Datasets (Auto-Ingestion)

- [`winrisef/gpt-generated-image-collection`](https://huggingface.co/datasets/winrisef/gpt-generated-image-collection) — downloads: 114064, updated: 2026-12-24
- [`Goku-OpenLab/gpt-image-2-prompts-datasets`](https://huggingface.co/datasets/Goku-OpenLab/gpt-image-2-prompts-datasets) — downloads: 51799, updated: 2026-10-06
- [`UCSC-VLAA/GPT-Image-Edit-1.5M`](https://huggingface.co/datasets/UCSC-VLAA/GPT-Image-Edit-1.5M) — downloads: 23275, updated: 2026-11-03
- [`ts0pwo/20K_real_and_deepfake_images`](https://huggingface.co/datasets/ts0pwo/20K_real_and_deepfake_images) — downloads: 4177, updated: 2025-11-13
- [`ts0pwo/20K_real_and_deepfake_images_ELA`](https://huggingface.co/datasets/ts0pwo/20K_real_and_deepfake_images_ELA) — downloads: 3248, updated: 2025-11-13
- [`JoyCN/ai-generated-ecommerce-images`](https://huggingface.co/datasets/JoyCN/ai-generated-ecommerce-images) — downloads: 3052, updated: 2026-05-08
- [`Tigger-jpeg/ai-generated-images-classifier`](https://huggingface.co/datasets/Tigger-jpeg/ai-generated-images-classifier) — downloads: 2492, updated: 2025-10-08
- [`Hemg/AI-Generated-vs-Real-Images-Datasets`](https://huggingface.co/datasets/Hemg/AI-Generated-vs-Real-Images-Datasets) — downloads: 1887, updated: 2024-03-10

## 3. Latest AI-Image Detection Papers (2025–2026)

- **[arXiv]** [GRAIL-AMC: Diffusion-Based Generative Replay for Class-Incremental Automatic Modulation Classification](http://arxiv.org/abs/2612.40431v1) (2026)
- **[arXiv]** [One Free Knob: Sampling Temperature as an Untested Axis in Speech Deepfake Detection](http://arxiv.org/abs/2612.35993v1) (2026)
- **[arXiv]** [DNPMorph: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing](http://arxiv.org/abs/2612.33102v1) (2026)
- **[arXiv]** [EASSA: Environment-Adaptive Shared Subspace Alignment for Generalizable Deepfake Detection](http://arxiv.org/abs/2612.32159v1) (2026)
- **[arXiv]** [TIVI: Internalizing Visual Inspection through Tool-Guided Exploration for AI-Generated Image Detection](http://arxiv.org/abs/2612.31972v1) (2026)
- **[arXiv]** [Diffusion Generative Retrieval of Ordered Slates](http://arxiv.org/abs/2612.31790v1) (2026)
- **[OpenAlex]** [RIGID: A Training-free and Model-Agnostic Framework for Robust AI-Generated Image Detection](https://doi.org/10.48550/arxiv.2405.20112) (2026)
- **[OpenAlex]** [Deepfakes on Demand: The rise of accessible non-consensual deepfake image generators](https://doi.org/10.1145/3715275.3732107) (2025)

## 4. Recommended Retraining Recipes

- Include C2PA-stripped & JPEG Q=65-90 recompressed copies of every AI generator class
- Add synthetic mobile screenshot augmentation (top/bottom dark UI bars, status bar, caption text overlay)
- Include identity-preserving I2I portraits (ChatGPT GPT-Image-1, Gemini Imagen, PuLID, InstantID) as hard fakes
- Balance warm studio brown/amber real portraits as hard negatives to prevent false positives
- Dual-backbone strategy: keep ViT face-swap branch + fine-tune modern AI-gen specialist (ConvNeXt/SigLIP/DINOv2 LoRA)
