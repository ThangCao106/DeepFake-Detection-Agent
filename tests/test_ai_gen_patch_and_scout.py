# -*- coding: utf-8 -*-
"""Tests for ChatGPT/Gemini image detection patches, media_type fix, and AI Generator Scout Agent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forensics_kernel.ai_provenance_and_screenshot import (
    ProvenanceMetadataInspector,
    SocialScreenshotUnwrapper,
)
from forensics_kernel.ai_gen_specialist import MultimodalVisionEscalator, _extract_ai_prob
from web_ui.routes.feedback_routes import _infer_media_type
from agents.ai_generator_scout_agent import build_retrain_plan


def test_provenance_detects_openai_and_google_c2pa(tmp_path: Path) -> None:
    p_openai = tmp_path / "chatgpt_sample.jpg"
    im = Image.new("RGB", (64, 64), (120, 100, 80))
    im.save(p_openai, format="JPEG")
    # Append fake C2PA/OpenAI marker tail to mimic original ChatGPT download
    with p_openai.open("ab") as f:
        f.write(b"jumb c2pa.actions OpenAI ChatGPT gpt-image-1 trainedAlgorithmicMedia")
    res = ProvenanceMetadataInspector.inspect(str(p_openai))
    assert res["has_ai_provenance"] is True
    assert "openai" in (res["provider"] or "").lower()
    assert res["confidence"] >= 0.99

    p_google = tmp_path / "gemini_sample.jpg"
    im.save(p_google, format="JPEG")
    with p_google.open("ab") as f:
        f.write(b"Made with Google AI trainedAlgorithmicMedia")
    res_g = ProvenanceMetadataInspector.inspect(str(p_google))
    assert res_g["has_ai_provenance"] is True
    assert "google" in (res_g["provider"] or "").lower()

    # Plain stripped JPEG should flag metadata_stripped=True and has_ai_provenance=False
    p_plain = tmp_path / "stripped.jpg"
    im.save(p_plain, format="JPEG")
    res_p = ProvenanceMetadataInspector.inspect(str(p_plain))
    assert res_p["has_ai_provenance"] is False
    assert res_p["metadata_stripped"] is True


def test_social_screenshot_unwrapper() -> None:
    # Build synthetic mobile story screenshot (900x2000) with dark top/bottom UI bars
    arr = np.full((2000, 900, 3), 160, dtype=np.uint8)
    arr[:150, :, :] = 15   # top status bar
    arr[1760:, :, :] = 18  # bottom reply bar
    res = SocialScreenshotUnwrapper.unwrap(Image.fromarray(arr))
    assert res["is_mobile_screenshot"] is True
    assert res["content_image"].height < 1800
    assert res["chrome_ratio"] > 0.12

    # Normal portrait photo (1122x1402) should NOT be cropped
    normal = Image.fromarray(np.full((1402, 1122, 3), 140, dtype=np.uint8))
    res_n = SocialScreenshotUnwrapper.unwrap(normal)
    assert res_n["is_mobile_screenshot"] is False
    assert res_n["content_image"].size == (1122, 1402)


def test_ai_gen_prob_and_escalation_trigger() -> None:
    assert _extract_ai_prob({"artificial": 0.92, "human": 0.08}) == 0.92
    assert _extract_ai_prob({"Real": 0.85, "Fake": 0.15}) == 0.15
    trig = MultimodalVisionEscalator.check_trigger(
        has_ai_provenance=False,
        has_camera_exif=False,
        current_risk=0.25,
        tau_star=0.8118,
        noise_kurtosis=18.0,
        prnu_score=0.50,
        heatmap_peak=1.0,
        passive_fake_prob=0.26,
    )
    assert trig["trigger"] is True


def test_infer_media_type_fixes_cert_img_bug() -> None:
    assert _infer_media_type({"certificate_id": "CERT-DT-IMG-9A00BC89", "media_type": "video"}) == "image"
    assert _infer_media_type({"file_path": "/uploads/abc.jpg"}) == "image"
    assert _infer_media_type({"certificate_id": "CERT-DT-AUD-12345678"}) == "audio"
    assert _infer_media_type({"file_path": "/uploads/clip.mp4"}) == "video"


def test_scout_retrain_manifest_schema(tmp_path: Path) -> None:
    manifest = build_retrain_plan(
        hf_models=[{"id": "black-forest-labs/FLUX.1-dev", "likes": 1000}],
        hf_datasets=[{"id": "example/ai-gen-bench", "downloads": 500}],
        papers=[{"source": "arXiv", "title": "Detecting GPT-Image-1", "year": 2026, "url": "https://arxiv.org/abs/0"}],
        fn_intel={"total_human_fn": 2, "generator_fn_counts": {"OpenAI_GPT_Image": 2}},
        corpus_summary_path=tmp_path / "missing.json",
        min_fn_trigger=2,
    )
    assert manifest["should_dispatch_retrain"] is True
    assert manifest["priority_generator_gaps"][0]["generator_family"] == "OpenAI_GPT_Image"
    assert manifest["priority_generator_gaps"][0]["recommended_action"] == "URGENT_LORA_AND_DATASET_EXPANSION"
