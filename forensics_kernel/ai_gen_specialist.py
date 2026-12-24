# -*- coding: utf-8 -*-
"""
Modern AI-Generated Image Specialist (ChatGPT GPT-Image-1 / Gemini Imagen / FLUX / SDXL)
& Targeted Multimodal Vision LLM Escalator (Gemini Vision REST API, pure stdlib urllib).

Designed to be 100% fault-tolerant: gracefully degrades if HF weights or API keys are absent.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from PIL import Image


DEFAULT_AI_GEN_CANDIDATES: List[str] = [
    "Ateeqq/ai-vs-human-image-detector",
    "umm-maybe/AI-image-detector",
    "Organika/sdxl-detector",
]

AI_LABEL_TOKENS = ("ai", "artificial", "fake", "synthetic", "generated", "sdxl", "diffusion", "midjourney", "dalle")
HUMAN_LABEL_TOKENS = ("human", "real", "authentic", "natural", "hum", "photo")


def _extract_ai_prob(scores: Dict[str, float]) -> Optional[float]:
    if not scores:
        return None
    ai_total = 0.0
    human_total = 0.0
    matched_any = False
    for lbl, prob in scores.items():
        low = str(lbl).strip().lower()
        if any(tok == low or tok in low for tok in AI_LABEL_TOKENS) and not any(h in low for h in ("real", "human", "natural")):
            ai_total += float(prob)
            matched_any = True
        elif any(h == low or h in low for h in HUMAN_LABEL_TOKENS):
            human_total += float(prob)
            matched_any = True
    if not matched_any:
        return None
    denom = ai_total + human_total
    if denom <= 1e-6:
        return None
    return float(max(0.0, min(1.0, ai_total / denom)))


class AIGeneratedImageSpecialist:
    """Lazy-loaded secondary Vision classifier trained specifically on AI-generated vs. real photos."""

    _loaded: bool = False
    _unavailable: bool = False
    _model = None
    _processor = None
    _model_id: str = ""
    _device: str = "cpu"

    @classmethod
    def _ensure_loaded(cls) -> bool:
        if cls._loaded:
            return True
        if cls._unavailable:
            return False
        enabled = str(os.environ.get("AI_GEN_SPECIALIST_ENABLED", "1")).strip().lower()
        if enabled in ("0", "false", "no", "off"):
            cls._unavailable = True
            return False

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except Exception:
            cls._unavailable = True
            return False

        custom = str(os.environ.get("AI_GEN_MODEL_NAME", "")).strip()
        candidates = ([custom] if custom else []) + [c for c in DEFAULT_AI_GEN_CANDIDATES if c != custom]
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for repo in candidates:
            try:
                proc = AutoImageProcessor.from_pretrained(repo)
                mdl = AutoModelForImageClassification.from_pretrained(repo).to(device).eval()
                cls._processor = proc
                cls._model = mdl
                cls._model_id = repo
                cls._device = device
                cls._loaded = True
                print(f"[info] AIGeneratedImageSpecialist loaded: {repo} ({device})")
                return True
            except Exception as exc:
                print(f"[warning] AIGeneratedImageSpecialist candidate '{repo}' failed: {exc}")

        cls._unavailable = True
        return False

    @classmethod
    def predict(cls, pil_image: Image.Image) -> Dict[str, Any]:
        if pil_image is None or not cls._ensure_loaded():
            return {"available": False, "model_id": None, "ai_prob": None, "raw_scores": {}}
        try:
            import torch
            rgb = pil_image.convert("RGB")
            inputs = cls._processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(cls._device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.no_grad():
                logits = cls._model(**inputs).logits
                probs = torch.nn.functional.softmax(logits, dim=-1)[0].detach().cpu().numpy()
            id2label = getattr(cls._model.config, "id2label", {}) or {}
            scores = {str(id2label.get(i, f"class_{i}")): round(float(probs[i]), 4) for i in range(len(probs))}
            ai_prob = _extract_ai_prob(scores)
            return {
                "available": True,
                "model_id": cls._model_id,
                "ai_prob": round(ai_prob, 4) if ai_prob is not None else None,
                "raw_scores": scores,
            }
        except Exception as exc:
            return {"available": False, "model_id": cls._model_id or None, "ai_prob": None, "raw_scores": {}, "error": str(exc)}


class MultimodalVisionEscalator:
    """Cost-bounded Gemini Vision API escalation strictly for gray-zone / stripped-metadata anomalies."""

    @staticmethod
    def check_trigger(
        *,
        has_ai_provenance: bool,
        has_camera_exif: bool,
        current_risk: float,
        tau_star: float,
        noise_kurtosis: float,
        prnu_score: float,
        heatmap_peak: float,
        passive_fake_prob: float,
        ai_gen_prob: Optional[float] = None,
        is_mobile_screenshot: bool = False,
    ) -> Dict[str, Any]:
        if has_ai_provenance or has_camera_exif or current_risk >= tau_star:
            return {"trigger": False, "reason": "ALREADY_RESOLVED"}

        reasons: List[str] = []
        if noise_kurtosis >= 14.0 and prnu_score >= 0.35 and heatmap_peak >= 0.85:
            reasons.append(f"HIGH_KURTOSIS_PRNU_HEATMAP(kurt={noise_kurtosis:.1f},prnu={prnu_score:.2f})")
        if ai_gen_prob is not None and ai_gen_prob >= 0.45:
            reasons.append(f"AI_GEN_SPECIALIST_GRAYZONE(p={ai_gen_prob:.2f})")
        if is_mobile_screenshot and noise_kurtosis >= 14.0:
            reasons.append(f"MOBILE_SCREENSHOT_ANOMALY(kurt={noise_kurtosis:.1f})")
        if 0.18 <= passive_fake_prob < tau_star and prnu_score >= 0.38:
            reasons.append(f"PASSIVE_PRNU_GRAYZONE(p={passive_fake_prob:.2f},prnu={prnu_score:.2f})")

        return {"trigger": len(reasons) > 0, "reason": "; ".join(reasons) if reasons else "CLEAN_REAL_SIGNALS"}

    @staticmethod
    def inspect(
        pil_image: Image.Image,
        trigger_reason: str = "",
        timeout_sec: int = 12,
    ) -> Dict[str, Any]:
        enabled = str(os.environ.get("ENABLE_VISION_LLM_ESCALATION", "1")).strip().lower()
        if enabled in ("0", "false", "no", "off"):
            return {"triggered": True, "status": "DISABLED_BY_ENV", "ai_probability": None, "verdict": None}

        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            return {"triggered": True, "status": "SKIPPED_NO_KEY", "ai_probability": None, "verdict": None}

        try:
            rgb = pil_image.convert("RGB").copy()
            rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as exc:
            return {"triggered": True, "status": "ENCODE_ERROR", "error": str(exc), "ai_probability": None, "verdict": None}

        prompt = (
            "You are a senior digital media forensics examiner specializing in modern AI image generators "
            "(OpenAI ChatGPT GPT-Image-1/DALL-E 3, Google Gemini Imagen 3/4, FLUX, Midjourney v6/v7, identity-preserving I2I). "
            "Inspect this image carefully for signs of AI synthesis (e.g., overly smooth studio skin/backdrop, warm amber editorial color cast "
            "typical of GPT-Image-1, impossibly calm studio poses with wild animals like otters/foxes, micro-texture uniformity, "
            "glasses/teeth/finger/paw/whisker geometry, unnatural garment sheen, or subtle compositing seams). "
            f"Forensic pre-screen trigger: {trigger_reason}. "
            "Respond strictly in valid JSON with NO markdown fences:\n"
            '{"verdict": "AI_GENERATED"|"AUTHENTIC"|"UNCERTAIN", "ai_probability": 0.0, '
            '"suspected_generator": "ChatGPT/GPT-Image-1"|"Gemini/Imagen"|"Midjourney/FLUX"|"Real Camera"|"Unknown", '
            '"forensic_cues": ["short cue 1", "short cue 2"]}'
        )

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256},
        }
        body = json.dumps(payload).encode("utf-8")

        models = [
            os.environ.get("GEMINI_VISION_MODEL", "").strip(),
            "gemini-2.5-flash",
            "gemini-2.0-flash",
        ]
        last_err = ""
        for model_name in [m for m in models if m]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                json_match = re.search(r"\{.*\}", text, flags=re.S)
                parsed = json.loads(json_match.group(0)) if json_match else {}
                prob = parsed.get("ai_probability")
                prob_f = float(max(0.0, min(1.0, float(prob)))) if prob is not None else None
                return {
                    "triggered": True,
                    "status": "SUCCESS",
                    "model_used": model_name,
                    "verdict": str(parsed.get("verdict") or "UNCERTAIN").upper(),
                    "ai_probability": round(prob_f, 4) if prob_f is not None else None,
                    "suspected_generator": str(parsed.get("suspected_generator") or "Unknown"),
                    "forensic_cues": list(parsed.get("forensic_cues") or [])[:5],
                    "trigger_reason": trigger_reason,
                }
            except urllib.error.HTTPError as he:
                last_err = f"HTTP {he.code} on {model_name}"
                if he.code == 429:
                    break
            except Exception as exc:
                last_err = str(exc)

        return {"triggered": True, "status": "ERROR", "error": last_err, "ai_probability": None, "verdict": None}
