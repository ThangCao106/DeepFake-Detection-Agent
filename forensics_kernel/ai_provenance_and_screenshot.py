# -*- coding: utf-8 -*-
"""
AI Provenance Metadata Inspector (C2PA / JUMBF / XMP / IPTC / PNG text)
& Social-Media Mobile Screenshot Unwrapper (Facebook/Instagram Story, TikTok, Reels, Zalo).

Pure stdlib + OpenCV + Pillow; zero heavy dependencies, safe offline & in Docker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image


CAMERA_EXIF_TAGS = {"Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength"}

# Strong unambiguous markers (single match sufficient)
STRONG_PROVIDER_MARKERS: List[Tuple[str, str]] = [
    ("gpt-image-1", "OpenAI_GPT_Image"),
    ("gpt-image", "OpenAI_GPT_Image"),
    ("openai", "OpenAI"),
    ("chatgpt", "OpenAI_ChatGPT"),
    ("dall-e", "OpenAI_DALLE"),
    ("dalle", "OpenAI_DALLE"),
    ("made with google ai", "Google_Gemini_Imagen"),
    ("trainedalgorithmicmedia", "C2PA_TrainedAlgorithmicMedia"),
    ("compositewithtrainedalgorithmicmedia", "C2PA_CompositeAI"),
    ("synthid", "Google_SynthID"),
    ("imagen", "Google_Imagen"),
    ("midjourney", "Midjourney"),
    ("adobe firefly", "Adobe_Firefly"),
    ("black forest labs", "FLUX_BFL"),
    ("stable diffusion", "Stable_Diffusion"),
    ("comfyui", "ComfyUI"),
    ("ideogram", "Ideogram"),
    ("recraft", "Recraft"),
    ("seedream", "ByteDance_Seedream"),
]


class ProvenanceMetadataInspector:
    """Inspects raw container bytes + EXIF/PNG info chunks for authoritative AI provenance."""

    @staticmethod
    def inspect(image_path: str) -> Dict[str, Any]:
        default = {
            "has_ai_provenance": False,
            "provider": None,
            "confidence": 0.0,
            "matched_markers": [],
            "has_c2pa_box": False,
            "has_camera_exif": False,
            "metadata_stripped": False,
            "details": "Không có dữ liệu provenance AI.",
        }
        p = Path(str(image_path or ""))
        if not p.exists() or not p.is_file():
            return default

        try:
            # Read up to 4 MB header/metadata region (C2PA JUMBF boxes are normally in head/tail)
            file_size = p.stat().st_size
            with p.open("rb") as f:
                if file_size <= 4 * 1024 * 1024:
                    raw = f.read()
                else:
                    head = f.read(2 * 1024 * 1024)
                    f.seek(max(0, file_size - 2 * 1024 * 1024))
                    tail = f.read(2 * 1024 * 1024)
                    raw = head + b"\n" + tail
            raw_low = raw.lower()
        except Exception as exc:
            default["details"] = f"Không đọc được metadata nhị phân: {exc}"
            return default

        # Collect PIL info & EXIF tags
        exif_tags: Dict[str, Any] = {}
        extra_text_blobs: List[str] = []
        try:
            with Image.open(p) as im:
                exif = im.getexif()
                if exif:
                    for k, v in exif.items():
                        tag = ExifTags.TAGS.get(k, str(k))
                        exif_tags[tag] = str(v)[:160]
                        extra_text_blobs.append(f"{tag}:{v}")
                for k, v in (im.info or {}).items():
                    if k.lower() in ("parameters", "prompt", "workflow", "software", "comment", "description", "xmp", "xml:com.adobe.xmp"):
                        extra_text_blobs.append(f"{k}:{v}")
        except Exception:
            pass

        blob_low = ("\n".join(extra_text_blobs)).lower()
        has_camera_exif = len(CAMERA_EXIF_TAGS & set(exif_tags.keys())) >= 2
        has_c2pa_box = (b"c2pa" in raw_low) or (b"jumb" in raw_low and (b"c2pa.actions" in raw_low or b"truepic" in raw_low or b"trainedalgorithmicmedia" in raw_low))

        matched: List[str] = []
        detected_provider = None

        for marker, provider in STRONG_PROVIDER_MARKERS:
            mb = marker.encode("utf-8")
            if mb in raw_low or marker in blob_low:
                matched.append(marker)
                if detected_provider is None:
                    detected_provider = provider

        # Compound Google check (avoid false hit on generic "google" ICC profile strings)
        if detected_provider is None and (b"google" in raw_low or "google" in blob_low):
            if has_c2pa_box or b"trainedalgorithmicmedia" in raw_low or b"synthetic" in raw_low or b"ai-generated" in raw_low:
                matched.append("google+ai_provenance")
                detected_provider = "Google_AI"

        # Compound C2PA manifest check
        if has_c2pa_box and (
            b"c2pa.actions" in raw_low
            or b"trainedalgorithmicmedia" in raw_low
            or b"digitalSourceType".lower() in raw_low
            or detected_provider is not None
        ):
            if "c2pa_manifest" not in matched:
                matched.append("c2pa_manifest")
            if detected_provider is None:
                detected_provider = "C2PA_AI_Manifest"

        has_ai_prov = bool(detected_provider is not None and len(matched) > 0)
        has_any_xmp = (b"http://ns.adobe.com/xap" in raw_low) or (b"xmp" in raw_low)
        metadata_stripped = (not has_camera_exif) and (not has_c2pa_box) and (not has_any_xmp) and (len(exif_tags) == 0)

        details = (
            f"Xác thực nguồn gốc AI ({detected_provider}) qua metadata/C2PA: {', '.join(matched[:6])}."
            if has_ai_prov
            else (
                "Metadata EXIF/C2PA đã bị xóa (điển hình ảnh tải từ Facebook/Zalo hoặc screenshot)."
                if metadata_stripped
                else ("Phát hiện EXIF máy ảnh vật lý." if has_camera_exif else "Không phát hiện chữ ký provenance AI.")
            )
        )

        return {
            "has_ai_provenance": has_ai_prov,
            "provider": detected_provider,
            "confidence": 0.995 if has_ai_prov else 0.0,
            "matched_markers": matched[:10],
            "has_c2pa_box": has_c2pa_box,
            "has_camera_exif": has_camera_exif,
            "metadata_stripped": metadata_stripped,
            "details": details,
        }


class SocialScreenshotUnwrapper:
    """Detects and strips top/bottom dark UI chrome from mobile screenshots (FB/IG Story, TikTok, Reels)."""

    @staticmethod
    def unwrap(pil_image: Image.Image) -> Dict[str, Any]:
        rgb = pil_image.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 360 or (h / float(max(w, 1))) < 1.55:
            return {
                "is_mobile_screenshot": False,
                "content_image": rgb,
                "crop_box": (0, 0, w, h),
                "chrome_ratio": 0.0,
            }

        gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
        row_mean = gray.mean(axis=1)
        row_std = gray.std(axis=1)
        row_black_frac = (gray < 15.0).mean(axis=1)

        # Dark uniform UI chrome bands (status bar + Story reply/action bar).
        # Note: reply pills / heart / thumbs-up icons keep left/right margins pure black (row_black_frac >= 0.25).
        is_dark_bar = (row_mean < 45.0) | ((row_mean < 65.0) & (row_std < 30.0)) | (row_black_frac >= 0.25)

        # Scan top dark band (up to 26% height)
        top_max = int(h * 0.26)
        top_dark = 0
        for y in range(top_max):
            if is_dark_bar[y]:
                top_dark = y + 1
            else:
                # Allow thin bright status-bar glyphs inside top 7% if pure-black pixels continue soon
                if y < int(h * 0.07) and y + 1 < top_max and bool(np.any(row_black_frac[y + 1:min(y + int(h * 0.04), top_max)] >= 0.60)):
                    continue
                break

        # Scan bottom dark band (up to 26% height)
        bot_min = int(h * 0.74)
        bot_dark = h
        for y in range(h - 1, bot_min - 1, -1):
            if is_dark_bar[y]:
                bot_dark = y
            else:
                # Allow Story reply pill / reaction icons inside bottom 14% if pure-black band resumes above
                look_start = max(bot_min, y - int(h * 0.06))
                if y > int(h * 0.86) and look_start < y and bool(np.any(row_black_frac[look_start:y] >= 0.60)):
                    continue
                break

        top_removed = top_dark
        bottom_removed = h - bot_dark

        # Require meaningful top AND bottom UI chrome so dark real night photos are not accidentally cropped
        if top_removed < int(h * 0.03) or bottom_removed < int(h * 0.05):
            return {
                "is_mobile_screenshot": False,
                "content_image": rgb,
                "crop_box": (0, 0, w, h),
                "chrome_ratio": 0.0,
            }

        # Strip optional Story header overlay (avatar/name/music line right below top dark bar)
        # only when remaining height stays generous (>= 58% of total).
        header_extra = int(h * 0.085) if (top_removed >= int(h * 0.04) and bottom_removed >= int(h * 0.08)) else 0
        crop_top = min(top_dark + header_extra, int(h * 0.25))
        crop_bottom = bot_dark

        new_h = crop_bottom - crop_top
        chrome_ratio = 1.0 - (new_h / float(h))
        if chrome_ratio < 0.12 or new_h < max(224, int(h * 0.45)):
            return {
                "is_mobile_screenshot": False,
                "content_image": rgb,
                "crop_box": (0, 0, w, h),
                "chrome_ratio": 0.0,
            }

        cropped = rgb.crop((0, crop_top, w, crop_bottom))
        return {
            "is_mobile_screenshot": True,
            "content_image": cropped,
            "crop_box": (0, int(crop_top), int(w), int(crop_bottom)),
            "chrome_ratio": round(float(chrome_ratio), 4),
        }
