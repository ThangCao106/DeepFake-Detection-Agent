"""Receiver-side visual stress profiles shared by live benchmarking and TCN training."""
import math

import cv2
import numpy as np

PLATFORMS = ("tiktok_live", "youtube_live")
PROFILES = ("clean", "lowres_jpeg", "sample_gap")
PLAN_FORMAT = "deeptrace.live-augmentation.v1"


def lowres_jpeg(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, 144 / min(height, width))
    small = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 35])
    if not ok:
        raise ValueError("JPEG re-encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def gap_mask(times):
    # Remove one second out of each four, retaining the original presentation clock.
    return np.mod(times, 4) < 3


def validate_plan(plan, groups):
    if plan.get("format") != PLAN_FORMAT or plan.get("status") != "ready":
        raise ValueError("A ready live augmentation plan is required")
    weights = plan["weights_by_platform"]
    if not weights or set(weights) - set(PLATFORMS):
        raise ValueError("Invalid live platforms")
    evidence = plan["evidence"]
    if not evidence or {r["platform"] for r in evidence} != set(weights):
        raise ValueError("Missing live evidence for augmentation")
    fields = ("account_id", "session_id", "source_id", "sha256")
    for field in fields:
        identifiers = {r[field] for r in evidence}
        if not all(isinstance(v, str) and v.strip() for v in identifiers):
            raise ValueError(f"Missing live evidence identifier {field}")
        if any(r[field] in identifiers for split in ("dev", "calibration", "test") for r in groups[split]):
            raise ValueError(f"Live plan evidence overlaps held-out {field}")
    for platform, values in weights.items():
        if set(values) != set(PROFILES) or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values.values()
        ) or not math.isclose(sum(values.values()), 1.0, abs_tol=1e-7):
            raise ValueError(f"Invalid augmentation probabilities for {platform}")
        if not any(row["platform"] == platform for row in groups["train"]):
            raise ValueError(f"No labelled training clips for {platform}")
    return weights
