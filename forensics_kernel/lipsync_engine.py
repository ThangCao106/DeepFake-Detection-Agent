"""Visual continuity of a fixed lower-central region across sampled video frames."""

import os
from typing import Any, Dict, Optional

import cv2
import numpy as np


class LipSyncTemporalAnalyzer:
    """
    Evaluates frame-to-frame lower-face / mouth-region temporal continuity and
    optical jitter deterministically from a physical video file.
    """

    def __init__(self, correlation_threshold: float = 0.88):
        self.correlation_threshold = float(correlation_threshold)

    def analyze(self, video_path: Optional[str] = None, max_frames: int = 16) -> Dict[str, Any]:
        """
        Deterministically measures inter-frame motion continuity and optical jitter.
        Returns explicit `NO_MEDIA_FILE` state when video_path does not exist on disk.
        """
        result = {
            "status": "NO_MEDIA_FILE", "evaluation_mode": "NO_MEDIA_FILE",
            "verdict": "UNAVAILABLE_NO_MEDIA", "sampled_frames": 0,
            "visual_roi_continuity": None, "temporal_jitter_score": None,
            "av_sync_status": "NOT_MEASURED", "df26_lipsync_correlation": None,
            "is_synchronized": None, "lipsync_desync": None,
        }
        if not video_path or not os.path.isfile(str(video_path)):
            return result

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return {**result, "status": "UNREADABLE_VIDEO", "verdict": "UNAVAILABLE_UNREADABLE_VIDEO"}
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            sample_n = max(0, min(max_frames, total))
            result["evaluation_mode"] = "EMPIRICAL_VIDEO_TEMPORAL"
            indices = np.linspace(0, total - 1, sample_n, dtype=int)
            rois = []
            for f_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape[:2]
                # Fixed image region, without face tracking or audio input
                roi = gray[int(h * 0.40):int(h * 0.85), int(w * 0.25):int(w * 0.75)]
                if roi.size == 0:
                    roi = gray
                roi_sm = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                rois.append(roi_sm)

            result["sampled_frames"] = len(rois)
            if len(rois) < 2:
                return {**result, "status": "INSUFFICIENT_FRAMES", "verdict": "INSUFFICIENT_FRAMES"}

            frame_diffs = [float(np.mean(np.abs(rois[i + 1] - rois[i]))) for i in range(len(rois) - 1)]
            second_order_jitter = [
                abs(frame_diffs[i + 1] - frame_diffs[i]) for i in range(len(frame_diffs) - 1)
            ] if len(frame_diffs) >= 2 else [0.0]

            # Pairwise Pearson correlation across consecutive articulation ROIs
            corrs = []
            for i in range(len(rois) - 1):
                a = rois[i].ravel() - float(np.mean(rois[i]))
                b = rois[i + 1].ravel() - float(np.mean(rois[i + 1]))
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                if denom > 1e-8:
                    corrs.append(float(np.clip(np.dot(a, b) / denom, 0.0, 1.0)))
            if not corrs:
                return {**result, "status": "INSUFFICIENT_TEXTURE", "verdict": "INSUFFICIENT_TEXTURE"}

            jitter = float(np.mean(second_order_jitter))
            return {
                **result, "status": "OK", "verdict": "VISUAL_TEMPORAL_ONLY",
                "visual_roi_continuity": round(float(np.clip(np.mean(corrs) - 0.5 * jitter, 0.0, 1.0)), 4),
                "temporal_jitter_score": round(jitter, 4) if len(frame_diffs) >= 2 else None,
            }
        finally:
            cap.release()
