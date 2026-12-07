"""Causal visual evidence shared by training, video files and live frame windows."""
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "deeptrace.visual-tcn.rgb-fft.v1"
STEP_SEC = 0.5
CONTEXT = 7  # Two width-three convolutions with dilations 1 and 2.


def frame_descriptor(bgr):
    """48 RGB grid means and 16 normalized log-spectrum values, in training order."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (64, 64)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    spectrum = (spectrum / (float(np.max(spectrum)) + 1e-6)).astype(np.float32)
    color = cv2.resize(rgb, (4, 4), interpolation=cv2.INTER_AREA)
    freq = cv2.resize(spectrum, (4, 4), interpolation=cv2.INTER_AREA)
    return np.concatenate((color.ravel(), freq.ravel()))


def read_video(path, with_duration=False, *, transform=None, descriptor=frame_descriptor):
    """Decode in presentation order and sample against the media clock at 2 Hz."""
    cap = cv2.VideoCapture(str(path))
    times, features = [], []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        previous = None
        due = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or (previous is not None and pts <= previous):
                raise ValueError(f"Unavailable or unordered frame timestamps: {path}")
            if previous is None:
                origin = pts
            last_step = pts - previous if previous is not None else 0.0
            previous = pts
            timestamp = pts - origin
            if timestamp + 1e-6 >= due:
                times.append(timestamp)
                features.append(descriptor(transform(frame) if transform else frame))
                due = (math.floor((timestamp + 1e-6) / STEP_SEC) + 1) * STEP_SEC
    finally:
        cap.release()
    if len(times) < 2:
        raise ValueError(f"Need at least two observations at 2 Hz: {path}")
    result = np.array(times), np.stack(features)
    if with_duration:
        return result + (timestamp + last_step,)
    return result


def contiguous_runs(times):
    """Split at a missed observation or oversampling; never join two runs across a gap."""
    steps = np.diff(times)
    cuts = np.flatnonzero((steps < 0.25) | (steps > 0.75)) + 1
    return np.split(np.arange(len(times)), cuts)


class CausalVisualTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(64, 32, 3)
        self.second = nn.Conv1d(32, 32, 3, dilation=2)
        self.head = nn.Conv1d(32, 1, 1)

    def forward(self, x):
        h = F.gelu(self.first(F.pad(x.transpose(1, 2), (2, 0))))
        h = F.gelu(self.second(F.pad(h, (4, 0))))
        return self.head(h).squeeze(1)


def score_observations(model, times, features):
    """Emit NaN at the first observation of each run (insufficient temporal evidence)."""
    scores = np.full(len(times), np.nan)
    with torch.inference_mode():
        for indices in contiguous_runs(times):
            if len(indices) >= 2:
                # Overlap chunks by the exact receptive history.
                for offset in range(1, len(indices), 512):
                    start = max(0, offset - CONTEXT + 1)
                    end = min(len(indices), offset + 512)
                    x = torch.from_numpy(features[indices[start:end]]).unsqueeze(0)
                    probs = model(x).sigmoid()[0, offset - start:].tolist()
                    scores[indices[offset:end]] = probs
    return scores


class VisualCandidate:
    def __init__(self, path):
        path = Path(path)
        with path.open("rb") as stream:
            fingerprint = hashlib.sha256(stream.read()).hexdigest()
            stream.seek(0)
            data = torch.load(stream, weights_only=True, map_location="cpu")
        if data["format"] != FORMAT:
            raise ValueError("Unsupported visual checkpoint")
        self.manifest_sha256 = data["manifest_sha256"]
        self.data_kind = data["data_kind"]
        self.model = CausalVisualTCN()
        self.model.load_state_dict(data["state_dict"], strict=True)
        self.model.eval()
        self.sha256 = fingerprint
        self.threshold = float(data["threshold"])
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid calibration threshold")

    def summarize(self, times, features, live=False):
        scores = score_observations(self.model, times, features)
        valid = np.flatnonzero(np.isfinite(scores))
        if not len(valid) or (live and not np.isfinite(scores[-1])):
            return {"status": "INSUFFICIENT_EVIDENCE", "checkpoint_sha256": self.sha256}
        pos = len(scores) - 1 if live else valid[np.argmax(scores[valid])]
        return {"status": "SCORED", "data_kind": self.data_kind, "model": FORMAT, "checkpoint_sha256": self.sha256,
                "scope": "live_window_end" if live else "clip_peak",
                "score": float(scores[pos]), "time_sec": float(times[pos]),
                "threshold": self.threshold, "above_threshold": bool(scores[pos] > self.threshold),
                "scored_observations": len(valid), "total_observations": len(times)}
