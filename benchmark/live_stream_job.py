"""Discover, verify and score public TikTok LIVE and YouTube Live windows for Colab."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch

from benchmark.live_discovery import SourceUnavailable, capture, discover, live_info
from colab_training.train_causal_video import file_hash
from forensics_kernel.causal_video import VisualCandidate, frame_descriptor, read_video, score_observations
from forensics_kernel.live_profiles import PLAN_FORMAT, PLATFORMS, gap_mask, lowres_jpeg

IMAGE_MODEL = "dima806/deepfake_vs_real_image_detection"
IMAGE_REVISION = "29e4cf9efc543845610045f6ba7e88e5cf9d9301"


class LiveDetector:
    def __init__(self, checkpoint=None):
        if checkpoint:
            candidate = VisualCandidate(checkpoint)
            if candidate.data_kind != "empirical":
                raise ValueError("Live inference requires an empirical checkpoint")
            self.model = candidate.model
            self.descriptor = frame_descriptor
            self.threshold = candidate.threshold
            self.identity = {"scope": "visual_tcn", "sha256": candidate.sha256}
        else:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            self.processor = AutoImageProcessor.from_pretrained(IMAGE_MODEL, revision=IMAGE_REVISION)
            self.model = AutoModelForImageClassification.from_pretrained(IMAGE_MODEL, revision=IMAGE_REVISION).eval()
            self.fake_id, = [int(k) for k, v in self.model.config.id2label.items() if v.lower() == "fake"]
            self.descriptor = lambda bgr: cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
            self.threshold = 0.5
            self.identity = {"scope": "frame_vit", "model": IMAGE_MODEL, "revision": IMAGE_REVISION}

    def scores(self, times, features):
        if self.identity["scope"] == "visual_tcn":
            return score_observations(self.model, times, features)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(features), 8):
                batch = self.processor(images=list(features[start:start + 8]), return_tensors="pt")
                scores.extend(self.model(**batch).logits.softmax(-1)[:, self.fake_id].tolist())
        return np.asarray(scores)

    def inspect(self, path):
        times, x, duration = read_video(path, with_duration=True, descriptor=self.descriptor)
        clean = self.scores(times, x)
        jpeg_times, jpeg = read_video(path, transform=lowres_jpeg, descriptor=self.descriptor)
        if not np.array_equal(times, jpeg_times):
            raise ValueError("Paired observations have different clocks")
        keep = gap_mask(times)
        sparse = np.full(len(times), np.nan)
        sparse[keep] = self.scores(times[keep], x[keep]) if self.identity["scope"] == "visual_tcn" else clean[keep]
        views = {"clean": clean, "lowres_jpeg": self.scores(times, jpeg), "sample_gap": sparse}
        result = {}
        for name, scores in views.items():
            valid = np.isfinite(scores)
            if not valid.any():
                raise SourceUnavailable("insufficient_evidence")
            peak = float(scores[valid].max())
            result[name] = {"peak_fake_score": peak, "above_model_threshold": peak > self.threshold,
                            "scored_fraction": float(valid.mean())}
        return duration, result


def training_plan(rows, detector):
    weights = {}
    for platform in PLATFORMS:
        sessions = [r["profiles"] for r in rows if r["platform"] == platform]
        if not sessions:
            continue
        # Receiver-side sensitivity controls training augmentation only. At least half remains clean.
        shift = {name: float(np.mean([abs(s[name]["peak_fake_score"] - s["clean"]["peak_fake_score"])
                                      for s in sessions])) for name in ("lowres_jpeg", "sample_gap")}
        total = sum(shift.values())
        scale = min(1.0, 0.5 / total) if total else 1.0
        shifted = {key: value * scale for key, value in shift.items()}
        weights[platform] = {"clean": 1.0 - sum(shifted.values()), **shifted}
    return {"format": PLAN_FORMAT, "status": "ready" if weights else "no_scored_sessions",
            "detector": detector, "weights_by_platform": weights,
            "evidence": [{k: row[k] for k in ("platform", "source_id", "account_id", "session_id", "sha256")}
                         for row in rows]}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def run(out, query, per_platform, seconds, checkpoint=None, keep_media=False):
    out.mkdir(parents=True, exist_ok=False)
    rows, counts, seen = [], {p: Counter() for p in PLATFORMS}, set()
    model = None
    for platform in PLATFORMS:
        stats = counts[platform]
        try:
            urls = discover(platform, query, min(3 * per_platform, 30))
        except Exception as exc:
            stats["discovery_error_" + type(exc).__name__] += 1
            continue
        stats["candidates"] = len(urls)
        for url in urls:
            if stats["scored"] >= per_platform:
                break
            try:
                info, account, session = live_info(platform, url)
                session = platform + ":" + session
                if session in seen:
                    continue
                seen.add(session)
                stats["confirmed_live"] += 1
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    path = Path(tmp) / "window.mkv"
                    started = datetime.now(timezone.utc).isoformat()
                    capture(info, path, seconds)
                    if model is None:
                        # A broken model must fail the run, even when discovery succeeded.
                        try:
                            model = LiveDetector(checkpoint)
                        except Exception as exc:
                            raise RuntimeError("Unable to initialize the live detector") from exc
                    duration, profiles = model.inspect(path)
                    digest = file_hash(path)
                    row = {"platform": platform, "session_id": session, "account_id": platform + ":" + account,
                           "source_id": session, "sha256": digest, "captured_at_utc": started,
                           "duration_sec": duration, "profiles": profiles, "label_status": "unreviewed",
                           "source_url": url, "model_threshold": model.threshold}
                    if keep_media:
                        directory = out / "media"
                        directory.mkdir(exist_ok=True)
                        destination = directory / (digest + ".mkv")
                        path.replace(destination)
                        row["file_path"] = destination.relative_to(out).as_posix()
                    rows.append(row)
                    stats["scored"] += 1
            except RuntimeError:
                raise
            except SourceUnavailable as exc:
                stats[str(exc)] += 1
            except Exception as exc:
                # Extractor/transport exceptions may include signed URLs. Export only their category.
                stats["source_error_" + type(exc).__name__] += 1
    identity = model.identity if model else None
    plan = training_plan(rows, identity)
    report = {"status": plan["status"], "detector": identity, "platforms": counts, "scored_sessions": len(rows),
              "query": query, "requested_seconds": seconds, "completed_utc": datetime.now(timezone.utc).isoformat()}
    (out / "sessions.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    write_json(out / "benchmark.json", report)
    write_json(out / "colab_plan.json", plan)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--query", default="Việt Nam")
    parser.add_argument("--per-platform", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path, help="Empirical visual TCN checkpoint")
    parser.add_argument("--keep-media", action="store_true", help="Retain local review clips")
    args = parser.parse_args()
    if not 1 <= args.per_platform <= 10 or not 4 <= args.seconds <= 120:
        parser.error("Require 1..10 sessions per platform and 4..120 seconds per window")
    report = run(args.out, args.query, args.per_platform, args.seconds, args.checkpoint, args.keep_media)
    print(json.dumps(report, indent=2))
    return 0 if report["scored_sessions"] else 2


if __name__ == "__main__":
    sys.exit(main())
