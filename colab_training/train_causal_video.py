"""Train and evaluate the visual TCN on a source-grouped JSONL manifest."""
import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from forensics_kernel.live_profiles import PROFILES, gap_mask, lowres_jpeg, validate_plan
from forensics_kernel.causal_video import (
    CONTEXT, FORMAT, CausalVisualTCN, VisualCandidate, contiguous_runs, read_video, score_observations,
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    groups = {k: [] for k in ("train", "dev", "calibration", "test")}
    ids, hashes, assigned, kinds = set(), set(), {}, set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            for k in ("clip_id", "source_id", "platform", "label_source", "file_path", "sha256"):
                if not isinstance(r[k], str) or not r[k].strip():
                    raise ValueError(f"Missing {k}")
            split, clip_id = r["split"], r["clip_id"]
            if split not in groups or clip_id in ids:
                raise ValueError("Invalid split or duplicate clip_id")
            ids.add(clip_id)
            r["path"] = (path.parent / r["file_path"]).resolve()
            actual = file_hash(r["path"])
            if actual != r["sha256"] or actual in hashes:
                raise ValueError("SHA-256 mismatch or duplicate media")
            hashes.add(actual)
            # Each known identity is protected independently, also across linked derivatives.
            if not isinstance(r["speaker_ids"], list):
                raise ValueError("speaker_ids must be a list (empty for unknown)")
            for field, values in (("source", [r["source_id"]]), ("speaker", r["speaker_ids"]),
                                  ("account", [r["account_id"]]), ("session", [r["session_id"]])):
                for value in values:
                    if value is None and field in {"account", "session"}:
                        continue
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid {field} ID")
                    if assigned.setdefault((field, value), split) != split:
                        raise ValueError(f"{field} ID crosses splits: {value}")
            if r["data_kind"] not in ("empirical", "smoke"):
                raise ValueError("data_kind must be empirical or smoke")
            kinds.add(r["data_kind"])
            if r["audio_label"] not in ("real", "fake", "unknown") or r["visual_label"] not in ("real", "fake"):
                raise ValueError("Invalid modality label")
            if r["generator_family"] is not None and not isinstance(r["generator_family"], str):
                raise ValueError("Invalid generator_family")
            duration = float(r["duration_sec"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid duration")
            spans = r["visual_segments"]
            if spans == "full":
                spans = [[0, duration]]
            if not isinstance(spans, list) or bool(spans) != (r["visual_label"] == "fake"):
                raise ValueError("Visual label and intervals disagree")
            end = -1
            for a, b in spans:
                if not (end <= a < b <= duration and a >= 0):
                    raise ValueError("Invalid or overlapping visual intervals")
                end = b
            r.update(duration_sec=duration, spans=spans)
            groups[split].append(r)
        except (TypeError, ValueError, KeyError, OSError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if len(kinds) != 1:
        raise ValueError("Separate empirical data and smoke fixtures")
    for split, rows in groups.items():
        if {r["visual_label"] for r in rows} != {"real", "fake"}:
            raise ValueError(f"{split} needs both visual classes")
    return groups


def split_inventory(rows):
    return {
        "sources": len({r["source_id"] for r in rows}),
        "clips_without_speaker_ids": sum(not r["speaker_ids"] for r in rows),
        "clips_without_account_id": sum(r["account_id"] is None for r in rows),
        "declared_visual_real_hours": sum(r["duration_sec"] for r in rows if not r["spans"]) / 3600,
        "visual_audio_labels": dict(Counter(f'{r["visual_label"]}/{r["audio_label"]}' for r in rows)),
        "platforms": dict(Counter(r["platform"] for r in rows)),
    }


def load_clips(rows, profile="clean"):
    for r in rows:
        times, features, duration = read_video(
            r["path"], with_duration=True, transform=lowres_jpeg if profile == "lowres_jpeg" else None
        )
        if profile == "sample_gap":
            keep = gap_mask(times)
            times, features = times[keep], features[keep]
        if abs(duration - r["duration_sec"]) > 0.15:
            raise ValueError(f"{r['clip_id']}: annotated duration differs from video ({duration:.3f}s)")
        target = np.zeros(len(times), dtype=np.float32)
        for a, b in r["spans"]:
            target[(times >= a) & (times < b)] = 1
        yield r, times, features, target


def predict(model, clips):
    return [(r, times, score_observations(model, times, features))
            for r, times, features, _ in clips]


def event_metrics(predictions, threshold, include_ranking=True):
    delays, peaks, labels = [], [], []
    events = false_alarms = ticks = valid_ticks = 0
    clean_hours = 0.0
    for row, times, scores in predictions:
        valid = np.isfinite(scores)
        hits = valid & (scores > threshold)
        onset = hits & ~np.r_[False, hits[:-1]]
        starts = times[onset]
        labels.append(int(bool(row["spans"])))
        peaks.append(float(np.max(scores[valid])) if valid.any() else None)
        ticks += len(times)
        valid_ticks += int(valid.sum())
        if not row["spans"]:
            false_alarms += len(starts)
            clean_hours += row["duration_sec"] / 3600
        for a, b in row["spans"]:
            events += 1
            inside = starts[(starts >= a) & (starts < b)]
            if len(inside):
                delays.append(float(inside[0] - a))
    paired = [(label, peak) for label, peak in zip(labels, peaks) if peak is not None]
    ranked = include_ranking and len({label for label, _ in paired}) == 2
    y, p = zip(*paired) if paired else ([], [])
    return {"clips": len(labels), "unscored_clips": len(labels) - len(paired),
            "clip_auroc": float(roc_auc_score(y, p)) if ranked else None,
            "clip_ap": float(average_precision_score(y, p)) if ranked else None,
            "events": events, "missed_events": events - len(delays),
            "recall_2s": sum(d <= 2 for d in delays) / events if events else None,
            "recall_5s": sum(d <= 5 for d in delays) / events if events else None,
            "detected_delay_p50_s": float(np.median(delays)) if delays else None,
            "detected_delay_p95_s": float(np.percentile(delays, 95)) if delays else None,
            "clean_hours": clean_hours, "false_alerts": false_alarms,
            "false_alerts_per_hour": false_alarms / clean_hours if clean_hours else None,
            "scored_fraction": valid_ticks / ticks if ticks else 0.0}


def replay_metrics(model, rows, threshold):
    """Pair stress tests on the same held-out clips and count dropped ticks in coverage."""
    results = {}
    clean = list(load_clips(rows))
    for profile in PROFILES:
        predictions = []
        clips = load_clips(rows, profile) if profile == "lowres_jpeg" else clean
        for row, times, features, _ in clips:
            if profile == "sample_gap":
                keep = gap_mask(times)
                scores = np.full(len(times), np.nan)
                scores[keep] = score_observations(model, times[keep], features[keep])
            else:
                scores = score_observations(model, times, features)
            predictions.append((row, times, scores))
        results[profile] = {
            platform: event_metrics([p for p in predictions if p[0]["platform"] == platform], threshold)
            for platform in sorted({row["platform"] for row in rows})
        }
    return results


def fit(groups, epochs, budget, live_weights=None):
    train, dev, cal = (list(load_clips(groups[k])) for k in ("train", "dev", "calibration"))
    for name, clips in (("train", train), ("dev", dev)):
        observed = set()
        for _, times, _, labels in clips:
            for run in contiguous_runs(times):
                observed.update(labels[run[1:]].tolist())
        if observed != {0.0, 1.0}:
            raise ValueError(f"{name} needs usable observations from both visual classes")
    variants = {}
    for row, times, features, labels in train:
        weights = (live_weights or {}).get(row["platform"], {})
        choices = {"clean": (row, times, features, labels)}
        if weights.get("lowres_jpeg", 0) > 0:
            choices["lowres_jpeg"] = next(load_clips([row], "lowres_jpeg"))
        if weights.get("sample_gap", 0) > 0:
            keep = gap_mask(times)
            choices["sample_gap"] = (row, times[keep], features[keep], labels[keep])
        variants[row["clip_id"]] = choices
    model = CausalVisualTCN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_loss, best = math.inf, None
    for epoch in range(epochs):
        model.train()
        random.shuffle(train)
        for row, times, x, labels in train:
            weights = (live_weights or {}).get(row["platform"])
            if weights:
                profile = random.choices(PROFILES, weights=[weights[k] for k in PROFILES])[0]
                _, times, x, labels = variants[row["clip_id"]][profile]
            for run in contiguous_runs(times):
                for start in range(1, len(run), 128):
                    left = max(0, start - CONTEXT + 1)
                    stop = min(len(run), start + 128)
                    logits = model(torch.from_numpy(x[run[left:stop]])[None])[0, start-left:]
                    loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(labels[run[start:stop]]))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
        model.eval()
        losses = []
        for (_, _, scores), (_, _, _, target) in zip(predict(model, dev), dev):
            valid = np.isfinite(scores)
            if valid.any():
                probs = np.clip(scores[valid], 1e-7, 1 - 1e-7)
                y = target[valid]
                losses.append(float(-(y*np.log(probs) + (1-y)*np.log1p(-probs)).mean()))
        if not losses:
            raise ValueError("No usable development observations")
        mean_loss = float(np.mean(losses))
        if mean_loss < best_loss:
            best_loss = mean_loss
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    predictions = predict(model, cal)
    scored_labels = {r["visual_label"] for r, _, scores in predictions if np.isfinite(scores).any()}
    if scored_labels != {"real", "fake"}:
        raise ValueError("Calibration needs scored real and fake clips")
    choices = []
    for threshold in np.linspace(0.0, 1.0, 101):
        metrics = event_metrics(predictions, float(threshold), include_ranking=False)
        if metrics["false_alerts_per_hour"] <= budget:
            choices.append((metrics["recall_5s"], metrics["recall_2s"], -metrics["false_alerts_per_hour"],
                            float(threshold)))
    threshold = max(choices)[-1]
    return {"format": FORMAT, "state_dict": best, "threshold": threshold, "dev_bce": best_loss,
            "data_kind": train[0][0]["data_kind"], "calibration": event_metrics(predictions, threshold)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("validate", "train", "evaluate"))
    p.add_argument("manifest", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--live-stress", action="store_true", help="Benchmark paired receiver profiles on test")
    p.add_argument("--live-plan", type=Path, help="Apply observed platform augmentations to train clips only")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--false-alerts-per-hour", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--holdout-generator", action="append", default=[], help="Require this family only in test")
    args = p.parse_args()
    try:
        groups = read_manifest(args.manifest)
        for family in args.holdout_generator:
            used = {k for k, rows in groups.items() if any(r["generator_family"] == family for r in rows)}
            if used != {"test"}:
                raise ValueError(f"Expected {family!r} in test only, found {sorted(used)}")
        digest = file_hash(args.manifest)
        counts = {k: len(v) for k, v in groups.items()}
        report = {"manifest_sha256": digest, "clip_counts": counts, "data_kind": groups["train"][0]["data_kind"]}
        if args.live_stress and args.mode != "evaluate":
            p.error("--live-stress applies only during evaluation")
        if args.mode == "validate":
            report["inventory"] = {k: split_inventory(rows) for k, rows in groups.items()}
        if args.mode != "validate" and args.checkpoint is None:
            p.error("--checkpoint is required")
        if args.live_plan is not None and args.mode != "train":
            p.error("--live-plan applies only during training")
        if args.mode == "train":
            if args.epochs < 1 or not math.isfinite(args.false_alerts_per_hour) or args.false_alerts_per_hour < 0:
                p.error("Invalid epochs or false-alert budget")
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            live_weights = None
            if args.live_plan:
                raw_plan = args.live_plan.read_bytes()
                live_weights = validate_plan(json.loads(raw_plan), groups)
                if groups["train"][0]["data_kind"] != "empirical":
                    p.error("--live-plan requires independently labelled empirical media")
            bundle = fit(groups, args.epochs, args.false_alerts_per_hour, live_weights)
            if live_weights:
                bundle["live_plan_sha256"] = hashlib.sha256(raw_plan).hexdigest()
                bundle["live_augmentation"] = live_weights
                report["live_plan_sha256"] = bundle["live_plan_sha256"]
            bundle.update(manifest_sha256=digest, seed=args.seed, epochs=args.epochs,
                          false_alert_budget=args.false_alerts_per_hour, holdout_generators=args.holdout_generator)
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=args.checkpoint.parent, delete=False) as temp:
                tmp = Path(temp.name)
            try:
                torch.save(bundle, tmp)
                os.replace(tmp, args.checkpoint)
            finally:
                tmp.unlink(missing_ok=True)
            report.update(checkpoint_sha256=file_hash(args.checkpoint), threshold=bundle["threshold"],
                          calibration=bundle["calibration"])
        if args.mode == "evaluate":
            candidate = VisualCandidate(args.checkpoint)
            if candidate.manifest_sha256 != digest:
                p.error("Manifest differs from the calibrated experiment")
            predictions = predict(candidate.model, load_clips(groups["test"]))
            report.update(checkpoint_sha256=candidate.sha256, threshold=candidate.threshold,
                          test=event_metrics(predictions, candidate.threshold))
            report["by_platform"] = {
                platform: event_metrics([x for x in predictions if x[0]["platform"] == platform],
                                        candidate.threshold)
                for platform in sorted({r["platform"] for r in groups["test"]})
            }
            if args.live_stress:
                report["live_stress"] = replay_metrics(candidate.model, groups["test"], candidate.threshold)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, OSError, ValueError) as exc:
        p.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
