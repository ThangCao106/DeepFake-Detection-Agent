"""Compare scores on a fixed labeled audio manifest.

Both score files are UTF-8 CSVs with sample_id,score. Higher scores indicate
fake speech by default. Use --candidate-higher-real for bona-fide scores.
The manifest is a JSON samples array (as in audio_manifest.json) or a CSV with
sample_id,true_label. Select named score columns to compare two branches in one CSV.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def read_scores(path, higher_real=False, column="score"):
    scores = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"sample_id", column}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: expected sample_id and {column} columns")
        for row in rows:
            key = row["sample_id"]
            value = float(row[column])
            if not key or key in scores or not math.isfinite(value):
                raise ValueError(f"{path}: invalid or duplicate score for {key!r}")
            scores[key] = -value if higher_real else value
    return scores


def metrics(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    delta = fpr + tpr - 1.0
    i = int(np.flatnonzero(delta >= 0)[0])
    # Interpolate at the crossing of false positive and false negative rates.
    fraction = -delta[i - 1] / (delta[i] - delta[i - 1])
    eer = fpr[i - 1] + fraction * (fpr[i] - fpr[i - 1])
    return {"auroc": float(roc_auc_score(labels, scores)), "eer": float(eer)}


def compare(samples, baseline, candidate):
    labels = {}
    for sample in samples:
        key = sample["sample_id"]
        name = sample["true_label"]
        if not key or key in labels or name not in ("Deepfake", "Realism"):
            raise ValueError(f"Invalid manifest ID or label for {key!r}")
        labels[key] = int(name == "Deepfake")
    if len(set(labels.values())) != 2:
        raise ValueError("The manifest must include both real and fake clips")
    results = {}
    for model, score_map in (("baseline", baseline), ("candidate", candidate)):
        missing = labels.keys() - score_map.keys()
        extra = score_map.keys() - labels.keys()
        if missing or extra:
            raise ValueError(f"{model}: missing {len(missing)} IDs {sorted(missing)[:5]}, "
                             f"unexpected {len(extra)} IDs {sorted(extra)[:5]}")
        results[model] = metrics(list(labels.values()), [score_map[key] for key in labels])
    return {"clips": len(labels), "fake_clips": sum(labels.values()), **results,
            "candidate_minus_baseline": {key: results["candidate"][key] - results["baseline"][key]
                                        for key in ("auroc", "eer")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline-column", default="score")
    parser.add_argument("--candidate-column", default="score")
    parser.add_argument("--baseline-higher-real", action="store_true")
    parser.add_argument("--candidate-higher-real", action="store_true")
    args = parser.parse_args()
    try:
        with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
            if args.manifest.suffix.lower() == ".csv":
                samples = list(csv.DictReader(stream))
            else:
                samples = json.load(stream)["samples"]
        result = compare(samples, read_scores(args.baseline, args.baseline_higher_real, args.baseline_column),
                         read_scores(args.candidate, args.candidate_higher_real, args.candidate_column))
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
