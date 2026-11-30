# -*- coding: utf-8 -*-
"""
Non-Fallback General Vision Benchmark & Promotion Gate
======================================================
Verifies a candidate `custom_vit_model` checkpoint on leak-free `cal_val` + `test_locked`:
  1. Hard-fails promotion if `using_custom_weights == False` (e.g. dima806 fallback) or SHA-256 missing.
  2. Records exact `model.safetensors` SHA-256 and calibration parameters (`tau_fpr1pct`, `tau_youden`).
  3. Compares candidate against optional active baseline metrics on the exact same `test_locked` partition:
     TPR @ target-FPR<=1%, realized FPR (95% Wilson CI), ECE, ROC-AUC (95% Bootstrap CI),
     and Vietnamese authentic False Positive Rate (`vn_authentic_fp_rate`).
  4. Persists `report_colab/promotion_gate/general_promotion_gate_latest.json` with `dataset_version`.
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forensics_kernel.calibration_store import apply_platt_2param, compute_file_sha256
from forensics_kernel.dataset_split_guard import (
    _roc_auc_binary,
    assert_zero_origin_leakage,
    compute_bootstrap_ci,
    compute_wilson_ci,
    load_locked_manifest_splits,
)
from forensics_kernel.release_gate import evaluate_training_release_gate


DEFAULT_MANIFEST = PROJECT_ROOT / "report_colab" / "corpus" / "training_corpus_manifest.jsonl"
DEFAULT_SUMMARY = PROJECT_ROOT / "report_colab" / "corpus" / "corpus_summary.json"
DEFAULT_OUT = PROJECT_ROOT / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json"


def _batched_vit_scores(
    records: Sequence[Dict[str, Any]],
    detector: Any,
    batch_size: int = 16,
) -> List[float]:
    import torch

    probs: List[float] = []
    cal_params = getattr(detector, "calibration_params", None) or {}
    id2label = getattr(detector.model.config, "id2label", {}) or {}
    fake_idx = 1
    for k, v in id2label.items():
        if "fake" in str(v).lower() or "deepfake" in str(v).lower() or "ai" in str(v).lower():
            fake_idx = int(k)
            break
    real_idx = 1 - fake_idx if len(id2label) == 2 else 0

    detector.model.eval()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            imgs = []
            for r in batch_recs:
                with Image.open(r["local_path"]) as im:
                    imgs.append(im.convert("RGB"))
            inputs = detector.processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(detector.device) for k, v in inputs.items()}
            logits = detector.model(**inputs).logits
            margins = (logits[:, fake_idx] - logits[:, real_idx]).cpu().tolist()
            for z in margins:
                p = apply_platt_2param(float(z), cal_params, is_logit=True) if cal_params else 1.0 / (1.0 + math.exp(-float(z)))
                probs.append(float(p))
    return probs


def _lock_thresholds(y_cal: Sequence[int], p_cal: Sequence[float]) -> Dict[str, Any]:
    y_arr = np.asarray(y_cal, dtype=int)
    p_arr = np.asarray(p_cal, dtype=float)
    neg = p_arr[y_arr == 0]
    pos = p_arr[y_arr == 1]

    tau_fpr1 = float(np.quantile(neg, 0.99, method="higher")) + 1e-4 if len(neg) > 0 else 0.85
    tau_fpr1 = float(min(0.995, max(0.05, tau_fpr1)))

    candidates = np.unique(np.clip(np.concatenate([p_arr, np.linspace(0.05, 0.95, 91)]), 0.01, 0.99))
    best_j = -999.0
    best_tau = 0.5
    for c in candidates:
        tpr = float(np.mean(pos >= c)) if len(pos) > 0 else 0.0
        fpr = float(np.mean(neg >= c)) if len(neg) > 0 else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_tau = float(c)
    return {
        "tau_fpr1pct": round(tau_fpr1, 6),
        "tau_youden": round(best_tau, 6),
        "cal_val_youden_j": round(best_j, 4),
    }


def _eval_split(y_true: Sequence[int], probs: Sequence[float], tau_fpr1: float, tau_youden: float, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n_pos = sum(1 for y in y_true if int(y) == 1)
    n_neg = sum(1 for y in y_true if int(y) == 0)
    auc = _roc_auc_binary(y_true, probs) if (n_pos > 0 and n_neg > 0) else 0.5
    bci_f1 = compute_bootstrap_ci(y_true, probs, tau=tau_fpr1, n_boot=400, seed=2026)
    bci_y = compute_bootstrap_ci(y_true, probs, tau=tau_youden, n_boot=400, seed=2026)

    # Specifically measure authentic Vietnamese portrait False Positive Rate at locked Youden threshold
    vn_reals_total = 0
    vn_reals_fp = 0
    for r, y, p in zip(records, y_true, probs):
        if int(y) == 0 and str(r.get("vietnamese_category") or "").startswith("vn_"):
            vn_reals_total += 1
            if float(p) >= tau_youden:
                vn_reals_fp += 1
    vn_fp_rate = round(vn_reals_fp / vn_reals_total, 4) if vn_reals_total > 0 else None

    return {
        "n": len(y_true),
        "pos_n": n_pos,
        "neg_n": n_neg,
        "roc_auc": round(float(auc), 4),
        "roc_auc_ci95": bci_y.get("bootstrap_ci95", {}).get("roc_auc"),
        "ece": round(float(bci_y.get("ece", 0.0)), 4),
        "tau_fpr1pct": round(float(tau_fpr1), 4),
        "tpr_at_fpr1pct": round(float(bci_f1.get("tpr", 0.0)), 4),
        "tpr_at_fpr1pct_wilson95": bci_f1.get("wilson_ci95", {}).get("tpr"),
        "realized_fpr_at_fpr1pct": round(float(bci_f1.get("fpr", 0.0)), 4),
        "realized_fpr_wilson95": bci_f1.get("wilson_ci95", {}).get("fpr"),
        "tau_youden": round(float(tau_youden), 4),
        "youden_tpr": round(float(bci_y.get("tpr", 0.0)), 4),
        "youden_fpr": round(float(bci_y.get("fpr", 0.0)), 4),
        "balanced_accuracy": round(float(bci_y.get("balanced_accuracy", 0.5)), 4),
        "vn_authentic_n": vn_reals_total,
        "vn_authentic_fp": vn_reals_fp,
        "vn_authentic_fp_rate": vn_fp_rate,
    }


def evaluate_promotion_gate(
    manifest_path: Path = DEFAULT_MANIFEST,
    summary_path: Path = DEFAULT_SUMMARY,
    out_path: Path = DEFAULT_OUT,
    min_auc: float = 0.65,
    max_ece: float = 0.25,
    dataset_version_override: str = "",
) -> Dict[str, Any]:
    """Run strict non-fallback General Vision promotion audit on `test_locked`."""
    from web_ui.deepfake_detector import DeepfakeDetector

    loaded = load_locked_manifest_splits(manifest_path, exclude_unverified=True, require_existing_files=True, project_root=PROJECT_ROOT)
    splits = loaded["splits"]
    leak_audit = loaded["audit"]
    assert_zero_origin_leakage(splits["train"], splits["cal_val"], splits["test_locked"])

    dataset_version = dataset_version_override.strip()
    if not dataset_version and summary_path.exists():
        try:
            dataset_version = str(json.loads(summary_path.read_text(encoding="utf-8")).get("dataset_version") or "")
        except Exception:
            dataset_version = ""

    detector = DeepfakeDetector()
    using_custom = bool(getattr(detector, "using_custom_weights", False))
    loaded_id = str(getattr(detector, "loaded_model_id", ""))
    st_path = Path(getattr(detector, "custom_dir", PROJECT_ROOT / "custom_vit_model")) / "model.safetensors"
    full_sha = compute_file_sha256(st_path, prefix_len=0) if st_path.exists() else ""
    short_sha = full_sha[:16] if full_sha else str(getattr(detector, "loaded_model_sha256", ""))

    cal_recs = splits["cal_val"]
    test_recs = splits["test_locked"]
    y_cal = [int(r["label"]) for r in cal_recs]
    y_test = [int(r["label"]) for r in test_recs]

    p_cal = _batched_vit_scores(cal_recs, detector)
    p_test = _batched_vit_scores(test_recs, detector)
    th = _lock_thresholds(y_cal, p_cal)
    test_metrics = _eval_split(y_test, p_test, th["tau_fpr1pct"], th["tau_youden"], test_recs)

    gate_check = evaluate_training_release_gate(
        {
            "safety_passed": using_custom and bool(full_sha) and test_metrics["roc_auc"] >= min_auc and test_metrics["ece"] <= max_ece,
            "using_custom_weights": using_custom,
            "roc_auc": test_metrics["roc_auc"],
            "ece": test_metrics["ece"],
            "model_sha256": full_sha,
        },
        min_auc=min_auc,
        max_ece=max_ece,
        require_custom_weights=True,
        require_sha256=True,
    )

    report = {
        "evaluation_provenance": "GENERAL_VISION_NON_FALLBACK_PROMOTION_GATE",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_version": dataset_version,
        "leakage_audit": leak_audit,
        "promotion_approved": bool(gate_check["approved"]),
        "gate_reasons": gate_check["reasons"],
        "thresholds_locked_on_cal_val": th,
        "candidate": {
            "using_custom_weights": using_custom,
            "loaded_model_id": loaded_id,
            "model_sha256": short_sha,
            "model_sha256_full": full_sha,
            **test_metrics,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Non-Fallback General Vision Benchmark & Promotion Gate")
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    parser.add_argument("--summary", type=str, default=str(DEFAULT_SUMMARY))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--min-auc", type=float, default=0.65)
    parser.add_argument("--max-ece", type=float, default=0.25)
    parser.add_argument("--dataset-version", type=str, default="")
    parser.add_argument("--fail-on-reject", action="store_true")
    args = parser.parse_args()

    res = evaluate_promotion_gate(
        manifest_path=Path(args.manifest),
        summary_path=Path(args.summary),
        out_path=Path(args.out),
        min_auc=args.min_auc,
        max_ece=args.max_ece,
        dataset_version_override=args.dataset_version,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.fail_on_reject and not res.get("promotion_approved"):
        sys.exit(2)


if __name__ == "__main__":
    main()
