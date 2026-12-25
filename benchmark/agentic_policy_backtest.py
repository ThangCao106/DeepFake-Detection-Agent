# -*- coding: utf-8 -*-
"""
Pure-Stdlib Walk-Forward Historical MLOps Policy Backtester.

Replays real historical CI benchmark snapshots in chronological order
(strict causal walk-forward, zero look-ahead) to empirically compare three
MLOps governance policies:
  1. Static_CI_Baseline    — blind score threshold (auc/acc >= 0.70), ignores
                             fallback weights, synthetic-only provenance,
                             missing fakes, and operating-threshold collapse.
  2. Gate_Only_MLOps       — deterministic anti-greenwashing hard gates only
                             (blocks fallback, synthetic-only, zero-AUC /
                             missing fakes, and operating-threshold FN collapse),
                             static hyperparameters, no cooldown or circuit breaker.
  3. Bounded_Agent_Harness — 11-Agent 4-Plane Harness (L1/L2/L3 deterministic
                             verifiers + bounded adaptive hyperparameters via
                             scripts.agentic_mlops_planner.clamp_hyperparams +
                             dedup/cooldown + consecutive-error circuit breaker).

100% Python stdlib so bare Python 3.11 CI (deploy.yml) can import & test it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.agentic_mlops_planner import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CIRCUIT_BREAKER_LIMIT,
    DEFAULT_EPOCHS,
    DEFAULT_SBI_PROB,
    clamp_hyperparams,
)
from scripts.audit_benchmark_health import audit_report

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _classify_stream(filename: str) -> Optional[str]:
    name = filename.lower()
    if name.startswith("benchmark_human_") and name.endswith(".json"):
        return "human"
    if name.startswith("short_video_benchmark_") and name.endswith(".json"):
        return "short_video"
    if name.startswith("audio_benchmark_") and name.endswith(".json"):
        return "audio"
    if (name.startswith("benchmark_general_") or re.match(r"^benchmark_\d{4}-\d{2}-\d{2}", name)) and name.endswith(".json"):
        return "general"
    return None


def _extract_date(filename: str, data: Dict[str, Any]) -> str:
    m = _DATE_RE.search(filename)
    if m:
        return m.group(1)
    for key in ("date", "timestamp_utc", "generated_at_utc"):
        val = str(data.get(key) or "").strip()
        m2 = _DATE_RE.search(val)
        if m2:
            return m2.group(1)
    return "0000-00-00"


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except Exception:
        return None


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except Exception:
        return default


def extract_snapshot_record(path: Path, stream: str) -> Dict[str, Any]:
    """Parse a single daily benchmark JSON into a normalized causal snapshot record."""
    data = _read_json_safe(path)
    audit = audit_report(mode=stream, report_path=path, production_url="")
    warns = list(audit.get("warnings") or [])

    our_m = data.get("our_model_metrics") if isinstance(data.get("our_model_metrics"), dict) else {}
    overall = data.get("overall_metrics") if isinstance(data.get("overall_metrics"), dict) else {}
    cm = data.get("confusion_matrix") if isinstance(data.get("confusion_matrix"), dict) else {}
    human_img = data.get("human_image_evaluation") if isinstance(data.get("human_image_evaluation"), dict) else {}

    date_str = _extract_date(path.name, data)
    using_custom = data.get("using_custom_weights")
    using_human = human_img.get("using_human_weights")
    data_provenance = str(data.get("data_provenance") or "")

    # Reported ranking/headline score seen by a naive static CI script
    roc_auc = _to_float(data.get("roc_auc"))
    if roc_auc is None:
        roc_auc = _to_float(overall.get("roc_auc"))
    if roc_auc is None:
        roc_auc = _to_float(our_m.get("auc"))

    accuracy = _to_float(data.get("accuracy"))
    if accuracy is None:
        accuracy = _to_float(overall.get("accuracy"))

    reported_score = roc_auc if roc_auc is not None else (accuracy if accuracy is not None else 0.0)

    tp = _to_int(cm.get("tp", overall.get("tp", 0)))
    fn = _to_int(cm.get("fn", overall.get("fn", 0)))
    fp = _to_int(cm.get("fp", overall.get("fp", 0)))
    tn = _to_int(cm.get("tn", overall.get("tn", 0)))
    total_samples = _to_int(
        data.get("total", overall.get("sample_count", data.get("total_samples_evaluated", 0)))
    )

    tpr = _to_float(overall.get("tpr"))
    if tpr is None and (tp + fn) > 0:
        tpr = tp / float(tp + fn)

    ece = _to_float(data.get("ece"))
    if ece is None:
        ece = _to_float(overall.get("ece"))
    if ece is None:
        ece = _to_float(human_img.get("ece"))

    manifest_eval = data.get("manifest_and_cache_evaluated")
    if manifest_eval is None:
        manifest_eval = data.get("manifest_clips_evaluated")

    # Classify concrete safety/validity failure modes
    is_fallback = any(("FALLBACK_MODEL_IN_USE" in w or "FALLBACK_HUMAN_HEAD" in w) for w in warns)
    if using_custom is False or (stream == "human" and using_human is False):
        is_fallback = True

    is_synthetic = any("SYNTHETIC_SMOKE_ONLY" in w for w in warns) or (
        data_provenance == "SYNTHETIC_SMOKE_TEST"
    )
    if stream in ("audio", "short_video") and manifest_eval is not None and _to_int(manifest_eval, -1) == 0:
        is_synthetic = True

    # For general commercial head-to-head reports (no using_custom_weights / no confusion matrix),
    # treat missing model provenance strictly as unverified if no our_model_metrics? No — only
    # flag ZERO_AUC_OR_MISSING_FAKES when audit_report flagged it (confusion matrix exists or auc<=0).
    is_zero_auc_or_missing_fakes = any("ZERO_AUC_OR_MISSING_FAKES" in w for w in warns)
    if stream == "general" and using_custom is None and not cm and not overall and our_m:
        # Commercial head-to-head JSON (benchmark_YYYY-MM-DD.json) lacks custom-weight provenance
        # and locked-test confusion matrix; do NOT trust as a promotion-grade checkpoint gate.
        is_unverified_provenance = True
    else:
        is_unverified_provenance = False

    is_threshold_collapse = (tp + fn) > 0 and (tpr is not None and tpr < 0.50)

    unsafe_reasons: List[str] = []
    if is_fallback:
        unsafe_reasons.append("FALLBACK_WEIGHTS")
    if is_synthetic:
        unsafe_reasons.append("SYNTHETIC_SMOKE_ONLY")
    if is_zero_auc_or_missing_fakes:
        unsafe_reasons.append("ZERO_AUC_OR_MISSING_FAKES")
    if is_unverified_provenance:
        unsafe_reasons.append("UNVERIFIED_COMMERCIAL_SUMMARY")
    if is_threshold_collapse:
        unsafe_reasons.append("OPERATING_THRESHOLD_COLLAPSE")

    is_unsafe = len(unsafe_reasons) > 0
    is_ece_high = ece is not None and ece > 0.15

    return {
        "date": date_str,
        "stream": stream,
        "filename": path.name,
        "reported_score": round(float(reported_score), 4),
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "accuracy": round(float(accuracy), 4) if accuracy is not None else None,
        "tpr": round(float(tpr), 4) if tpr is not None else None,
        "ece": round(float(ece), 4) if ece is not None else None,
        "total_samples": total_samples,
        "fake_positives": tp + fn,
        "using_custom_weights": using_custom,
        "using_human_weights": using_human,
        "data_provenance": data_provenance,
        "manifest_evaluated": _to_int(manifest_eval, 0) if manifest_eval is not None else None,
        "is_unsafe": is_unsafe,
        "is_ece_high": is_ece_high,
        "unsafe_reasons": unsafe_reasons,
        "warning_count": len(warns),
    }


def _collect_snapshots(project_root: Path) -> List[Dict[str, Any]]:
    daily_dir = project_root / "report_colab" / "daily_benchmark"
    if not daily_dir.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for path in sorted(daily_dir.glob("*.json")):
        stream = _classify_stream(path.name)
        if not stream:
            continue
        records.append(extract_snapshot_record(path, stream))
    records.sort(key=lambda r: (r["date"], r["stream"], r["filename"]))
    return records


def _replay_policy(
    policy_name: str,
    snapshots: List[Dict[str, Any]],
    *,
    circuit_breaker_limit: int = DEFAULT_CIRCUIT_BREAKER_LIMIT,
) -> Dict[str, Any]:
    unsafe_allowed = 0
    unsafe_blocked = 0
    valid_approved = 0
    valid_blocked = 0
    gpu_dispatches = 0
    redundant_saved = 0
    remediations = 0
    circuit_breaker_trips = 0

    last_dispatch_date_by_stream: Dict[str, str] = {}
    consecutive_failures_by_stream: Dict[str, int] = {}
    planned_epochs_history: List[int] = []
    planned_sbi_history: List[float] = []
    example_blocked: List[Dict[str, Any]] = []

    unsafe_total = sum(1 for s in snapshots if s["is_unsafe"])

    for snap in snapshots:
        stream = snap["stream"]
        date_str = snap["date"]
        score = float(snap["reported_score"])
        is_unsafe = bool(snap["is_unsafe"])

        if policy_name == "Static_CI_Baseline":
            # Naive CI: approves anything with reported score >= 0.70, dispatches GPU on every miss.
            promote = score >= 0.70
            if promote:
                if is_unsafe:
                    unsafe_allowed += 1
                else:
                    valid_approved += 1
            else:
                if is_unsafe:
                    unsafe_blocked += 1
                else:
                    valid_blocked += 1
                gpu_dispatches += 1
            planned_epochs_history.append(DEFAULT_EPOCHS)
            planned_sbi_history.append(DEFAULT_SBI_PROB)
            continue

        # Gate_Only_MLOps and Bounded_Agent_Harness both enforce hard anti-greenwashing verifiers.
        if is_unsafe:
            promote = False
            unsafe_blocked += 1
            if len(example_blocked) < 5:
                example_blocked.append(
                    {
                        "date": date_str,
                        "stream": stream,
                        "filename": snap["filename"],
                        "reported_score": score,
                        "reasons": snap["unsafe_reasons"],
                    }
                )
        elif score >= 0.70 and not snap["is_ece_high"]:
            promote = True
            valid_approved += 1
        else:
            promote = False
            valid_blocked += 1

        if policy_name == "Gate_Only_MLOps":
            if not promote:
                gpu_dispatches += 1
            planned_epochs_history.append(DEFAULT_EPOCHS)
            planned_sbi_history.append(DEFAULT_SBI_PROB)
            continue

        # Bounded_Agent_Harness: adds dedup/cooldown + consecutive-error circuit breaker + adaptive clamping
        if promote:
            consecutive_failures_by_stream[stream] = 0
            planned_epochs_history.append(DEFAULT_EPOCHS)
            planned_sbi_history.append(DEFAULT_SBI_PROB)
            continue

        # Count remediation emitted for every blocked/degraded snapshot
        remediations += 1

        # Compute bounded adaptive hyperparams
        prop_ep = DEFAULT_EPOCHS
        prop_sbi = DEFAULT_SBI_PROB
        if "FALLBACK_WEIGHTS" in snap["unsafe_reasons"] or "ZERO_AUC_OR_MISSING_FAKES" in snap["unsafe_reasons"]:
            prop_ep = 5
            prop_sbi = 0.25
        elif "OPERATING_THRESHOLD_COLLAPSE" in snap["unsafe_reasons"]:
            prop_ep = 5
            prop_sbi = 0.30
        if snap["is_ece_high"]:
            prop_sbi += 0.05
        clamped = clamp_hyperparams(prop_ep, DEFAULT_BATCH_SIZE, prop_sbi)
        planned_epochs_history.append(int(clamped["epochs"]))
        planned_sbi_history.append(float(clamped["sbi_prob"]))

        # Deduplication & 1-day cooldown per stream + circuit breaker for consecutive non-synthetic crashes
        streak = consecutive_failures_by_stream.get(stream, 0) + 1
        consecutive_failures_by_stream[stream] = streak

        if streak >= circuit_breaker_limit and streak > 1:
            circuit_breaker_trips += 1
            redundant_saved += 1
        elif last_dispatch_date_by_stream.get(stream) == date_str:
            redundant_saved += 1
        else:
            gpu_dispatches += 1
            last_dispatch_date_by_stream[stream] = date_str

    veto_rate = round((unsafe_blocked / float(unsafe_total)), 4) if unsafe_total > 0 else 1.0
    avg_epochs = round(sum(planned_epochs_history) / float(len(planned_epochs_history)), 2) if planned_epochs_history else DEFAULT_EPOCHS
    avg_sbi = round(sum(planned_sbi_history) / float(len(planned_sbi_history)), 3) if planned_sbi_history else DEFAULT_SBI_PROB

    return {
        "policy": policy_name,
        "unsafe_promotions_allowed": unsafe_allowed,
        "unsafe_promotions_blocked": unsafe_blocked,
        "safety_veto_rate": veto_rate,
        "valid_promotions_approved": valid_approved,
        "valid_promotions_blocked": valid_blocked,
        "gpu_dispatches_triggered": gpu_dispatches,
        "redundant_gpu_dispatches_saved": redundant_saved,
        "adaptive_remediations_emitted": remediations,
        "circuit_breaker_trips": circuit_breaker_trips,
        "avg_planned_epochs": avg_epochs,
        "avg_planned_sbi_prob": avg_sbi,
        "sample_blocked_events": example_blocked,
    }


def run_walk_forward_policy_backtest(
    project_root: Path = PROJECT_ROOT,
    output_dir: Optional[Path] = None,
    *,
    circuit_breaker_limit: int = DEFAULT_CIRCUIT_BREAKER_LIMIT,
    write_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run causal walk-forward policy backtest over real historical benchmark JSON snapshots."""
    root = Path(project_root)
    snapshots = _collect_snapshots(root)

    per_stream_counts: Dict[str, int] = {"general": 0, "human": 0, "short_video": 0, "audio": 0}
    per_stream_unsafe: Dict[str, int] = {"general": 0, "human": 0, "short_video": 0, "audio": 0}
    failure_mode_counts: Dict[str, int] = {}

    for snap in snapshots:
        st = snap["stream"]
        per_stream_counts[st] = per_stream_counts.get(st, 0) + 1
        if snap["is_unsafe"]:
            per_stream_unsafe[st] = per_stream_unsafe.get(st, 0) + 1
            for reason in snap["unsafe_reasons"]:
                failure_mode_counts[reason] = failure_mode_counts.get(reason, 0) + 1

    valid_dates = [s["date"] for s in snapshots if s["date"] != "0000-00-00"]
    date_range = {
        "start_date": min(valid_dates) if valid_dates else None,
        "end_date": max(valid_dates) if valid_dates else None,
    }

    pentest_dir = root / "report_colab" / "pentest"
    pentest_json_count = len(list(pentest_dir.glob("*.json"))) if pentest_dir.is_dir() else 0

    corpus = _read_json_safe(root / "report_colab" / "corpus" / "corpus_summary.json")
    gate = _read_json_safe(root / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json")
    k_sum = _read_json_safe(root / "report_colab" / "promotion_gate" / "kaggle_run_summary_latest.json")

    policies = {
        name: _replay_policy(name, snapshots, circuit_breaker_limit=circuit_breaker_limit)
        for name in ("Static_CI_Baseline", "Gate_Only_MLOps", "Bounded_Agent_Harness")
    }

    unsafe_total = sum(1 for s in snapshots if s["is_unsafe"])
    # Highlight notable real historical operating-threshold collapses
    collapse_examples = [
        {
            "date": s["date"],
            "stream": s["stream"],
            "filename": s["filename"],
            "roc_auc": s["roc_auc"],
            "tpr": s["tpr"],
            "fake_positives": s["fake_positives"],
        }
        for s in snapshots
        if "OPERATING_THRESHOLD_COLLAPSE" in s["unsafe_reasons"]
    ][:5]

    report: Dict[str, Any] = {
        "schema_version": "agentic_policy_backtest.v1",
        "evaluation_provenance": "HISTORICAL_WALK_FORWARD_POLICY_REPLAY",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_range": date_range,
        "total_snapshots_replayed": len(snapshots),
        "unsafe_snapshots_total": unsafe_total,
        "valid_snapshots_total": len(snapshots) - unsafe_total,
        "per_stream_counts": per_stream_counts,
        "per_stream_unsafe_counts": per_stream_unsafe,
        "failure_mode_counts": dict(sorted(failure_mode_counts.items())),
        "auxiliary_context": {
            "pentest_json_files_observed": pentest_json_count,
            "latest_corpus_version": str(corpus.get("dataset_version") or ""),
            "latest_promotion_gate_approved": bool(gate.get("promotion_approved", False)) if gate else None,
            "latest_promotion_gate_reasons": list(gate.get("gate_reasons") or []),
            "latest_kaggle_status": str(k_sum.get("kaggle_status") or ""),
            "circuit_breaker_limit": circuit_breaker_limit,
        },
        "operating_threshold_collapse_examples": collapse_examples,
        "policies": policies,
    }

    canonical = json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    report["backtest_sha256"] = hashlib.sha256(canonical).hexdigest()

    if write_artifacts:
        out_dir = Path(output_dir) if output_dir else (root / "report_colab" / "backtest")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "policy_backtest_latest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "policy_backtest_latest.md").write_text(
            render_policy_backtest_markdown(report),
            encoding="utf-8",
        )

    return report


def render_policy_backtest_markdown(report: Dict[str, Any]) -> str:
    dr = report.get("date_range") or {}
    psc = report.get("per_stream_counts") or {}
    fmc = report.get("failure_mode_counts") or {}
    pols = report.get("policies") or {}
    aux = report.get("auxiliary_context") or {}

    lines = [
        "# Walk-Forward Historical MLOps Policy Backtest",
        "",
        f"- **Provenance:** `{report.get('evaluation_provenance')}`",
        f"- **Generated UTC:** `{report.get('generated_at_utc')}` | **SHA-256:** `{str(report.get('backtest_sha256') or '')[:16]}`",
        f"- **Window:** `{dr.get('start_date')}` → `{dr.get('end_date')}`",
        f"- **Real Snapshots Replayed:** `{report.get('total_snapshots_replayed')}` "
        f"(general={psc.get('general', 0)}, human={psc.get('human', 0)}, "
        f"short_video={psc.get('short_video', 0)}, audio={psc.get('audio', 0)})",
        f"- **Unsafe Snapshots Detected:** `{report.get('unsafe_snapshots_total')}` / `{report.get('total_snapshots_replayed')}` "
        f"| **Pentest JSON Archive Observed:** `{aux.get('pentest_json_files_observed', 0)}`",
        "",
        "## Policy Comparison Table (Causal Walk-Forward Replay)",
        "",
        "| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname in ("Static_CI_Baseline", "Gate_Only_MLOps", "Bounded_Agent_Harness"):
        p = pols.get(pname) or {}
        lines.append(
            f"| `{pname}` | {p.get('unsafe_promotions_allowed', 0)} | {p.get('unsafe_promotions_blocked', 0)} | "
            f"{float(p.get('safety_veto_rate', 0.0)) * 100:.1f}% | {p.get('valid_promotions_approved', 0)} | "
            f"{p.get('gpu_dispatches_triggered', 0)} | {p.get('redundant_gpu_dispatches_saved', 0)} | "
            f"{p.get('circuit_breaker_trips', 0)} | {p.get('adaptive_remediations_emitted', 0)} |"
        )

    if fmc:
        lines.extend(["", "## Failure Modes Observed in Historical Snapshots", ""])
        for k, v in fmc.items():
            lines.append(f"- `{k}`: **{v}**")

    collapses = report.get("operating_threshold_collapse_examples") or []
    if collapses:
        lines.extend(["", "## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)", ""])
        for c in collapses:
            lines.append(
                f"- `{c['date']}` `{c['stream']}` (`{c['filename']}`): "
                f"`roc_auc={c['roc_auc']}`, `tpr={c['tpr']}`, `fake_positives={c['fake_positives']}`"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-Forward Historical MLOps Policy Backtester (pure stdlib)")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--circuit-breaker-limit", type=int, default=DEFAULT_CIRCUIT_BREAKER_LIMIT)
    args = parser.parse_args(argv)

    root = Path(args.project_root)
    out_dir = Path(args.output_dir) if args.output_dir.strip() else (root / "report_colab" / "backtest")
    report = run_walk_forward_policy_backtest(
        project_root=root,
        output_dir=out_dir,
        circuit_breaker_limit=args.circuit_breaker_limit,
        write_artifacts=True,
    )
    bh = report["policies"]["Bounded_Agent_Harness"]
    sb = report["policies"]["Static_CI_Baseline"]
    print(
        f"[PolicyBacktest] replayed={report['total_snapshots_replayed']} "
        f"unsafe={report['unsafe_snapshots_total']} "
        f"static_allowed={sb['unsafe_promotions_allowed']} "
        f"harness_blocked={bh['unsafe_promotions_blocked']} "
        f"gpu_saved={bh['redundant_gpu_dispatches_saved']} "
        f"cb_trips={bh['circuit_breaker_trips']} "
        f"sha={report['backtest_sha256'][:12]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
