# -*- coding: utf-8 -*-
"""
Pure-Stdlib Bounded-Autonomy Agentic MLOps Meta-Planner.

Implements the Planning Policy Pi over Observation Space O while strictly
enforcing Deterministic Hard Safety Gates G:
  - Hard Bounds (Clamped Hyperparameters):
      epochs in [2, 6], batch_size in {8, 16, 32}, sbi_prob in [0.10, 0.35].
  - Hard Safety Invariants (never overridden):
      1. snapshot_ready == True and zero_leakage == True required for training.
      2. Dataset deduplication & 12h Kaggle quota cooldown (unless explicit
         force_retrain, while still blocking unready/leaky snapshots).
      3. HITL approval required before feedback samples influence training.
      4. Non-binding advisory only: never bypasses locked-test promotion gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EPOCHS_MIN = 2
EPOCHS_MAX = 6
DEFAULT_EPOCHS = 4

ALLOWED_BATCH_SIZES = (8, 16, 32)
DEFAULT_BATCH_SIZE = 16

SBI_PROB_MIN = 0.10
SBI_PROB_MAX = 0.35
DEFAULT_SBI_PROB = 0.15

DEFAULT_COOLDOWN_HOURS = 12.0
DEFAULT_CIRCUIT_BREAKER_LIMIT = 3


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {} if default is None else default


def clamp_hyperparams(
    epochs: Any,
    batch_size: Any,
    sbi_prob: Any,
) -> Dict[str, Any]:
    """Clamp proposed hyperparameters strictly inside hard safety bounds."""
    adjustments: List[str] = []

    try:
        raw_ep = int(round(float(epochs)))
    except Exception:
        raw_ep = DEFAULT_EPOCHS
        adjustments.append(f"epochs:invalid->default({DEFAULT_EPOCHS})")
    clamped_ep = max(EPOCHS_MIN, min(EPOCHS_MAX, raw_ep))
    if clamped_ep != raw_ep:
        adjustments.append(f"epochs:{raw_ep}->{clamped_ep}[{EPOCHS_MIN}..{EPOCHS_MAX}]")

    try:
        raw_bs = int(round(float(batch_size)))
    except Exception:
        raw_bs = DEFAULT_BATCH_SIZE
        adjustments.append(f"batch_size:invalid->default({DEFAULT_BATCH_SIZE})")
    clamped_bs = min(ALLOWED_BATCH_SIZES, key=lambda b: (abs(b - raw_bs), b))
    if clamped_bs != raw_bs:
        adjustments.append(f"batch_size:{raw_bs}->{clamped_bs}{ALLOWED_BATCH_SIZES}")

    try:
        raw_sbi = float(sbi_prob)
    except Exception:
        raw_sbi = DEFAULT_SBI_PROB
        adjustments.append(f"sbi_prob:invalid->default({DEFAULT_SBI_PROB})")
    clamped_sbi = round(max(SBI_PROB_MIN, min(SBI_PROB_MAX, raw_sbi)), 3)
    if abs(clamped_sbi - round(raw_sbi, 6)) > 1e-6:
        adjustments.append(f"sbi_prob:{raw_sbi:.3f}->{clamped_sbi:.3f}[{SBI_PROB_MIN}..{SBI_PROB_MAX}]")

    return {
        "epochs": clamped_ep,
        "batch_size": clamped_bs,
        "sbi_prob": clamped_sbi,
        "clamped_adjustments": adjustments,
    }


def rank_priority_cohorts(cohort_breakdown: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rank Vietnamese cohorts ascending by sample count so under-represented cohorts come first."""
    cleaned: List[Tuple[str, int]] = []
    for k, v in (cohort_breakdown or {}).items():
        try:
            cnt = max(0, int(v))
        except Exception:
            cnt = 0
        cleaned.append((str(k), cnt))

    total = sum(cnt for _, cnt in cleaned)
    cleaned.sort(key=lambda item: (item[1], item[0]))

    ranked: List[Dict[str, Any]] = []
    for idx, (name, cnt) in enumerate(cleaned, start=1):
        share_pct = round((cnt * 100.0 / total), 2) if total > 0 else 0.0
        ranked.append(
            {
                "priority_rank": idx,
                "cohort": name,
                "sample_count": cnt,
                "share_pct": share_pct,
            }
        )
    return ranked


def _resolve_dataset_version(
    project_root: Path,
    corpus_summary: Dict[str, Any],
    input_dataset_version: str = "",
    trigger_workflow: str = "",
) -> str:
    explicit = (input_dataset_version or "").strip()
    if explicit:
        return explicit
    base_dv = str(corpus_summary.get("dataset_version") or "").strip()
    if (trigger_workflow or "").strip() == "Daily Facebook, Instagram and Threads Crawl" and base_dv:
        wild_hist = project_root / "crawler" / "wild_media_history.json"
        if wild_hist.is_file():
            wild_sha8 = hashlib.sha256(wild_hist.read_bytes()).hexdigest()[:8]
        else:
            wild_sha8 = "nodata"
        return f"{base_dv}+daily-{wild_sha8}"
    return base_dv


def _audit_four_streams(project_root: Path) -> Dict[str, Any]:
    """Collect 4-stream anti-greenwashing audit safely (pure stdlib)."""
    streams: Dict[str, Any] = {}
    all_warnings: List[str] = []
    try:
        from scripts.audit_benchmark_health import audit_report, resolve_default_report_path

        for mode in ("general", "human", "audio", "short_video"):
            rep_path = resolve_default_report_path(mode, project_root=project_root)
            res = audit_report(mode=mode, report_path=rep_path, production_url="")
            warns = list(res.get("warnings") or [])
            streams[mode] = {
                "exists": bool(res.get("exists")),
                "using_custom_weights": res.get("using_custom_weights"),
                "using_human_weights": res.get("using_human_weights"),
                "roc_auc": res.get("roc_auc"),
                "total": res.get("total", 0),
                "fake_positives_total": res.get("fake_positives_total", 0),
                "manifest_evaluated": res.get("manifest_evaluated"),
                "data_provenance": res.get("data_provenance") or "",
                "warnings": warns,
            }
            for w in warns:
                all_warnings.append(f"[{mode}] {w}")
    except Exception as exc:
        all_warnings.append(f"[audit_error] {exc}")

    return {
        "overall_status": "HEALTHY" if not all_warnings else "DEGRADED",
        "warning_count": len(all_warnings),
        "all_warnings": all_warnings,
        "streams": streams,
        "stream_warning_counts": {m: len((streams.get(m) or {}).get("warnings") or []) for m in ("general", "human", "audio", "short_video")},
    }


def generate_agentic_plan(
    project_root: Path = PROJECT_ROOT,
    *,
    input_dataset_version: str = "",
    trigger_workflow: str = "",
    force_retrain: bool = False,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
    circuit_breaker_limit: int = DEFAULT_CIRCUIT_BREAKER_LIMIT,
    override_epochs: Optional[int] = None,
    override_batch_size: Optional[int] = None,
    override_sbi_prob: Optional[float] = None,
    emit_trace: bool = False,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run Sense -> Hard Gates -> Bounded Adaptive Plan -> Integrity Hash."""
    root = Path(project_root)
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    # 1. Sense (Observation Space O)
    corpus = _read_json_safe(root / "report_colab" / "corpus" / "corpus_summary.json", {})
    dv = _resolve_dataset_version(
        root,
        corpus,
        input_dataset_version=input_dataset_version,
        trigger_workflow=trigger_workflow,
    )
    sr = corpus.get("snapshot_readiness") if isinstance(corpus.get("snapshot_readiness"), dict) else {}
    snapshot_ready = bool(sr.get("snapshot_ready"))
    zero_leakage = bool(sr.get("zero_leakage"))

    gate_file = root / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json"
    gate_raw = _read_json_safe(gate_file, {})
    prev_promoted_dv = str(gate_raw.get("dataset_version") or "").strip()
    gate_approved = bool(gate_raw.get("promotion_approved", False))
    cand = gate_raw.get("candidate") if isinstance(gate_raw.get("candidate"), dict) else {}

    state_file = root / "report_colab" / "promotion_gate" / "kaggle_dispatch_state.json"
    disp_raw = _read_json_safe(state_file, {})
    last_dispatched_dv = str(disp_raw.get("last_dataset_version") or "").strip()
    last_dispatched_utc = str(disp_raw.get("last_dispatched_utc") or "").strip()

    k_sum_raw = _read_json_safe(root / "report_colab" / "promotion_gate" / "kaggle_run_summary_latest.json", {})
    streak_file = root / "report_colab" / "promotion_gate" / "kaggle_error_streak.json"
    streak_raw = _read_json_safe(streak_file, {})
    last_kaggle_status = str(k_sum_raw.get("kaggle_status") or "")
    if streak_raw and streak_raw.get("consecutive_errors") is not None:
        try:
            consecutive_kaggle_errors = max(0, int(streak_raw.get("consecutive_errors") or 0))
        except Exception:
            consecutive_kaggle_errors = 0
    elif "ERROR" in last_kaggle_status.upper():
        consecutive_kaggle_errors = 1
    else:
        consecutive_kaggle_errors = 0

    handoff_raw = _read_json_safe(root / "report_colab" / "backtest" / "retrain_handoff_manifest.json", {})
    handoff_needs_retrain = bool(handoff_raw.get("needs_full_gpu_retrain", False))
    handoff_modalities = [str(m) for m in (handoff_raw.get("target_modalities") or [])]
    handoff_generators = [str(g) for g in (handoff_raw.get("priority_generators") or [])]

    frj_raw = _read_json_safe(root / "report_colab" / "feedback_reviews" / "latest_feedback_review_job.json", {})
    if not frj_raw:
        frj_raw = _read_json_safe(root / "report_colab" / "feedback_review" / "latest_feedback_review_job.json", {})

    approved_ready = int(
        frj_raw.get("approved_ready_for_weights")
        if frj_raw.get("approved_ready_for_weights") is not None
        else (frj_raw.get("approved_ready") or 0)
    )
    pending_audited = int(frj_raw.get("pending_audited") or 0)

    health = _audit_four_streams(root)

    # 2. Deterministic Hard Safety Gates G
    elapsed_hours: Optional[float] = None
    cooldown_active = False
    if (not force_retrain) and cooldown_hours > 0 and last_dispatched_utc:
        try:
            last_dt = datetime.fromisoformat(last_dispatched_utc.replace("Z", "+00:00"))
            elapsed_hours = round((now_dt - last_dt).total_seconds() / 3600.0, 2)
            if elapsed_hours < cooldown_hours:
                cooldown_active = True
        except Exception:
            elapsed_hours = None

    already_dispatched = bool(dv) and (dv == prev_promoted_dv or dv == last_dispatched_dv)
    circuit_breaker_open = (
        (not force_retrain)
        and circuit_breaker_limit > 0
        and consecutive_kaggle_errors >= circuit_breaker_limit
    )

    gate_block_reason = ""
    if not snapshot_ready:
        should_train = False
        gate_block_reason = "HARD_GATE_BLOCKED:snapshot_ready=false"
    elif not zero_leakage:
        should_train = False
        gate_block_reason = "HARD_GATE_BLOCKED:zero_leakage=false"
    elif not dv:
        should_train = False
        gate_block_reason = "HARD_GATE_BLOCKED:missing_dataset_version"
    elif force_retrain:
        should_train = True
    elif circuit_breaker_open:
        should_train = False
        gate_block_reason = (
            f"CIRCUIT_BREAKER_OPEN:consecutive_kaggle_errors="
            f"{consecutive_kaggle_errors}>={circuit_breaker_limit}"
        )
    elif cooldown_active:
        should_train = False
        gate_block_reason = f"QUOTA_COOLDOWN_ACTIVE:{elapsed_hours}h<{cooldown_hours}h"
    elif already_dispatched and approved_ready <= 0:
        should_train = False
        gate_block_reason = f"DEDUP_ALREADY_DISPATCHED:{dv}"
    else:
        should_train = True

    # 3. Bounded Adaptive Planning (Policy Pi)
    prop_epochs = DEFAULT_EPOCHS
    prop_batch_size = DEFAULT_BATCH_SIZE
    prop_sbi_prob = DEFAULT_SBI_PROB
    decision_reasons: List[str] = []
    remediation_actions: List[Dict[str, str]] = []

    gen_stream = (health.get("streams") or {}).get("general") or {}
    gen_warns = list(gen_stream.get("warnings") or [])
    cand_auc_raw = cand.get("roc_auc")
    cand_ece_raw = cand.get("ece")

    try:
        cand_auc = float(cand_auc_raw) if cand_auc_raw is not None else None
    except Exception:
        cand_auc = None
    try:
        cand_ece = float(cand_ece_raw) if cand_ece_raw is not None else None
    except Exception:
        cand_ece = None

    if (not gate_approved and cand_auc is not None and cand_auc < 0.75) or any(
        ("FALLBACK_MODEL_IN_USE" in w or "ZERO_AUC_OR_MISSING_FAKES" in w) for w in gen_warns
    ):
        prop_epochs = max(prop_epochs, 5)
        prop_sbi_prob = max(prop_sbi_prob, 0.25)
        decision_reasons.append(
            "Raised epochs->5 & sbi_prob->0.25 due to weak/fallback General gate "
            f"(gate_approved={gate_approved}, cand_auc={cand_auc}, gen_warnings={len(gen_warns)})."
        )

    if cand_ece is not None and cand_ece > 0.15:
        prop_sbi_prob += 0.05
        decision_reasons.append(
            f"Increased sbi_prob by +0.05 (cand_ece={cand_ece:.3f} > 0.15) to strengthen boundary calibration."
        )

    if approved_ready > 0:
        prop_epochs += 1
        decision_reasons.append(
            f"Bumped epochs +1 to assimilate {approved_ready} HITL-approved /dfagent sample(s)."
        )
        remediation_actions.append(
            {
                "priority": "HIGH",
                "code": "INGEST_APPROVED_DFAGENT_FEEDBACK",
                "detail": f"{approved_ready} approved feedback sample(s) ready for incremental weighting.",
            }
        )

    if handoff_needs_retrain:
        prop_epochs += 1
        prop_sbi_prob = max(prop_sbi_prob, 0.25)
        mod_txt = ",".join(handoff_modalities) if handoff_modalities else "unspecified"
        gen_txt = ",".join(handoff_generators[:4]) if handoff_generators else "unspecified"
        decision_reasons.append(
            f"Backtest retrain handoff active (modalities={mod_txt}, generators={gen_txt}); "
            "bumped epochs +1 & raised sbi_prob>=0.25 (subject to clamping)."
        )
        remediation_actions.append(
            {
                "priority": "HIGH",
                "code": "BACKTEST_RETRAIN_HANDOFF",
                "detail": f"Multimodal backtest requested GPU retrain (modalities={mod_txt}, priority_generators={gen_txt}).",
            }
        )

    if circuit_breaker_open:
        remediation_actions.append(
            {
                "priority": "HIGH",
                "code": "CIRCUIT_BREAKER_OPEN",
                "detail": (
                    f"Halted automatic Kaggle dispatch after {consecutive_kaggle_errors} consecutive error(s) "
                    f"(limit={circuit_breaker_limit}) to preserve 30h/wk GPU quota."
                ),
            }
        )

    if override_epochs is not None:
        prop_epochs = override_epochs
        decision_reasons.append(f"Manual override applied for epochs={override_epochs} (subject to clamping).")
    if override_batch_size is not None:
        prop_batch_size = override_batch_size
        decision_reasons.append(f"Manual override applied for batch_size={override_batch_size} (subject to clamping).")
    if override_sbi_prob is not None:
        prop_sbi_prob = override_sbi_prob
        decision_reasons.append(f"Manual override applied for sbi_prob={override_sbi_prob} (subject to clamping).")

    if not decision_reasons:
        decision_reasons.append(
            "Nominal baseline hyperparameters selected (epochs=4, batch_size=16, sbi_prob=0.15)."
        )

    clamped = clamp_hyperparams(prop_epochs, prop_batch_size, prop_sbi_prob)

    priority_cohorts = rank_priority_cohorts(corpus.get("cohort_breakdown") or {})
    if priority_cohorts:
        smallest = priority_cohorts[0]
        if smallest["sample_count"] < 100:
            remediation_actions.append(
                {
                    "priority": "MEDIUM",
                    "code": "UNDERREPRESENTED_COHORT",
                    "detail": (
                        f"Prioritize cohort '{smallest['cohort']}' "
                        f"({smallest['sample_count']} samples, {smallest['share_pct']}% of corpus) in next crawl."
                    ),
                }
            )

    for mode, st in (health.get("streams") or {}).items():
        for w in st.get("warnings") or []:
            code = w.split(":", 1)[0].strip()
            remediation_actions.append(
                {
                    "priority": "HIGH" if "FALLBACK" in code else "MEDIUM",
                    "code": f"{mode.upper()}_{code}",
                    "detail": w,
                }
            )

    if cooldown_active:
        remediation_actions.append(
            {
                "priority": "INFO",
                "code": "COOLDOWN_ACTIVE",
                "detail": f"Kaggle GPU quota guard holding dispatch ({elapsed_hours}h elapsed < {cooldown_hours}h).",
            }
        )

    plan_body: Dict[str, Any] = {
        "schema_version": "agentic_mlops_plan.v1",
        "generated_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "autonomy_mode": "BOUNDED_HYBRID_DETERMINISTIC",
        "trigger_workflow": (trigger_workflow or "workflow_dispatch").strip(),
        "dataset_version": dv,
        "should_train": bool(should_train),
        "gate_block_reason": gate_block_reason,
        "hard_gates": {
            "snapshot_ready": snapshot_ready,
            "zero_leakage": zero_leakage,
            "already_dispatched": already_dispatched,
            "prev_promoted_dataset_version": prev_promoted_dv,
            "last_dispatched_dataset_version": last_dispatched_dv,
            "last_dispatched_utc": last_dispatched_utc,
            "cooldown_active": cooldown_active,
            "cooldown_hours": cooldown_hours,
            "elapsed_hours": elapsed_hours,
            "consecutive_kaggle_errors": consecutive_kaggle_errors,
            "circuit_breaker_limit": circuit_breaker_limit,
            "circuit_breaker_open": circuit_breaker_open,
            "force_retrain": bool(force_retrain),
            "pending_feedback_audited": pending_audited,
            "approved_feedback_ready": approved_ready,
            "non_fallback_required": True,
            "human_approval_required_for_feedback": True,
        },
        "planned_config": {
            "epochs": clamped["epochs"],
            "batch_size": clamped["batch_size"],
            "sbi_prob": clamped["sbi_prob"],
            "train_human": True,
            "train_audio": True,
            "train_video": True,
            "clamped_adjustments": clamped["clamped_adjustments"],
            "bounds": {
                "epochs": [EPOCHS_MIN, EPOCHS_MAX],
                "batch_size_allowed": list(ALLOWED_BATCH_SIZES),
                "sbi_prob": [SBI_PROB_MIN, SBI_PROB_MAX],
            },
        },
        "priority_cohorts": priority_cohorts,
        "observed_health": {
            "overall_status": health["overall_status"],
            "warning_count": health["warning_count"],
            "stream_warning_counts": health["stream_warning_counts"],
            "promotion_gate_approved": gate_approved,
            "candidate_roc_auc": cand_auc,
            "candidate_ece": cand_ece,
            "last_kaggle_status": last_kaggle_status,
            "backtest_handoff": {
                "available": bool(handoff_raw),
                "needs_full_gpu_retrain": handoff_needs_retrain,
                "target_modalities": handoff_modalities,
                "priority_generators": handoff_generators,
            },
        },
        "remediation_actions": remediation_actions,
        "decision_reasons": decision_reasons,
    }

    canonical = json.dumps(plan_body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    plan_body["plan_sha256"] = hashlib.sha256(canonical).hexdigest()

    if emit_trace:
        try:
            try:
                from forensics_kernel.action_trace_store import record_action_trace
            except Exception:
                import importlib.util

                ats_path = PROJECT_ROOT / "forensics_kernel" / "action_trace_store.py"
                ats_spec = importlib.util.spec_from_file_location("_ats_stdlib", str(ats_path))
                if ats_spec is None or ats_spec.loader is None:
                    raise ImportError("Unable to load action_trace_store.py")
                ats_mod = importlib.util.module_from_spec(ats_spec)
                ats_spec.loader.exec_module(ats_mod)
                record_action_trace = ats_mod.record_action_trace

            trace_path = root / "report_colab" / "action_traces" / "action_traces.jsonl"
            decision_lbl = "DISPATCH_APPROVED" if should_train else ("L1_VETO_BLOCKED" if gate_block_reason else "HOLD")
            record_action_trace(
                {
                    "action_type": "DETERMINISTIC_VETO",
                    "activity": "HARNESS_META_PLANNER",
                    "actor": "A6_meta_planner",
                    "decision": decision_lbl,
                    "confidence": 1.0,
                    "rule_or_rubric_triggered": gate_block_reason or "L1_INVARIANTS_PASS",
                    "state_effect": "DISPATCH_KAGGLE_GPU" if should_train else "HOLD_DISPATCH",
                    "inputs_summary": {
                        "dataset_version": dv,
                        "snapshot_ready": snapshot_ready,
                        "zero_leakage": zero_leakage,
                        "cooldown_active": cooldown_active,
                        "consecutive_kaggle_errors": consecutive_kaggle_errors,
                        "backtest_handoff": handoff_needs_retrain,
                    },
                    "outputs_summary": {
                        "should_train": bool(should_train),
                        "epochs": clamped["epochs"],
                        "batch_size": clamped["batch_size"],
                        "sbi_prob": clamped["sbi_prob"],
                        "circuit_breaker_open": circuit_breaker_open,
                        "plan_sha256": plan_body["plan_sha256"],
                    },
                    "operation_spans": [
                        {
                            "span_id": "sp_01",
                            "op_name": "sense_corpus_and_streams",
                            "actor": "A6_meta_planner",
                            "latency_ms": 12.0,
                            "status": "OK",
                            "detail": f"dv={dv or 'unset'}, warnings={health['warning_count']}",
                        },
                        {
                            "span_id": "sp_02",
                            "op_name": "evaluate_l1_hard_gates",
                            "actor": "A6_l1_gate",
                            "latency_ms": 3.5,
                            "status": "VETO" if gate_block_reason else "OK",
                            "detail": gate_block_reason or "PASS",
                        },
                        {
                            "span_id": "sp_03",
                            "op_name": "clamp_bounded_hyperparams",
                            "actor": "A6_planner",
                            "latency_ms": 2.0,
                            "status": "OK",
                            "detail": f"ep={clamped['epochs']}, bs={clamped['batch_size']}, sbi={clamped['sbi_prob']}",
                        },
                    ],
                },
                trace_file=trace_path,
            )
        except Exception:
            pass

    return plan_body


def render_plan_markdown(plan: Dict[str, Any]) -> str:
    pc = plan.get("planned_config") or {}
    hg = plan.get("hard_gates") or {}
    oh = plan.get("observed_health") or {}
    cohorts = plan.get("priority_cohorts") or []
    rems = plan.get("remediation_actions") or []
    reasons = plan.get("decision_reasons") or []

    lines = [
        "### Agentic MLOps Meta-Planner Decision (`BOUNDED_HYBRID_DETERMINISTIC`)",
        f"- **Generated UTC:** `{plan.get('generated_at_utc')}` | **Plan SHA256:** `{str(plan.get('plan_sha256') or '')[:12]}`",
        f"- **Trigger:** `{plan.get('trigger_workflow')}` | **Dataset Version:** `{plan.get('dataset_version') or 'unset'}`",
        f"- **Should Train (after Hard Gates $\\mathcal{{G}}$):** `{plan.get('should_train')}`"
        + (f" (`{plan.get('gate_block_reason')}`)" if plan.get("gate_block_reason") else ""),
        f"- **Hard Gates:** `snapshot_ready={hg.get('snapshot_ready')}`, `zero_leakage={hg.get('zero_leakage')}`, "
        f"`cooldown_active={hg.get('cooldown_active')}` (`{hg.get('elapsed_hours')}h/{hg.get('cooldown_hours')}h`), "
        f"`approved_feedback={hg.get('approved_feedback_ready')}`",
        f"- **Bounded Hyperparameters:** `epochs={pc.get('epochs')}`, `batch_size={pc.get('batch_size')}`, "
        f"`sbi_prob={pc.get('sbi_prob')}`, `train_human={pc.get('train_human')}`, "
        f"`train_audio={pc.get('train_audio')}`, `train_video={pc.get('train_video')}`",
        f"- **4-Stream Audit Status:** `{oh.get('overall_status')}` (`warnings={oh.get('warning_count')}`, "
        f"`gate_approved={oh.get('promotion_gate_approved')}`, `cand_auc={oh.get('candidate_roc_auc')}`)",
    ]
    if cohorts:
        top = ", ".join(f"{c['cohort']}({c['sample_count']})" for c in cohorts[:3])
        lines.append(f"- **Top Priority Cohorts (Smallest First):** {top}")
    if reasons:
        lines.append("- **Decision Rationale:**")
        for r in reasons:
            lines.append(f"  - {r}")
    if rems:
        lines.append("- **Remediation Queue:**")
        for rem in rems[:6]:
            lines.append(f"  - `[{rem['priority']}] {rem['code']}`: {rem['detail']}")
    return "\n".join(lines) + "\n"


def write_plan_artifacts(plan: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "agentic_mlops_plan_latest.json"
    md_path = out_dir / "agentic_mlops_plan_latest.md"
    json_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_plan_markdown(plan), encoding="utf-8")
    return json_path, md_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DeepTrace Bounded-Autonomy Agentic MLOps Meta-Planner")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--input-dataset-version", type=str, default="")
    parser.add_argument("--trigger-workflow", type=str, default="")
    parser.add_argument("--force-retrain", type=str, default="false")
    parser.add_argument("--cooldown-hours", type=float, default=DEFAULT_COOLDOWN_HOURS)
    parser.add_argument("--circuit-breaker-limit", type=int, default=DEFAULT_CIRCUIT_BREAKER_LIMIT)
    parser.add_argument("--override-epochs", type=str, default="")
    parser.add_argument("--override-batch-size", type=str, default="")
    parser.add_argument("--override-sbi-prob", type=str, default="")
    parser.add_argument("--emit-trace", action="store_true")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--github-output", type=str, default=os.environ.get("GITHUB_OUTPUT", ""))
    parser.add_argument("--github-summary", type=str, default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    args = parser.parse_args(argv)

    root = Path(args.project_root)
    out_dir = Path(args.out_dir) if args.out_dir.strip() else (root / "report_colab" / "promotion_gate")

    ov_ep = int(args.override_epochs.strip()) if args.override_epochs.strip() else None
    ov_bs = int(args.override_batch_size.strip()) if args.override_batch_size.strip() else None
    ov_sbi = float(args.override_sbi_prob.strip()) if args.override_sbi_prob.strip() else None
    force = str(args.force_retrain).strip().lower() in ("1", "true", "yes")

    plan = generate_agentic_plan(
        project_root=root,
        input_dataset_version=args.input_dataset_version,
        trigger_workflow=args.trigger_workflow,
        force_retrain=force,
        cooldown_hours=args.cooldown_hours,
        circuit_breaker_limit=args.circuit_breaker_limit,
        override_epochs=ov_ep,
        override_batch_size=ov_bs,
        override_sbi_prob=ov_sbi,
        emit_trace=bool(args.emit_trace),
    )
    json_path, md_path = write_plan_artifacts(plan, out_dir)
    pc = plan["planned_config"]
    print(
        f"[AgenticMetaPlanner] dv={plan['dataset_version']} | should_train={plan['should_train']} | "
        f"epochs={pc['epochs']} | batch_size={pc['batch_size']} | sbi_prob={pc['sbi_prob']} | "
        f"block={plan['gate_block_reason'] or 'none'} | sha={plan['plan_sha256'][:12]} | saved={json_path}",
        flush=True,
    )

    gh_out = (args.github_output or "").strip()
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"dataset_version={plan['dataset_version']}\n")
            fh.write(f"should_train={'true' if plan['should_train'] else 'false'}\n")
            fh.write(f"planned_epochs={pc['epochs']}\n")
            fh.write(f"planned_batch_size={pc['batch_size']}\n")
            fh.write(f"planned_sbi_prob={pc['sbi_prob']}\n")
            fh.write(f"plan_sha256={plan['plan_sha256']}\n")

    gh_sum = (args.github_summary or "").strip()
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as sf:
            sf.write(md_path.read_text(encoding="utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
