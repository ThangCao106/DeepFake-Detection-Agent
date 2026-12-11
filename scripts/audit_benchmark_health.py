# -*- coding: utf-8 -*-
"""
Anti-Greenwashing MLOps Benchmark Health & Production Release Auditor.

Inspects General, Human, Audio, or Short-Video benchmark output JSONs and emits
explicit GitHub Actions warnings (`::warning::`) + Markdown Step Summaries when:
  - `using_custom_weights` is False (`FALLBACK_MODEL_IN_USE`),
  - General evaluation has `roc_auc <= 0` or zero evaluated fake samples (`ZERO_AUC_OR_MISSING_FAKES`),
  - Audio/Video runs only evaluated synthetic smoke samples (`SYNTHETIC_SMOKE_ONLY`),
and optionally queries the live production release-status endpoint.
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRODUCTION_URL = "https://deeptrace.io.vn/api/colab/release-status"


def resolve_default_report_path(mode: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve the default benchmark JSON path for a given evaluation stream."""
    if mode == "general":
        return project_root / "custom_vit_model" / "benchmark_results.json"
    prefix_map = {
        "human": "benchmark_human_*.json",
        "audio": "audio_benchmark_*.json",
        "short_video": "short_video_benchmark_*.json",
    }
    pattern = prefix_map[mode]
    matches = sorted((project_root / "report_colab" / "daily_benchmark").glob(pattern))
    if not matches:
        return project_root / "report_colab" / "daily_benchmark" / pattern.replace("*", "latest")
    return matches[-1]


def fetch_production_release_status(production_url: str, timeout_sec: float = 8.0) -> Dict[str, Any]:
    """Query production `/api/colab/release-status` safely (non-fatal on network timeout)."""
    url = (production_url or "").strip()
    if not url:
        return {"checked": False}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DeepTrace-MLOps-Audit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "checked": True,
            "http_status": int(getattr(resp, "status", 200)),
            "active_model_sha256": str(data.get("active_model_sha256") or ""),
            "rollback_available": bool(data.get("rollback_available", False)),
            "status": str(data.get("status") or ""),
        }
    except Exception as exc:
        return {"checked": True, "error": str(exc)}


def audit_report(
    mode: str,
    report_path: Optional[Path] = None,
    production_url: str = DEFAULT_PRODUCTION_URL,
) -> Dict[str, Any]:
    """Audit a benchmark JSON report for fallback/synthetic greenwashing & probe production status."""
    path = Path(report_path) if report_path else resolve_default_report_path(mode)
    warnings: List[str] = []

    if not path.is_file():
        warnings.append(f"MISSING_BENCHMARK_REPORT: {path}")
        return {
            "mode": mode,
            "report_path": str(path),
            "exists": False,
            "warnings": warnings,
            "production": fetch_production_release_status(production_url),
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    using_custom = data.get("using_custom_weights")
    human_eval = data.get("human_image_evaluation") if isinstance(data.get("human_image_evaluation"), dict) else {}
    using_human = human_eval.get("using_human_weights")
    loaded_model_id = str(data.get("loaded_model_id") or "")
    data_provenance = str(data.get("data_provenance") or "")
    cm = data.get("confusion_matrix") if isinstance(data.get("confusion_matrix"), dict) else {}
    overall = data.get("overall_metrics") if isinstance(data.get("overall_metrics"), dict) else {}

    roc_auc_raw = data.get("roc_auc")
    if roc_auc_raw is None:
        roc_auc_raw = overall.get("roc_auc")
    roc_auc = float(roc_auc_raw) if roc_auc_raw is not None else 0.0

    tp = int(cm.get("tp", overall.get("tp", 0)) or 0)
    fn = int(cm.get("fn", overall.get("fn", 0)) or 0)
    total = int(data.get("total", overall.get("sample_count", 0)) or 0)
    manifest_eval = data.get("manifest_and_cache_evaluated")
    if manifest_eval is None:
        manifest_eval = data.get("manifest_clips_evaluated")

    if mode in ("general", "human", "short_video") and using_custom is False:
        warnings.append(
            f"FALLBACK_MODEL_IN_USE: '{loaded_model_id or 'unknown'}' (HF custom weights unavailable or failed hydration)"
        )
    if mode == "human" and using_human is False and "FALLBACK_MODEL_IN_USE" not in " ".join(warnings):
        warnings.append("FALLBACK_HUMAN_HEAD: using_human_weights=false")

    if mode == "general" and (roc_auc <= 0.0 or (tp + fn) == 0):
        warnings.append(
            f"ZERO_AUC_OR_MISSING_FAKES: roc_auc={roc_auc}, total={total}, tp+fn={tp + fn} "
            "(likely missing HF corpus media snapshot)"
        )

    if mode in ("audio", "short_video") and (
        data_provenance == "SYNTHETIC_SMOKE_TEST" or (manifest_eval is not None and int(manifest_eval) == 0)
    ):
        warnings.append(
            f"SYNTHETIC_SMOKE_ONLY: data_provenance={data_provenance or 'unknown'}, "
            f"manifest_evaluated={manifest_eval}"
        )

    return {
        "mode": mode,
        "report_path": str(path),
        "exists": True,
        "using_custom_weights": using_custom,
        "using_human_weights": using_human,
        "loaded_model_id": loaded_model_id,
        "data_provenance": data_provenance,
        "roc_auc": roc_auc,
        "total": total,
        "fake_positives_total": tp + fn,
        "manifest_evaluated": manifest_eval,
        "warnings": warnings,
        "production": fetch_production_release_status(production_url),
    }


def _emit_outputs(result: Dict[str, Any]) -> None:
    warnings = result.get("warnings") or []
    prod = result.get("production") or {}
    print(
        f"[MLOps Health] mode={result['mode']} | using_custom={result.get('using_custom_weights')} | "
        f"provenance={result.get('data_provenance') or 'n/a'} | roc_auc={result.get('roc_auc')} | "
        f"warnings={len(warnings)} | prod_sha={prod.get('active_model_sha256') or 'empty'}",
        flush=True,
    )
    for w in warnings:
        print(f"::warning::[MLOps Health] ({result['mode']}) {w}", flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        status_icon = "PASS (Custom Weights + Real Corpus)" if not warnings else f"DEGRADED ({len(warnings)} warning(s))"
        with open(summary_file, "a", encoding="utf-8") as sf:
            sf.write(f"### MLOps Health Audit (`{result['mode']}`): {status_icon}\n")
            sf.write(f"- **Loaded Model:** `{result.get('loaded_model_id') or 'n/a'}` (`using_custom_weights={result.get('using_custom_weights')}`)\n")
            sf.write(f"- **Provenance / Samples:** `{result.get('data_provenance') or 'n/a'}` (`total={result.get('total')}`, `roc_auc={result.get('roc_auc')}`)\n")
            if prod.get("checked"):
                sf.write(
                    f"- **Live Production (`deeptrace.io.vn`):** `active_model_sha256={prod.get('active_model_sha256') or 'unset'}`, "
                    f"`rollback_available={prod.get('rollback_available')}`\n"
                )
            for w in warnings:
                sf.write(f"- **Warning:** `{w}`\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Anti-Greenwashing MLOps Benchmark Health Auditor")
    parser.add_argument("--mode", required=True, choices=["general", "human", "audio", "short_video"])
    parser.add_argument("--report-path", type=str, default=None)
    parser.add_argument("--production-url", type=str, default=DEFAULT_PRODUCTION_URL)
    parser.add_argument("--strict-non-fallback", action="store_true")
    args = parser.parse_args(argv)

    result = audit_report(
        mode=args.mode,
        report_path=Path(args.report_path) if args.report_path else None,
        production_url=args.production_url,
    )
    _emit_outputs(result)
    if args.strict_non_fallback and result.get("warnings"):
        print("[MLOps Health] ERROR: --strict-non-fallback enabled and health warnings were detected.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
