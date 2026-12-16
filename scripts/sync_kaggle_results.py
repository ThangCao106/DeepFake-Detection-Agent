# -*- coding: utf-8 -*-
"""
Kaggle GPU Result Collector & Post-Rollout Production Audit.

Polls the configured Kaggle kernel (`kaggle kernels status` + `kaggle kernels output`),
syncs `general_promotion_gate_latest.json` (only if valid & newer than existing) and
`kaggle_run_summary_latest.json` back into `report_colab/promotion_gate/`, and probes
`https://deeptrace.io.vn/api/colab/release-status` to close the Kaggle -> Git -> Server loop.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_GATE_DIR = PROJECT_ROOT / "report_colab" / "promotion_gate"
DEFAULT_PRODUCTION_URL = "https://deeptrace.io.vn/api/colab/release-status"


def _read_json_if_valid(path: Path) -> Dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _find_first_file(root: Path, filename: str) -> Optional[Path]:
    direct = root / filename
    if direct.is_file():
        return direct
    for cand in sorted(root.rglob(filename)):
        if cand.is_file():
            return cand
    return None


def _collect_error_log_tail(download_dir: Path, max_lines: int = 60) -> str:
    """Extract tail diagnostics from Kaggle traceback/log files even after partial downloads."""
    tb_file = _find_first_file(download_dir, "kaggle_error_traceback.log")
    candidates: List[Path] = [tb_file] if tb_file is not None else []
    if not candidates:
        candidates = sorted(p for p in download_dir.rglob("*.log") if p.is_file())
    for log_path in candidates:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines:
                return "\n".join(lines[-max_lines:])
        except Exception:
            continue
    return ""


def _probe_production_release(production_url: str, timeout_sec: float = 10.0) -> Dict[str, Any]:
    url = (production_url or "").strip()
    if not url:
        return {"checked": False}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DeepTrace-Kaggle-Sync/1.0"})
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


def sync_kaggle_outputs_from_dir(
    download_dir: Path,
    gate_dir: Path = DEFAULT_GATE_DIR,
    kernel_ref: str = "",
    kaggle_status: str = "",
    production_url: str = DEFAULT_PRODUCTION_URL,
    download_timed_out: bool = False,
) -> Dict[str, Any]:
    """Merge downloaded Kaggle kernel artifacts into `gate_dir` without regressing newer local gates."""
    gate_dir.mkdir(parents=True, exist_ok=True)
    summary_file_dl = _find_first_file(download_dir, "kaggle_run_summary.json")
    gate_file_dl = _find_first_file(download_dir, "general_promotion_gate_latest.json")
    remote_summary = _read_json_if_valid(summary_file_dl) if summary_file_dl else {}
    remote_gate = _read_json_if_valid(gate_file_dl) if gate_file_dl else {}

    local_gate_path = gate_dir / "general_promotion_gate_latest.json"
    local_gate = _read_json_if_valid(local_gate_path)
    gate_updated = False

    if remote_gate and (remote_gate.get("dataset_version") or remote_gate.get("candidate")):
        remote_ts = str(remote_gate.get("generated_at_utc") or "")
        local_ts = str(local_gate.get("generated_at_utc") or "")
        if (not local_gate) or (remote_ts and remote_ts >= local_ts):
            local_gate_path.write_text(json.dumps(remote_gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            gate_updated = True

    status_failed = ("error" in kaggle_status.lower()) or ("cancel" in kaggle_status.lower())
    error_tail = _collect_error_log_tail(download_dir) if (status_failed or download_timed_out) else ""
    if error_tail:
        print(f"[Kaggle Sync] Remote log tail:\n{error_tail}", flush=True)

    prod_info = _probe_production_release(production_url)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_payload = {
        "synced_at_utc": now_utc,
        "kernel_ref": kernel_ref,
        "kaggle_status": kaggle_status,
        "download_timed_out": bool(download_timed_out),
        "error_tail": error_tail[:3000] if error_tail else "",
        "summary": remote_summary,
        "gate_updated": gate_updated,
        "production_release": prod_info,
    }
    latest_summary_path = gate_dir / "kaggle_run_summary_latest.json"
    latest_summary_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    warnings: List[str] = []
    if status_failed:
        warnings.append(f"Kaggle kernel status reported '{kaggle_status}'.")
    if download_timed_out:
        warnings.append(
            "kaggle kernels output timed out (often caused by large/stale files in /kaggle/working); recorded partial diagnostics."
        )
    if remote_summary.get("promotion_approved") is True and prod_info.get("checked") and not prod_info.get("active_model_sha256"):
        warnings.append("Kaggle promotion was approved, but production release-status still reports empty active_model_sha256.")

    for w in warnings:
        print(f"::warning::[Kaggle Sync] {w}", flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as sf:
            sf.write("### Kaggle GPU Result Sync & Post-Rollout Audit\n")
            sf.write(f"- **Kernel:** `{kernel_ref or 'unknown'}` | **Status:** `{kaggle_status or 'unknown'}` | **Download Timed Out:** `{download_timed_out}`\n")
            sf.write(f"- **Dataset Version:** `{remote_summary.get('dataset_version') or 'none'}` | **Promotion Approved:** `{remote_summary.get('promotion_approved')}`\n")
            sf.write(f"- **HF Uploaded:** `{remote_summary.get('hf_uploaded')}` (rev=`{remote_summary.get('hf_revision') or 'none'}`) | **Callback OK:** `{remote_summary.get('callback_ok')}`\n")
            sf.write(f"- **Gate Updated in Git:** `{gate_updated}` | **Live Prod SHA256:** `{prod_info.get('active_model_sha256') or 'unset'}`\n")
            for w in warnings:
                sf.write(f"- **Warning:** `{w}`\n")
            if error_tail:
                sf.write("\n<details><summary>Remote Kaggle Error Tail</summary>\n\n```text\n")
                sf.write(error_tail[:3000] + "\n```\n</details>\n")

    return out_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect Kaggle GPU outputs and audit production rollout")
    parser.add_argument("--username", type=str, default=None)
    parser.add_argument("--slug", type=str, default=os.environ.get("KAGGLE_KERNEL_SLUG") or "deeptrace-gpu-autotrainer")
    parser.add_argument("--gate-dir", type=str, default=str(DEFAULT_GATE_DIR))
    parser.add_argument("--production-url", type=str, default=DEFAULT_PRODUCTION_URL)
    parser.add_argument("--download-timeout", type=int, default=120)
    args = parser.parse_args(argv)

    from scripts.dispatch_kaggle_gpu_train import _discover_username_via_cli, resolve_kaggle_auth

    user, api_token, legacy_key = resolve_kaggle_auth(args.username)
    if not (api_token or legacy_key):
        print("::warning::[Kaggle Sync] Missing KAGGLE_API_TOKEN / KAGGLE_KEY; skipping remote output sync.")
        return 0

    cli_env = dict(os.environ)
    if api_token:
        cli_env["KAGGLE_API_TOKEN"] = api_token
        cli_env.pop("KAGGLE_KEY", None)
    else:
        cli_env["KAGGLE_KEY"] = legacy_key

    if not user and api_token:
        user = _discover_username_via_cli(cli_env)
    if not user:
        print("::warning::[Kaggle Sync] Missing KAGGLE_USERNAME; skipping remote output sync.")
        return 0
    cli_env["KAGGLE_USERNAME"] = user

    kernel_ref = f"{user}/{args.slug.strip().lower()}"
    st_res = subprocess.run(["kaggle", "kernels", "status", kernel_ref], env=cli_env, capture_output=True, text=True, check=False, timeout=30)
    kaggle_status = ((st_res.stdout or "") + " " + (st_res.stderr or "")).strip() or f"rc={st_res.returncode}"
    print(f"[Kaggle Sync] Status({kernel_ref}): {kaggle_status}", flush=True)

    with tempfile.TemporaryDirectory(prefix="kaggle_sync_out_") as td:
        dl_dir = Path(td)
        download_timed_out = False
        try:
            subprocess.run(
                ["kaggle", "kernels", "output", kernel_ref, "-p", str(dl_dir)],
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=max(10, int(args.download_timeout)),
            )
        except subprocess.TimeoutExpired:
            download_timed_out = True
            print(f"::warning::[Kaggle Sync] kaggle kernels output timed out after {args.download_timeout}s; proceeding with partial files.", flush=True)

        sync_kaggle_outputs_from_dir(
            download_dir=dl_dir,
            gate_dir=Path(args.gate_dir),
            kernel_ref=kernel_ref,
            kaggle_status=kaggle_status,
            production_url=args.production_url,
            download_timed_out=download_timed_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
