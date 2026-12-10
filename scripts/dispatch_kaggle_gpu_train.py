# -*- coding: utf-8 -*-
"""
Pure-Stdlib Kaggle GPU Autostart Dispatcher (`kaggle kernels push`).

Stages a private GPU-enabled Kaggle script kernel bundle containing
`kernel-metadata.json` and `kaggle_training/kaggle_gpu_trainer.py` (with only
non-secret `DEFAULT_RUN_CONFIG` parameters injected), then pushes it to Kaggle's
free 30h/week GPU queue. Secrets stay safely inside Kaggle User Secrets.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER_TEMPLATE = PROJECT_ROOT / "kaggle_training" / "kaggle_gpu_trainer.py"

_CONFIG_BLOCK_RE = re.compile(
    r"# __KAGGLE_RUN_CONFIG_START__.*?# __KAGGLE_RUN_CONFIG_END__",
    flags=re.DOTALL,
)


def resolve_kaggle_identity(explicit_user: Optional[str] = None) -> Tuple[str, str]:
    """Read Kaggle username & key from args, env vars, or `~/.kaggle/kaggle.json` without logging secrets."""
    user = (explicit_user or os.environ.get("KAGGLE_USERNAME") or "").strip()
    key = (os.environ.get("KAGGLE_KEY") or "").strip()

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if (not user or not key) and kaggle_json.is_file():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            user = user or str(data.get("username") or "").strip()
            key = key or str(data.get("key") or "").strip()
        except Exception:
            pass
    return user, key


def stage_kaggle_bundle(
    dest_dir: Path,
    *,
    kaggle_username: str,
    kernel_slug: str = "deeptrace-gpu-autotrainer",
    title: str = "DeepTrace GPU AutoTrainer",
    run_config: Optional[Dict[str, Any]] = None,
    template_path: Path = TRAINER_TEMPLATE,
) -> Tuple[Path, Path]:
    """Create `kernel-metadata.json` and configured `kaggle_gpu_trainer.py` in `dest_dir`."""
    clean_slug = re.sub(r"[^a-z0-9-]+", "-", kernel_slug.strip().lower()).strip("-") or "deeptrace-gpu-autotrainer"
    clean_user = kaggle_username.strip()
    if not clean_user:
        raise ValueError("Missing Kaggle username (set KAGGLE_USERNAME or pass --username).")
    if not template_path.exists():
        raise FileNotFoundError(f"Kaggle trainer template missing: {template_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": f"{clean_user}/{clean_slug}",
        "title": title,
        "code_file": "kaggle_gpu_trainer.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = dest_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Strip any accidental secret keys before embedding non-secret run config
    safe_cfg = {
        "dataset_version": str((run_config or {}).get("dataset_version") or ""),
        "epochs": int((run_config or {}).get("epochs", 4)),
        "batch_size": int((run_config or {}).get("batch_size", 16)),
        "min_auc": float((run_config or {}).get("min_auc", 0.70)),
        "max_ece": float((run_config or {}).get("max_ece", 0.15)),
        "promote_production": bool((run_config or {}).get("promote_production", True)),
        "train_human": bool((run_config or {}).get("train_human", True)),
        "train_audio": bool((run_config or {}).get("train_audio", False)),
        "callback_url": str((run_config or {}).get("callback_url") or "https://deeptrace.io.vn"),
    }
    src = template_path.read_text(encoding="utf-8")
    if not _CONFIG_BLOCK_RE.search(src):
        raise ValueError("Template missing __KAGGLE_RUN_CONFIG_START__/__KAGGLE_RUN_CONFIG_END__ markers.")

    replacement = (
        "# __KAGGLE_RUN_CONFIG_START__\n"
        f"DEFAULT_RUN_CONFIG: Dict[str, Any] = {json.dumps(safe_cfg, indent=4)}\n"
        "# __KAGGLE_RUN_CONFIG_END__"
    )
    rendered = _CONFIG_BLOCK_RE.sub(lambda _m: replacement, src, count=1)
    script_path = dest_dir / "kaggle_gpu_trainer.py"
    script_path.write_text(rendered, encoding="utf-8")
    return meta_path, script_path


def _poll_kernel_status(kernel_ref: str, timeout_sec: int = 3600, poll_interval_sec: int = 30) -> str:
    deadline = time.monotonic() + timeout_sec
    last_status = "unknown"
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["kaggle", "kernels", "status", kernel_ref],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (res.stdout or "") + " " + (res.stderr or "")
        low = out.lower()
        print(f"[kaggle_dispatch] status({kernel_ref}): {out.strip()}", flush=True)
        if "complete" in low:
            return "complete"
        if "error" in low or "cancel" in low:
            last_status = out.strip() or "error"
            return last_status
        last_status = out.strip() or "running"
        time.sleep(poll_interval_sec)
    return f"timeout ({last_status})"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dispatch DeepTrace GPU training kernel to Kaggle API")
    parser.add_argument("--username", type=str, default=None, help="Kaggle username override")
    parser.add_argument("--slug", type=str, default=os.environ.get("KAGGLE_KERNEL_SLUG") or "deeptrace-gpu-autotrainer")
    parser.add_argument("--title", type=str, default="DeepTrace GPU AutoTrainer")
    parser.add_argument("--dataset-version", type=str, default="")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-auc", type=float, default=0.70)
    parser.add_argument("--max-ece", type=float, default=0.15)
    parser.add_argument("--promote-production", type=str, default="true")
    parser.add_argument("--train-human", action="store_true", default=True)
    parser.add_argument("--no-human", action="store_true")
    parser.add_argument("--train-audio", action="store_true", default=False)
    parser.add_argument("--callback-url", type=str, default="https://deeptrace.io.vn")
    parser.add_argument("--dry-run-dir", type=str, default=None, help="Stage bundle into directory without pushing")
    parser.add_argument("--wait", action="store_true", help="Wait for Kaggle GPU execution to complete")
    parser.add_argument("--wait-timeout-sec", type=int, default=3600)
    args = parser.parse_args(argv)

    run_config = {
        "dataset_version": args.dataset_version.strip(),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "min_auc": args.min_auc,
        "max_ece": args.max_ece,
        "promote_production": str(args.promote_production).strip().lower() not in ("0", "false", "no"),
        "train_human": bool(args.train_human and not args.no_human),
        "train_audio": bool(args.train_audio),
        "callback_url": args.callback_url.strip(),
    }

    user, key = resolve_kaggle_identity(args.username)
    if args.dry_run_dir:
        target_dir = Path(args.dry_run_dir)
        meta_p, script_p = stage_kaggle_bundle(
            target_dir,
            kaggle_username=user or "dryrun_user",
            kernel_slug=args.slug,
            title=args.title,
            run_config=run_config,
        )
        print(f"[kaggle_dispatch] Dry-run staged: {meta_p} and {script_p}")
        return 0

    if not user or not key:
        print(
            "[kaggle_dispatch] ERROR: KAGGLE_USERNAME and KAGGLE_KEY are required for live push. "
            "See kaggle_training/README.md for GitHub Secrets & Kaggle User Secrets setup."
        )
        return 1

    os.environ["KAGGLE_USERNAME"] = user
    os.environ["KAGGLE_KEY"] = key

    with tempfile.TemporaryDirectory(prefix="kaggle_push_") as td:
        td_path = Path(td)
        meta_p, _ = stage_kaggle_bundle(
            td_path,
            kaggle_username=user,
            kernel_slug=args.slug,
            title=args.title,
            run_config=run_config,
        )
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        kernel_ref = meta["id"]
        print(f"[kaggle_dispatch] Pushing GPU kernel '{kernel_ref}' to Kaggle...")
        push_res = subprocess.run(["kaggle", "kernels", "push", "-p", str(td_path)], check=False)
        if push_res.returncode != 0:
            return int(push_res.returncode)
        print(f"[kaggle_dispatch] Kernel queued! Monitor live GPU logs at: https://www.kaggle.com/code/{kernel_ref}")

        if args.wait:
            final_st = _poll_kernel_status(kernel_ref, timeout_sec=args.wait_timeout_sec)
            if final_st != "complete":
                print(f"[kaggle_dispatch] Kernel did not finish cleanly: {final_st}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
