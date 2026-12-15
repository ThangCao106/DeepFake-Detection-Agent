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


def resolve_kaggle_auth(explicit_user: Optional[str] = None) -> Tuple[str, str, str]:
    """Read `(username, api_token, legacy_key)` from args, env vars, or `~/.kaggle/*` without logging secrets."""
    user = (explicit_user or os.environ.get("KAGGLE_USERNAME") or "").strip()
    api_token = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    legacy_key = (os.environ.get("KAGGLE_KEY") or "").strip()

    access_token_file = Path.home() / ".kaggle" / "access_token"
    if not api_token and access_token_file.is_file():
        try:
            api_token = access_token_file.read_text(encoding="utf-8").strip()
        except Exception:
            pass

    if legacy_key.startswith("KGAT_") and not api_token:
        api_token = legacy_key
        legacy_key = ""

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if (not user or (not api_token and not legacy_key)) and kaggle_json.is_file():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            user = user or str(data.get("username") or "").strip()
            json_key = str(data.get("key") or "").strip()
            if json_key.startswith("KGAT_") and not api_token:
                api_token = json_key
            elif not api_token and not legacy_key:
                legacy_key = json_key
        except Exception:
            pass
    return user, api_token, legacy_key


def resolve_kaggle_identity(explicit_user: Optional[str] = None) -> Tuple[str, str]:
    """Backward-compatible wrapper returning `(username, api_token_or_legacy_key)`."""
    user, api_token, legacy_key = resolve_kaggle_auth(explicit_user)
    return user, (api_token or legacy_key)


def _format_python_dict_literal(cfg: Dict[str, Any]) -> str:
    """Format a flat config dict as valid Python source (`True`/`False`/`None`, not JSON `true`/`false`)."""
    lines = ["{"]
    for k, v in cfg.items():
        if isinstance(v, bool):
            val_lit = "True" if v else "False"
        elif v is None:
            val_lit = "None"
        elif isinstance(v, (int, float)):
            val_lit = repr(v)
        else:
            val_lit = json.dumps(str(v), ensure_ascii=False)
        lines.append(f"    {json.dumps(str(k))}: {val_lit},")
    lines.append("}")
    return "\n".join(lines)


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
        "sbi_prob": round(max(0.0, min(0.5, float((run_config or {}).get("sbi_prob", 0.15)))), 3),
        "min_auc": float((run_config or {}).get("min_auc", 0.70)),
        "max_ece": float((run_config or {}).get("max_ece", 0.15)),
        "promote_production": bool((run_config or {}).get("promote_production", True)),
        "train_human": bool((run_config or {}).get("train_human", True)),
        "train_audio": bool((run_config or {}).get("train_audio", False)),
        "train_video": bool((run_config or {}).get("train_video", False)),
        "callback_url": str((run_config or {}).get("callback_url") or "https://deeptrace.io.vn"),
    }
    src = template_path.read_text(encoding="utf-8")
    if not _CONFIG_BLOCK_RE.search(src):
        raise ValueError("Template missing __KAGGLE_RUN_CONFIG_START__/__KAGGLE_RUN_CONFIG_END__ markers.")

    replacement = (
        "# __KAGGLE_RUN_CONFIG_START__\n"
        f"DEFAULT_RUN_CONFIG: Dict[str, Any] = {_format_python_dict_literal(safe_cfg)}\n"
        "# __KAGGLE_RUN_CONFIG_END__"
    )
    rendered = _CONFIG_BLOCK_RE.sub(lambda _m: replacement, src, count=1)
    script_path = dest_dir / "kaggle_gpu_trainer.py"
    script_path.write_text(rendered, encoding="utf-8")
    return meta_path, script_path


def _discover_username_via_cli(cli_env: Dict[str, str]) -> str:
    """Best-effort username lookup from existing user kernels/datasets when `KAGGLE_API_TOKEN` is set without `KAGGLE_USERNAME`."""
    import csv
    import io

    for subcmd in (["kaggle", "kernels", "list", "--mine", "--csv"], ["kaggle", "datasets", "list", "--mine", "--csv"]):
        try:
            res = subprocess.run(subcmd, env=cli_env, capture_output=True, text=True, check=False, timeout=20)
            if res.returncode != 0 or not res.stdout.strip():
                continue
            rows = list(csv.DictReader(io.StringIO(res.stdout)))
            for row in rows:
                ref = str(row.get("ref") or "").strip()
                if "/" in ref:
                    owner = ref.split("/", 1)[0].strip()
                    if owner:
                        return owner
        except Exception:
            continue
    return ""


def _poll_kernel_status(
    kernel_ref: str,
    timeout_sec: int = 3600,
    poll_interval_sec: int = 30,
    env: Optional[Dict[str, str]] = None,
) -> str:
    deadline = time.monotonic() + timeout_sec
    last_status = "unknown"
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["kaggle", "kernels", "status", kernel_ref],
            env=env,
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


def _dump_kaggle_kernel_output(
    kernel_ref: str,
    cli_env: Optional[Dict[str, str]] = None,
    max_lines: int = 120,
) -> None:
    """Fetch remote Kaggle kernel output/log files and print tail diagnostics into CI logs."""
    try:
        with tempfile.TemporaryDirectory(prefix="kaggle_out_") as td:
            out_dir = Path(td)
            res = subprocess.run(
                ["kaggle", "kernels", "output", kernel_ref, "-p", str(out_dir)],
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if (res.stdout or "").strip():
                print(f"[kaggle_output] cli stdout: {res.stdout.strip()}", flush=True)
            if (res.stderr or "").strip():
                print(f"[kaggle_output] cli stderr: {res.stderr.strip()}", flush=True)

            files = sorted(
                p for p in out_dir.rglob("*")
                if p.is_file() and (p.suffix.lower() in (".log", ".txt", ".json") or "log" in p.name.lower())
            )
            for fp in files:
                try:
                    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                except Exception:
                    continue
                tail = lines[-max_lines:]
                print(f"[kaggle_output] === {fp.relative_to(out_dir).as_posix()} (last {len(tail)}/{len(lines)} lines) ===", flush=True)
                for line in tail:
                    print(line, flush=True)
    except Exception as exc:
        print(f"[kaggle_output] Unable to fetch kernel logs: {exc}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dispatch DeepTrace GPU training kernel to Kaggle API")
    parser.add_argument("--username", type=str, default=None, help="Kaggle username override")
    parser.add_argument("--slug", type=str, default=os.environ.get("KAGGLE_KERNEL_SLUG") or "deeptrace-gpu-autotrainer")
    parser.add_argument("--title", type=str, default="DeepTrace GPU AutoTrainer")
    parser.add_argument("--dataset-version", type=str, default="")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sbi-prob", type=float, default=0.15)
    parser.add_argument("--min-auc", type=float, default=0.70)
    parser.add_argument("--max-ece", type=float, default=0.15)
    parser.add_argument("--promote-production", type=str, default="true")
    parser.add_argument("--train-human", action="store_true", default=True)
    parser.add_argument("--no-human", action="store_true")
    parser.add_argument("--train-audio", action="store_true", default=False)
    parser.add_argument("--train-video", action="store_true", default=False)
    parser.add_argument("--callback-url", type=str, default="https://deeptrace.io.vn")
    parser.add_argument("--dry-run-dir", type=str, default=None, help="Stage bundle into directory without pushing")
    parser.add_argument("--wait", action="store_true", help="Wait for Kaggle GPU execution to complete")
    parser.add_argument("--wait-timeout-sec", type=int, default=3600)
    args = parser.parse_args(argv)

    run_config = {
        "dataset_version": args.dataset_version.strip(),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "sbi_prob": args.sbi_prob,
        "min_auc": args.min_auc,
        "max_ece": args.max_ece,
        "promote_production": str(args.promote_production).strip().lower() not in ("0", "false", "no"),
        "train_human": bool(args.train_human and not args.no_human),
        "train_audio": bool(args.train_audio),
        "train_video": bool(args.train_video),
        "callback_url": args.callback_url.strip(),
    }

    user, api_token, legacy_key = resolve_kaggle_auth(args.username)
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

    if not (api_token or legacy_key):
        print(
            "[kaggle_dispatch] ERROR: Missing Kaggle auth. Set either "
            "(KAGGLE_API_TOKEN=KGAT_... + KAGGLE_USERNAME) or legacy (KAGGLE_USERNAME + KAGGLE_KEY). "
            "See kaggle_training/README.md for GitHub Secrets & Kaggle User Secrets setup."
        )
        return 1

    cli_env = dict(os.environ)
    if api_token:
        cli_env["KAGGLE_API_TOKEN"] = api_token
        cli_env.pop("KAGGLE_KEY", None)
    else:
        cli_env["KAGGLE_KEY"] = legacy_key

    if not user and api_token:
        user = _discover_username_via_cli(cli_env)

    if not user:
        print(
            "[kaggle_dispatch] ERROR: KAGGLE_USERNAME is required (your Kaggle profile handle from "
            "https://www.kaggle.com/<username>) alongside KAGGLE_API_TOKEN / KAGGLE_KEY. "
            "See kaggle_training/README.md for GitHub Secrets setup."
        )
        return 1

    cli_env["KAGGLE_USERNAME"] = user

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
        auth_mode = "KAGGLE_API_TOKEN" if api_token else "KAGGLE_KEY"
        print(f"[kaggle_dispatch] Pushing GPU kernel '{kernel_ref}' to Kaggle (auth={auth_mode})...")
        push_res = subprocess.run(["kaggle", "kernels", "push", "-p", str(td_path)], env=cli_env, check=False)
        if push_res.returncode != 0:
            return int(push_res.returncode)
        print(f"[kaggle_dispatch] Kernel queued! Monitor live GPU logs at: https://www.kaggle.com/code/{kernel_ref}")

        if args.wait:
            final_st = _poll_kernel_status(kernel_ref, timeout_sec=args.wait_timeout_sec, env=cli_env)
            _dump_kaggle_kernel_output(kernel_ref, cli_env=cli_env)
            if final_st != "complete":
                print(f"[kaggle_dispatch] Kernel did not finish cleanly: {final_st}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
