# -*- coding: utf-8 -*-
"""
Headless Kaggle GPU AutoTrainer for DeepFake-Detection-Agent (Free 30h/week GPU).

Designed to run unattended via `kaggle kernels push`:
  1. Loads secrets safely from Kaggle User Secrets (`UserSecretsClient`) or env vars.
  2. Clones / updates `DeepFake-Detection-Agent` into `/kaggle/working/DeepFake-Detection-Agent`.
  3. Hydrates portable `corpus_media_snapshot_<version>.tar.gz` + prior HF weights cleanly (no `drive.mount`).
  4. Runs Vision (`train_threads_continual.py`), Spectral (`train_general.py`), optional Human/Audio streams.
  5. Audits `test_locked` via `benchmark/eval_general_promotion_gate.py`.
  6. Promotes pinned checkpoints to Hugging Face Hub + triggers `deeptrace.io.vn/api/colab/callback` ONLY if approved.
"""

from collections import deque
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_URL = "https://github.com/ThangCao106/DeepFake-Detection-Agent.git"

# __KAGGLE_RUN_CONFIG_START__
DEFAULT_RUN_CONFIG: Dict[str, Any] = {
    "dataset_version": "",
    "epochs": 4,
    "batch_size": 16,
    "sbi_prob": 0.15,
    "min_auc": 0.70,
    "max_ece": 0.15,
    "promote_production": True,
    "train_human": True,
    "train_audio": False,
    "train_video": False,
    "callback_url": "https://deeptrace.io.vn",
}
# __KAGGLE_RUN_CONFIG_END__

SECRET_KEYS = (
    "HF_TOKEN",
    "COLAB_CALLBACK_SECRET",
    "GDRIVE_REFRESH_TOKEN",
    "GDRIVE_CLIENT_ID",
    "GDRIVE_CLIENT_SECRET",
    "GITHUB_TOKEN",
    "CUSTOM_VIT_HF_REPO",
    "HUMAN_VIT_HF_REPO",
    "CORPUS_HF_DATASET_REPO",
)


def resolve_kaggle_secrets() -> Dict[str, str]:
    """Read runtime credentials from Kaggle UserSecretsClient with env fallback (never hardcoded)."""
    resolved: Dict[str, str] = {}
    client = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
    except Exception:
        client = None

    for key in SECRET_KEYS:
        val = (os.environ.get(key) or "").strip()
        if not val and client is not None:
            try:
                val = (client.get_secret(key) or "").strip()
            except Exception:
                val = ""
        if val:
            os.environ[key] = val
            resolved[key] = val
    return resolved


def ensure_repo_workspace() -> Path:
    """Resolve existing repo root or clone fresh inside `/tmp` (never `/kaggle/working`) to avoid Kaggle output bloat."""
    file_ref = globals().get("__file__")
    if file_ref:
        local_candidate = Path(file_ref).resolve().parent.parent
        if (local_candidate / "colab_training" / "train_threads_continual.py").exists():
            return local_candidate

    cwd_candidate = Path.cwd()
    if (cwd_candidate / "colab_training" / "train_threads_continual.py").exists():
        return cwd_candidate

    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        # Purge any legacy clone in /kaggle/working so Kaggle never zips gigabytes / >500 files into output.
        legacy_clone = kaggle_working / "DeepFake-Detection-Agent"
        if legacy_clone.exists():
            shutil.rmtree(legacy_clone, ignore_errors=True)
        work_base = Path("/tmp")
    else:
        work_base = cwd_candidate

    repo_dir = work_base / "DeepFake-Detection-Agent"
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if not repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)], check=True, env=git_env)
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "origin", "main"], check=False, env=git_env)
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--rebase", "--autostash", "origin", "main"], check=False, env=git_env)
    return repo_dir


def _ensure_corpus_media_ready(repo_dir: Path) -> None:
    """Fallback to local SBI generation if HF dataset tarball hydration left <20 fake images on disk."""
    manifest_path = repo_dir / "report_colab" / "corpus" / "training_corpus_manifest.jsonl"
    fake_on_disk = 0
    if manifest_path.exists():
        for raw in manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if int(rec.get("label", 0)) != 1:
                continue
            rel = str(rec.get("local_path") or rec.get("rel_path") or "").strip()
            if not rel:
                continue
            p = Path(rel) if Path(rel).is_absolute() else (repo_dir / rel)
            if p.exists():
                fake_on_disk += 1
    if fake_on_disk >= 20:
        print(f"[kaggle_trainer] Verified {fake_on_disk} fake corpus images on disk.", flush=True)
        return

    print(
        f"[kaggle_trainer] Only {fake_on_disk} fake images on disk after hydration; "
        "regenerating leak-free offline SBI counterfactuals...",
        flush=True,
    )
    _run_step(
        [
            sys.executable,
            "crawler/training_corpus_harvester.py",
            "--offline-local-only",
            "--target-images",
            "153",
            "--target-sbi-pairs",
            "180",
            "--target-audios",
            "40",
        ],
        cwd=repo_dir,
        check=False,
    )


def _run_step(cmd: List[str], cwd: Path, check: bool = True) -> int:
    print(f"[kaggle_trainer] >>> {' '.join(cmd)}", flush=True)
    tail_buf: deque = deque(maxlen=80)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if proc.stdout is not None:
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail_buf.append(line.rstrip("\r\n"))
        proc.stdout.close()
    rc = int(proc.wait())
    if check and rc != 0:
        tail_txt = "\n".join(list(tail_buf)[-60:])
        raise RuntimeError(
            f"Step failed (rc={rc}): {' '.join(cmd)}\n--- child output tail ---\n{tail_txt}"
        )
    return rc


def main() -> int:
    cfg = dict(DEFAULT_RUN_CONFIG)
    secrets = resolve_kaggle_secrets()
    print("=" * 76)
    print("DeepTrace Headless Kaggle GPU AutoTrainer")
    print(
        f"Config: epochs={cfg.get('epochs')} | batch_size={cfg.get('batch_size')} | "
        f"sbi_prob={cfg.get('sbi_prob', 0.15)} | min_auc={cfg.get('min_auc')} | "
        f"max_ece={cfg.get('max_ece')} | promote={cfg.get('promote_production')} | HF_TOKEN_set={bool(secrets.get('HF_TOKEN'))}"
    )
    print("=" * 76)

    repo_dir = ensure_repo_workspace()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    # Install lightweight dependencies missing on default Kaggle image
    _run_step(
        [sys.executable, "-m", "pip", "install", "-q", "timm", "peft", "huggingface_hub", "python-dotenv", "soundfile", "librosa"],
        cwd=repo_dir,
        check=False,
    )

    # 1. Hydrate locked dataset media snapshot & prior custom weights (no drive.mount)
    _run_step(
        [sys.executable, "scripts/hydrate_ci_mlops_assets.py", "--hydrate-corpus-snapshot", "--download-general-model"],
        cwd=repo_dir,
        check=False,
    )
    _ensure_corpus_media_ready(repo_dir)

    epochs = str(int(cfg.get("epochs", 4)))
    batch_size = str(int(cfg.get("batch_size", 16)))
    sbi_prob = str(round(max(0.0, min(0.5, float(cfg.get("sbi_prob", 0.15)))), 3))
    min_auc = str(float(cfg.get("min_auc", 0.70)))
    max_ece = str(float(cfg.get("max_ece", 0.15)))
    dataset_version = str(cfg.get("dataset_version") or "").strip()

    # 2. Continual ViT fine-tuning -> custom_vit_model/model.safetensors + Platt calibration
    _run_step(
        [
            sys.executable,
            "colab_training/train_threads_continual.py",
            "--epochs",
            epochs,
            "--batch-size",
            batch_size,
            "--sbi-prob",
            sbi_prob,
            "--min-auc",
            min_auc,
            "--max-ece",
            max_ece,
        ],
        cwd=repo_dir,
        check=True,
    )

    # 3. General Dual-Stream Spectral FCB companion head -> custom_vit_model/weights_general.pt
    _run_step(
        [
            sys.executable,
            "colab_training/train_general.py",
            "--epochs",
            epochs,
            "--batch-size",
            batch_size,
            "--output-dir",
            "custom_vit_model",
        ],
        cwd=repo_dir,
        check=True,
    )

    # 4. Optional Human Biometric Cross-Modal Attention head -> human_vit_model/weights_human.pt
    human_ok = False
    if cfg.get("train_human", True):
        rc_h = _run_step(
            [
                sys.executable,
                "colab_training/train_human.py",
                "--epochs",
                epochs,
                "--batch-size",
                batch_size,
                "--output-dir",
                "human_vit_model",
            ],
            cwd=repo_dir,
            check=False,
        )
        human_ok = rc_h == 0

    # 5. Optional Audio FusionNet
    if cfg.get("train_audio", False):
        _run_step([sys.executable, "colab_training/train_audio_fusionnet.py"], cwd=repo_dir, check=False)

    # 5b. Optional Video Temporal Attention MIL
    if cfg.get("train_video", False):
        _run_step(
            [sys.executable, "colab_training/temporal_mil_video.py", "--output-dir", "custom_vit_model", "--epochs", "20"],
            cwd=repo_dir,
            check=False,
        )

    # 6. Evaluate Non-Fallback Promotion Gate on locked cal_val + test_locked
    gate_cmd = [
        sys.executable,
        "benchmark/eval_general_promotion_gate.py",
        "--min-auc",
        min_auc,
        "--max-ece",
        max_ece,
    ]
    if dataset_version:
        gate_cmd.extend(["--dataset-version", dataset_version])
    _run_step(gate_cmd, cwd=repo_dir, check=False)

    gate_file = repo_dir / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json"
    gate_report: Dict[str, Any] = {}
    if gate_file.exists():
        gate_report = json.loads(gate_file.read_text(encoding="utf-8"))

    approved = bool(gate_report.get("promotion_approved"))
    hf_uploaded = False
    hf_revision = ""
    callback_ok = False

    if approved and cfg.get("promote_production", True) and os.environ.get("HF_TOKEN"):
        from colab_training.colab_auto_runner import _build_callback_payload
        from colab_training.colab_dataset_pipeline import ColabAutoSyncManager

        sync = ColabAutoSyncManager()
        hf_uploaded = sync.auto_upload_hf(model_dir=str(repo_dir / "custom_vit_model"), model_type="general", force=True)
        hf_revision = str((sync.last_upload_meta or {}).get("revision") or "")
        if human_ok:
            sync.auto_upload_hf(model_dir=str(repo_dir / "human_vit_model"), model_type="human", force=True)

        callback_url = str(cfg.get("callback_url") or "").strip()
        if hf_uploaded and hf_revision and callback_url and os.environ.get("COLAB_CALLBACK_SECRET"):
            cand = gate_report.get("candidate") or {}
            payload = _build_callback_payload(
                vit_res={
                    "safety_passed": True,
                    "model_sha256": cand.get("model_sha256_full") or cand.get("model_sha256") or "",
                    "auc_score": cand.get("roc_auc"),
                    "ece_score": cand.get("ece"),
                    "optimal_threshold_tau": cand.get("tau_youden"),
                },
                audio_meta=None,
                hf_repo_id=(sync.last_upload_meta or {}).get("repo_id"),
                hf_revision=hf_revision,
                dataset_label=f"kaggle_gpu:{gate_report.get('dataset_version') or dataset_version}",
            )
            payload["sync_mode"] = True
            callback_ok = sync.notify_production_callback(api_base=callback_url, payload=payload)
    else:
        print(
            f"[kaggle_trainer] Promotion skipped (approved={approved}, "
            f"promote_production={cfg.get('promote_production')}, reasons={gate_report.get('gate_reasons')})."
        )

    out_base = Path("/kaggle/working") if Path("/kaggle/working").exists() else repo_dir / "report_colab" / "promotion_gate"
    out_base.mkdir(parents=True, exist_ok=True)
    summary_path = out_base / "kaggle_run_summary.json"
    summary = {
        "dataset_version": gate_report.get("dataset_version") or dataset_version,
        "promotion_approved": approved,
        "gate_reasons": gate_report.get("gate_reasons") or [],
        "candidate": gate_report.get("candidate") or {},
        "hf_uploaded": hf_uploaded,
        "hf_revision": hf_revision,
        "callback_ok": callback_ok,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if gate_file.exists() and out_base.resolve() != gate_file.parent.resolve():
        try:
            (out_base / "general_promotion_gate_latest.json").write_text(
                gate_file.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[kaggle_trainer] Notice copying gate report: {exc}", flush=True)
    print(f"[kaggle_trainer] Saved summary -> {summary_path}")
    return 0


def _run_with_traceback_log() -> int:
    try:
        return int(main())
    except Exception:
        tb_text = traceback.format_exc()
        print(f"[kaggle_trainer] FATAL ERROR:\n{tb_text}", flush=True)
        out_base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
        try:
            out_base.mkdir(parents=True, exist_ok=True)
            (out_base / "kaggle_error_traceback.log").write_text(tb_text, encoding="utf-8")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    rc = _run_with_traceback_log()
    if rc != 0:
        raise RuntimeError(f"DeepTrace Kaggle GPU AutoTrainer exited with code {rc}")
