# -*- coding: utf-8 -*-
"""
Pure-Stdlib MLOps Release Gate, Staging Verification, Atomic Promotion & Rollback Store.
100% compatible with bare `python -S` CI regression checks (stdlib only).

Addresses release-path vulnerabilities:
  1. Fail-closed OOD safety gate (never passes when General Vision training returns None or fallback).
  2. Model-type-aware Hugging Face repo routing (never compares absolute paths against bare directory names).
  3. Commit-SHA (`revision`) validation, staged SHA-256 verification, atomic promotion of BOTH weights
     and calibration JSONs, and one-step rollback to `_release_backup/previous/`.
"""

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_GENERAL_HF_REPO = "ThangCao106/custom-deepfake-vit"
DEFAULT_HUMAN_HF_REPO = "ThangCao106/human-deepfake-vit"

_RE_GIT_SHA = re.compile(r"^[0-9a-fA-F]{7,40}$")
_RE_SHA256 = re.compile(r"^[0-9a-fA-F]{16,64}$")

_BACKUP_CALIBRATION_FILES = (
    "calibration_params.json",
    "video_calibration_params.json",
    "audio_calibration_params.json",
    "vietnamese_demographic_params.json",
)
_BACKUP_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "config.json",
    "preprocessor_config.json",
    "weights_general.pt",
    "audio_fusionnet.pt",
    "video_temporal_mil.pt",
    "ppo_meta_controller.pt",
    "ewc_fisher_state.pt",
    "active_release_manifest.json",
)


def is_valid_hf_revision(revision: Any) -> bool:
    """Validate Hugging Face commit SHA (7-40 hex characters) for immutable checkpoint pinning."""
    rev = str(revision or "").strip()
    return bool(_RE_GIT_SHA.match(rev))


def resolve_model_hf_repo(
    model_type: Optional[str] = None,
    model_dir: str = "",
    default_general: str = DEFAULT_GENERAL_HF_REPO,
    default_human: str = DEFAULT_HUMAN_HF_REPO,
) -> str:
    """
    Route model weights cleanly to their dedicated Hugging Face repository using explicit
    `model_type` or `Path(model_dir).name` (immune to absolute paths vs relative names).
    """
    mt = (model_type or "").strip().lower()
    if mt in ("human", "model2", "biometric", "human_vit_model"):
        return (os.environ.get("HUMAN_VIT_HF_REPO") or "").strip() or default_human
    if mt in ("general", "model1", "vit", "custom_vit_model", "audio"):
        return (os.environ.get("CUSTOM_VIT_HF_REPO") or "").strip() or default_general

    dir_name = Path(str(model_dir or "").replace("\\", "/")).name.strip().lower()
    if "human" in dir_name:
        return (os.environ.get("HUMAN_VIT_HF_REPO") or "").strip() or default_human
    return (os.environ.get("CUSTOM_VIT_HF_REPO") or "").strip() or default_general


def compute_sha256_file(path: Path) -> str:
    """Compute full 64-char SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def evaluate_training_release_gate(
    train_res: Optional[Dict[str, Any]],
    *,
    min_auc: float = 0.70,
    max_ece: float = 0.15,
    require_custom_weights: bool = True,
    require_sha256: bool = False,
) -> Dict[str, Any]:
    """
    Fail-closed promotion gate.
    Blocks upload/callback whenever training failed (`None`), used fallback weights,
    or failed OOD AUC / ECE constraints.
    """
    reasons = []
    if not isinstance(train_res, dict) or not train_res:
        return {
            "approved": False,
            "reasons": ["missing_or_empty_training_result"],
            "auc": None,
            "ece": None,
            "model_sha256": "",
        }

    if train_res.get("safety_passed") is not True:
        reasons.append("safety_passed_not_true")

    if require_custom_weights and train_res.get("using_custom_weights") is False:
        reasons.append("fallback_model_weights_used")

    raw_auc = train_res.get("auc_score", train_res.get("auc", train_res.get("roc_auc")))
    raw_ece = train_res.get("ece_score", train_res.get("ece"))
    auc_val: Optional[float] = None
    ece_val: Optional[float] = None

    if raw_auc is None:
        reasons.append("missing_auc_score")
    else:
        auc_val = float(raw_auc)
        if auc_val < float(min_auc):
            reasons.append(f"auc_below_min:{auc_val:.4f}<{float(min_auc):.4f}")

    if raw_ece is None:
        reasons.append("missing_ece_score")
    else:
        ece_val = float(raw_ece)
        if ece_val > float(max_ece):
            reasons.append(f"ece_above_max:{ece_val:.4f}>{float(max_ece):.4f}")

    sha = str(train_res.get("model_sha256") or "").strip()
    if require_sha256 and not _RE_SHA256.match(sha):
        reasons.append("missing_valid_model_sha256")

    return {
        "approved": len(reasons) == 0,
        "reasons": reasons,
        "auc": auc_val,
        "ece": ece_val,
        "model_sha256": sha,
    }


def verify_staged_release(
    staging_dir: Path,
    expected_sha256: str = "",
    required_files: Sequence[str] = ("config.json", "model.safetensors"),
) -> Dict[str, Any]:
    """
    Verify staged Hugging Face snapshot completeness, JSON validity, and SHA-256 checksum
    BEFORE touching live production weights or calibration files.
    """
    sdir = Path(staging_dir)
    if not sdir.exists():
        return {"verified": False, "error": "staging_dir_missing"}

    missing = []
    for fname in required_files:
        fp = sdir / fname
        if not fp.exists() or fp.stat().st_size <= 0:
            missing.append(fname)
    if missing:
        return {"verified": False, "error": f"missing_required_files:{','.join(missing)}"}

    cfg_path = sdir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or not cfg.get("model_type"):
                return {"verified": False, "error": "invalid_config_json"}
        except Exception as exc:
            return {"verified": False, "error": f"corrupt_config_json:{exc}"}

    weight_file = sdir / "model.safetensors"
    if not weight_file.exists():
        weight_file = sdir / "pytorch_model.bin"
    if not weight_file.exists():
        return {"verified": False, "error": "no_primary_weight_file"}

    actual_full = compute_sha256_file(weight_file)
    exp = (expected_sha256 or "").strip().lower()
    if exp and not actual_full.lower().startswith(exp):
        return {
            "verified": False,
            "error": f"sha256_mismatch:expected={exp[:16]}!=actual={actual_full[:16]}",
            "actual_sha256": actual_full,
        }

    return {
        "verified": True,
        "actual_sha256_full": actual_full,
        "actual_sha256_prefix": actual_full[:16],
        "weight_file": weight_file.name,
        "size_mb": round(weight_file.stat().st_size / (1024 * 1024), 3),
    }


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.exists() and src.is_file() and src.stat().st_size > 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return True
    return False


def atomic_promote_and_backup(
    staging_dir: Optional[Path],
    live_dir: Path,
    calibration_files: Dict[str, Dict[str, Any]],
    release_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Back up current live weights + calibration JSONs into `live_dir/_release_backup/previous`,
    then promote verified staged artifacts and write matching calibration JSONs together.
    """
    ldir = Path(live_dir)
    ldir.mkdir(parents=True, exist_ok=True)
    backup_dir = ldir / "_release_backup" / "previous"
    tmp_backup = ldir / "_release_backup" / "previous_tmp"
    if tmp_backup.exists():
        shutil.rmtree(str(tmp_backup), ignore_errors=True)
    tmp_backup.mkdir(parents=True, exist_ok=True)

    backed_up = []
    for fname in (*_BACKUP_CALIBRATION_FILES, *_BACKUP_WEIGHT_FILES):
        if _copy_if_exists(ldir / fname, tmp_backup / fname):
            backed_up.append(fname)

    if backup_dir.exists():
        shutil.rmtree(str(backup_dir), ignore_errors=True)
    tmp_backup.rename(backup_dir)

    promoted_files = []
    if staging_dir is not None and Path(staging_dir).exists():
        sdir = Path(staging_dir)
        for item in sorted(sdir.iterdir()):
            if item.is_file() and item.suffix.lower() in (".safetensors", ".pt", ".bin", ".json") and not item.name.startswith("."):
                # Never overwrite live calibration unless not supplied explicitly below
                if item.name in _BACKUP_CALIBRATION_FILES and item.name in calibration_files:
                    continue
                shutil.copy2(str(item), str(ldir / item.name))
                promoted_files.append(item.name)

    for cname, payload in calibration_files.items():
        if isinstance(payload, dict):
            cpath = ldir / cname
            tmp_c = ldir / f".{cname}.tmp"
            tmp_c.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp_c), str(cpath))
            promoted_files.append(cname)

    # Refresh active model SHA after weights land
    primary_weight = ldir / "model.safetensors"
    active_sha = compute_sha256_file(primary_weight)[:16] if primary_weight.exists() else str(release_meta.get("model_sha256") or "")

    manifest = {
        **release_meta,
        "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_model_sha256": active_sha,
        "promoted_files": sorted(set(promoted_files)),
        "backup_dir": str(backup_dir),
        "backed_up_files": backed_up,
        "rollback_available": len(backed_up) > 0,
    }
    manifest_tmp = ldir / ".active_release_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(manifest_tmp), str(ldir / "active_release_manifest.json"))
    return manifest


def rollback_to_previous_release(live_dir: Path) -> Dict[str, Any]:
    """Restore previous live weights + calibration JSONs atomically from `_release_backup/previous/`."""
    ldir = Path(live_dir)
    backup_dir = ldir / "_release_backup" / "previous"
    if not backup_dir.exists():
        return {"rolled_back": False, "error": "no_previous_release_backup"}

    restored = []
    for item in sorted(backup_dir.iterdir()):
        if item.is_file() and item.name != "active_release_manifest.json":
            shutil.copy2(str(item), str(ldir / item.name))
            restored.append(item.name)

    if not restored:
        return {"rolled_back": False, "error": "previous_release_backup_empty"}

    primary_weight = ldir / "model.safetensors"
    active_sha = compute_sha256_file(primary_weight)[:16] if primary_weight.exists() else ""
    manifest = {
        "release_id": f"ROLLBACK-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
        "status": "ROLLED_BACK_TO_PREVIOUS",
        "rolled_back_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_model_sha256": active_sha,
        "restored_files": restored,
        "rollback_available": True,
    }
    (ldir / "active_release_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"rolled_back": True, **manifest}


def read_release_status(live_dir: Path) -> Dict[str, Any]:
    """Read active release manifest & rollback availability without loading PyTorch."""
    ldir = Path(live_dir)
    mfile = ldir / "active_release_manifest.json"
    backup_dir = ldir / "_release_backup" / "previous"
    manifest = {}
    if mfile.exists():
        try:
            manifest = json.loads(mfile.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    primary_weight = ldir / "model.safetensors"
    active_sha = compute_sha256_file(primary_weight)[:16] if primary_weight.exists() else ""
    return {
        "live_dir": str(ldir),
        "active_model_sha256": active_sha,
        "rollback_available": backup_dir.exists() and any(backup_dir.iterdir()),
        "manifest": manifest,
    }
