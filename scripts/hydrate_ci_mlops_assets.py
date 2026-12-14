# -*- coding: utf-8 -*-
"""
CI/CD MLOps Asset Hydrator.

Safely fetches custom checkpoints (`custom_vit_model/`, `human_vit_model/`) and
portable `corpus_media_snapshot_<dataset_version>.tar.gz` archives from
Hugging Face Hub into the workspace when Git LFS / binaries are omitted from Git.

Degrades gracefully by default (exits 0 with clear diagnostics if HF_TOKEN is
missing or a private repository rejects access), unless `--strict` is passed.
"""

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_GENERAL_REPO = "ThangCao/custom-deepfake-vit"
DEFAULT_HUMAN_REPO = "ThangCao/human-deepfake-vit"
DEFAULT_CORPUS_REPO = "ThangCao/deeptrace-training-corpus"

GENERAL_MODEL_PATTERNS = [
    "model.safetensors",
    "pytorch_model.bin",
    "config.json",
    "preprocessor_config.json",
    "calibration_params.json",
    "video_calibration_params.json",
    "audio_calibration_params.json",
    "vietnamese_demographic_params.json",
    "weights_general.pt",
    "audio_fusionnet.pt",
    "video_temporal_mil.pt",
    "active_release_manifest.json",
]

HUMAN_MODEL_PATTERNS = [
    "weights_human.pt",
    "human_training_meta.json",
]


def _resolve_hf_token() -> Any:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or "").strip()
    return tok if tok else False


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> List[str]:
    """Extract a `.tar.gz` archive safely while blocking path traversal and links."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: List[str] = []

    with tarfile.open(str(tar_path), "r:gz") as tf:
        members = tf.getmembers()
        safe_members = []
        for member in members:
            raw_name = member.name.replace("\\", "/")
            posix = PurePosixPath(raw_name)
            if not raw_name or posix.is_absolute() or ".." in posix.parts:
                raise ValueError(f"Unsafe tar member path blocked: {member.name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"Unsafe tar link member blocked: {member.name!r}")
            target = (dest_root / Path(*posix.parts)).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Tar extraction escapes destination directory: {member.name!r}")
            safe_members.append(member)

        for member in safe_members:
            if hasattr(tf, "extract"):
                try:
                    tf.extract(member, path=str(dest_root), filter="data")
                except TypeError:
                    tf.extract(member, path=str(dest_root))
            extracted.append(member.name)

    return extracted


def _hydrate_model_repo(repo_id: str, local_dir: Path, patterns: List[str], marker_file: str, label: str) -> Dict[str, Any]:
    local_dir.mkdir(parents=True, exist_ok=True)
    marker = local_dir / marker_file
    if marker.exists() and marker.stat().st_size > 0:
        print(f"[hydrate] {label}: local checkpoint already present at {marker}")
        return {"ok": True, "source": "local", "repo_id": repo_id, "local_dir": str(local_dir)}

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"[hydrate] {label}: huggingface_hub unavailable ({exc}); keeping fallback state.")
        return {"ok": False, "error": str(exc), "repo_id": repo_id}

    token = _resolve_hf_token()
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(local_dir),
            allow_patterns=patterns,
            token=token,
        )
        present = marker.exists() and marker.stat().st_size > 0
        print(f"[hydrate] {label}: synced from '{repo_id}' (marker_present={present}).")
        return {"ok": present, "source": "huggingface", "repo_id": repo_id, "local_dir": str(local_dir)}
    except Exception as exc:
        print(f"[hydrate] {label}: could not download from '{repo_id}' ({exc}); using fallback.")
        return {"ok": False, "error": str(exc), "repo_id": repo_id}


def hydrate_corpus_snapshot(
    summary_path: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
    repo_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Download and safely extract `corpus_media_snapshot_<dataset_version>.tar.gz` into `report_colab/corpus/`."""
    c_dir = Path(corpus_dir) if corpus_dir else (PROJECT_ROOT / "report_colab" / "corpus")
    s_path = Path(summary_path) if summary_path else (c_dir / "corpus_summary.json")
    ds_repo = (repo_id or os.environ.get("CORPUS_HF_DATASET_REPO") or DEFAULT_CORPUS_REPO).strip()

    if not s_path.exists():
        print(f"[hydrate] corpus: summary not found at {s_path}; skipping snapshot download.")
        return {"ok": False, "error": "missing_corpus_summary"}

    try:
        summary = json.loads(s_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[hydrate] corpus: invalid summary JSON ({exc}).")
        return {"ok": False, "error": str(exc)}

    dv = str(summary.get("dataset_version") or "").strip()
    bundle_name = str(summary.get("media_bundle_file") or "").strip()
    tar_name = bundle_name or (f"corpus_media_snapshot_{dv}.tar.gz" if dv else "")
    if not tar_name:
        print("[hydrate] corpus: dataset_version missing in corpus_summary.json; skipping.")
        return {"ok": False, "error": "missing_dataset_version"}

    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        print(f"[hydrate] corpus: huggingface_hub unavailable ({exc}).")
        return {"ok": False, "error": str(exc)}

    try:
        local_tar = Path(
            hf_hub_download(
                repo_id=ds_repo,
                filename=tar_name,
                repo_type="dataset",
                token=_resolve_hf_token(),
            )
        )
        extracted = safe_extract_tar(local_tar, c_dir)
        print(f"[hydrate] corpus: extracted {len(extracted)} entries from '{tar_name}' -> {c_dir}")
        return {"ok": True, "tar_name": tar_name, "repo_id": ds_repo, "extracted_count": len(extracted)}
    except Exception as exc:
        print(f"[hydrate] corpus: snapshot '{tar_name}' download skipped ({exc}).")
        return {"ok": False, "tar_name": tar_name, "repo_id": ds_repo, "error": str(exc)}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hydrate CI MLOps models and corpus media snapshots")
    parser.add_argument("--download-general-model", action="store_true", help="Download custom General ViT weights")
    parser.add_argument("--download-human-model", action="store_true", help="Download custom Human Biometric weights")
    parser.add_argument("--hydrate-corpus-snapshot", action="store_true", help="Download & extract corpus media tarball")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any requested asset fails to hydrate")
    args = parser.parse_args(argv)

    outcomes: List[Dict[str, Any]] = []
    if args.download_general_model:
        repo = (os.environ.get("CUSTOM_VIT_HF_REPO") or DEFAULT_GENERAL_REPO).strip()
        outcomes.append(
            _hydrate_model_repo(
                repo_id=repo,
                local_dir=PROJECT_ROOT / "custom_vit_model",
                patterns=GENERAL_MODEL_PATTERNS,
                marker_file="model.safetensors",
                label="general_model",
            )
        )
    if args.download_human_model:
        repo = (os.environ.get("HUMAN_VIT_HF_REPO") or DEFAULT_HUMAN_REPO).strip()
        human_res = _hydrate_model_repo(
            repo_id=repo,
            local_dir=PROJECT_ROOT / "human_vit_model",
            patterns=HUMAN_MODEL_PATTERNS,
            marker_file="weights_human.pt",
            label="human_model",
        )
        fallback_repo = (os.environ.get("CUSTOM_VIT_HF_REPO") or DEFAULT_GENERAL_REPO).strip()
        if (not human_res.get("ok")) and fallback_repo and fallback_repo != repo:
            print(f"[hydrate] human_model: retrying from unified repo '{fallback_repo}'...")
            human_res = _hydrate_model_repo(
                repo_id=fallback_repo,
                local_dir=PROJECT_ROOT / "human_vit_model",
                patterns=HUMAN_MODEL_PATTERNS,
                marker_file="weights_human.pt",
                label="human_model_unified_fallback",
            )
        outcomes.append(human_res)
    if args.hydrate_corpus_snapshot:
        outcomes.append(hydrate_corpus_snapshot())

    if args.strict and any(not item.get("ok") for item in outcomes):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
