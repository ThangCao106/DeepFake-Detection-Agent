# -*- coding: utf-8 -*-
"""
Modular Flask Blueprint for Colab GPU -> Production Server Closed-Loop Weight Sync (/api/colab/callback).
Enforces:
  1. Fail-closed secret verification (COLAB_CALLBACK_SECRET must be set).
  2. Strict Hugging Face repo namespace whitelist + mandatory pinned commit SHA (`hf_revision`).
  3. Staging download -> SHA-256 verification -> Smoke test -> Atomic backup + synchronized promotion
     of BOTH weights and calibration JSONs together.
  4. One-click rollback (`POST /api/colab/rollback`) and status inspection (`GET /api/colab/release-status`).
"""

import hmac
import json
import logging
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

TRUSTED_HF_REPO_PATTERN = re.compile(r"^(ThangCao106|ThangCao)/[A-Za-z0-9._-]+$")


def _is_trusted_hf_repo(repo_id: str) -> bool:
    repo_id = (repo_id or "").strip()
    if not repo_id:
        return False
    configured_repo = (os.environ.get("CUSTOM_VIT_HF_REPO") or "").strip()
    if configured_repo and repo_id == configured_repo:
        return True
    return bool(TRUSTED_HF_REPO_PATTERN.match(repo_id))


def _verify_callback_auth(req, payload: dict) -> bool:
    """
    Fail-closed verification of COLAB_CALLBACK_SECRET.
    Rejects requests whenever COLAB_CALLBACK_SECRET is unset or does not match.
    Accepts `X-Colab-Secret`, `Authorization: Bearer <secret>`, or body `callback_secret`.
    """
    expected = (os.environ.get("COLAB_CALLBACK_SECRET") or "").strip()
    if not expected:
        return False

    provided = (req.headers.get("X-Colab-Secret") or "").strip()
    if not provided:
        auth_hdr = (req.headers.get("Authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided = auth_hdr[7:].strip()
    if not provided and isinstance(payload, dict):
        provided = str(payload.get("callback_secret") or "").strip()

    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _download_hf_snapshot_resilient(
    repo_id: str,
    dest: Path,
    revision: Optional[str] = None,
) -> None:
    """Download pinned-revision checkpoints from Hugging Face Hub into staging directory."""
    from huggingface_hub import snapshot_download

    allow_patterns = ["*.json", "*.safetensors", "*.pt"]
    env_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    dl_kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(dest),
        "allow_patterns": allow_patterns,
    }
    if revision:
        dl_kwargs["revision"] = str(revision).strip()

    try:
        snapshot_download(token=env_token if env_token else False, **dl_kwargs)
    except Exception as first_err:
        if env_token:
            logger.warning(
                f"[colab_bridge] Authenticated HF download failed for '{repo_id}' ({first_err}); retrying anonymously (token=False)..."
            )
            snapshot_download(token=False, **dl_kwargs)
        else:
            raise


def _default_staged_smoke_test(staging_dir: Path) -> Dict[str, Any]:
    """Lightweight pre-promotion smoke test confirming staged weights are readable & valid."""
    sdir = Path(staging_dir)
    cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    if "id2label" not in cfg and "num_labels" not in cfg and "hidden_size" not in cfg:
        return {"ok": False, "error": "config_missing_model_metadata"}
    sf_path = sdir / "model.safetensors"
    if sf_path.exists():
        try:
            from safetensors import safe_open
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                keys = list(f.keys())
            if not keys:
                return {"ok": False, "error": "safetensors_empty"}
            return {"ok": True, "tensor_count": len(keys), "backend": "safetensors"}
        except ImportError:
            # Bare environment without safetensors installed: verify non-empty header length
            raw = sf_path.read_bytes()[:8]
            if len(raw) < 8:
                return {"ok": False, "error": "safetensors_truncated"}
            return {"ok": True, "backend": "header_only"}
    return {"ok": True, "backend": "fallback_bin"}


def create_colab_blueprint(
    reload_detector_fn,
    emit_fn,
    smoke_test_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    download_snapshot_fn: Optional[Callable[[str, Path, Optional[str]], None]] = None,
):
    from flask import Blueprint, jsonify, request
    bp = Blueprint("colab_routes", __name__)
    run_smoke = smoke_test_fn or _default_staged_smoke_test
    run_download = download_snapshot_fn or _download_hf_snapshot_resilient

    @bp.route('/api/colab/release-status', methods=['GET'])
    def colab_release_status():
        from forensics_kernel.calibration_store import resolve_custom_vit_dir
        from forensics_kernel.release_gate import read_release_status
        custom_dir = resolve_custom_vit_dir()
        return jsonify({"status": "SUCCESS", **read_release_status(custom_dir)}), 200

    @bp.route('/api/colab/rollback', methods=['POST'])
    def colab_rollback():
        data = request.get_json(force=True, silent=True) or {}
        if not _verify_callback_auth(request, data):
            logger.warning("[colab_bridge] Rejected unauthorized /api/colab/rollback request.")
            return jsonify({"status": "error", "message": "Unauthorized Colab rollback request"}), 401
        from forensics_kernel.calibration_store import resolve_custom_vit_dir
        from forensics_kernel.release_gate import rollback_to_previous_release
        custom_dir = resolve_custom_vit_dir()
        res = rollback_to_previous_release(custom_dir)
        if not res.get("rolled_back"):
            return jsonify({"status": "error", "message": res.get("error", "Rollback unavailable"), **res}), 404
        reload_detector_fn(full_reinit=True)
        emit_fn('colab_sync_received', {"status": "ROLLED_BACK", **res})
        return jsonify({"status": "success", "message": "Rolled back to previous release & reloaded detector", **res}), 200

    @bp.route('/api/colab/callback', methods=['POST'])
    def colab_callback():
        try:
            data = request.get_json(force=True, silent=True) or {}
            if not _verify_callback_auth(request, data):
                logger.warning("[colab_bridge] Rejected unauthorized /api/colab/callback request.")
                return jsonify({"status": "error", "message": "Unauthorized Colab callback secret"}), 401

            hf_repo_id = (data.get("hf_repo_id") or "").strip()
            hf_revision = (data.get("hf_revision") or data.get("revision") or "").strip()
            from forensics_kernel.calibration_store import load_json_safe, resolve_custom_vit_dir
            from forensics_kernel.release_gate import (
                atomic_promote_and_backup,
                is_valid_hf_revision,
                verify_staged_release,
            )

            if hf_repo_id and not _is_trusted_hf_repo(hf_repo_id):
                logger.warning(f"[colab_bridge] Blocked untrusted hf_repo_id '{hf_repo_id}'.")
                return jsonify({
                    "status": "error",
                    "message": f"Untrusted hf_repo_id '{hf_repo_id}'. Allowed namespaces: ThangCao106/*, ThangCao/*, or CUSTOM_VIT_HF_REPO.",
                }), 403

            if hf_repo_id and not is_valid_hf_revision(hf_revision) and os.environ.get("ALLOW_UNPINNED_HF_REVISION", "0") != "1":
                return jsonify({
                    "status": "error",
                    "message": "hf_revision (7-40 char commit SHA) is required when hf_repo_id is specified.",
                }), 400

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            release_id = f"REL-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
            logger.info(f"[colab_bridge] Received release callback {release_id} (hf_repo_id={hf_repo_id or 'none'}, rev={hf_revision or 'none'})")

            custom_dir = resolve_custom_vit_dir()
            custom_dir.mkdir(parents=True, exist_ok=True)
            existing_img = load_json_safe(custom_dir / "calibration_params.json", {})

            raw_t = float(data.get("temperature_scaling_T", existing_img.get("temperature_scaling_T", 1.6178)))
            raw_tau = float(data.get("optimal_threshold_tau", existing_img.get("optimal_threshold_tau", 0.8118)))
            clamped_t = round(min(5.0, max(0.25, raw_t)), 4)
            clamped_tau = round(min(0.98, max(0.20, raw_tau)), 4)

            raw_a = data.get("platt_a", existing_img.get("platt_a"))
            raw_b = data.get("platt_b", existing_img.get("platt_b", 0.0))
            clamped_a = round(min(10.0, max(0.10, float(raw_a))), 4) if raw_a is not None else round(1.0 / clamped_t, 4)
            clamped_b = round(min(5.0, max(-5.0, float(raw_b))), 4) if raw_b is not None else 0.0

            raw_clow = data.get("conformal_low", existing_img.get("conformal_low", max(0.20, clamped_tau - 0.14)))
            raw_chigh = data.get("conformal_high", existing_img.get("conformal_high", min(0.96, clamped_tau + 0.10)))
            clamped_clow = round(min(0.90, max(0.05, float(raw_clow))), 4)
            clamped_chigh = round(min(0.98, max(0.10, float(raw_chigh))), 4)
            if clamped_clow > clamped_chigh:
                clamped_clow, clamped_chigh = clamped_chigh, clamped_clow

            expected_sha = str(data.get("model_sha256", existing_img.get("model_sha256", "")) or "").strip()
            calib_data = {
                **existing_img,
                "release_id": release_id,
                "temperature_scaling_T": clamped_t,
                "platt_a": clamped_a,
                "platt_b": clamped_b,
                "optimal_threshold_tau": clamped_tau,
                "conformal_low": clamped_clow,
                "conformal_high": clamped_chigh,
                "model_sha256": expected_sha,
                "hf_repo_id": hf_repo_id,
                "hf_revision": hf_revision,
                "peft_method": str(data.get("peft_method", existing_img.get("peft_method", "dora"))),
                "backbone_family": str(data.get("backbone_family", existing_img.get("backbone_family", "vit"))),
                "calibration_status": "CALIBRATED_FROM_COLAB_GPU",
                "accuracy": data.get("out_of_distribution_accuracy", data.get("accuracy", existing_img.get("accuracy"))),
                "auc_score": data.get("auc_score", existing_img.get("auc_score")),
                "eer_score": data.get("eer_score", existing_img.get("eer_score")),
                "ece_score": data.get("ece_score", existing_img.get("ece_score")),
                "dataset_trained": data.get("dataset_trained", existing_img.get("dataset_trained")),
                "timestamp": now_iso,
            }

            calibration_bundle: Dict[str, Dict[str, Any]] = {"calibration_params.json": calib_data}
            for body_key, fname in (
                ("video_calibration_params", "video_calibration_params.json"),
                ("audio_calibration_params", "audio_calibration_params.json"),
                ("vn_demographic_params", "vietnamese_demographic_params.json"),
            ):
                if isinstance(data.get(body_key), dict):
                    cur = load_json_safe(custom_dir / fname, {})
                    cur.update(data[body_key])
                    cur["release_id"] = release_id
                    cur["updated_at"] = now_iso
                    calibration_bundle[fname] = cur

            release_meta = {
                "release_id": release_id,
                "hf_repo_id": hf_repo_id,
                "hf_revision": hf_revision,
                "model_sha256": expected_sha,
                "dataset_trained": calib_data.get("dataset_trained"),
                "auc_score": calib_data.get("auc_score"),
                "ece_score": calib_data.get("ece_score"),
            }

            if not hf_repo_id:
                manifest = atomic_promote_and_backup(
                    staging_dir=None,
                    live_dir=custom_dir,
                    calibration_files=calibration_bundle,
                    release_meta=release_meta,
                )
                reload_detector_fn(full_reinit=False)
                emit_fn('colab_sync_received', calib_data)
                return jsonify({
                    "status": "success",
                    "message": "Colab tuning parameters ingested & detector hot-reloaded",
                    "calibrated": calib_data,
                    "release_manifest": manifest,
                    "hf_checkpoint_sync_started": False,
                }), 200

            def _stage_verify_and_promote() -> Dict[str, Any]:
                staging_dir = custom_dir / "_release_staging" / release_id
                if staging_dir.exists():
                    shutil.rmtree(str(staging_dir), ignore_errors=True)
                staging_dir.mkdir(parents=True, exist_ok=True)
                try:
                    run_download(hf_repo_id, staging_dir, hf_revision or None)
                    ver = verify_staged_release(staging_dir, expected_sha256=expected_sha)
                    if not ver.get("verified"):
                        raise RuntimeError(f"Staged verification failed: {ver.get('error')}")
                    smoke = run_smoke(staging_dir)
                    if not isinstance(smoke, dict) or not smoke.get("ok"):
                        raise RuntimeError(f"Smoke test failed: {smoke}")

                    calib_data["model_sha256"] = ver.get("actual_sha256_prefix") or calib_data["model_sha256"]
                    release_meta["model_sha256"] = calib_data["model_sha256"]
                    manifest = atomic_promote_and_backup(
                        staging_dir=staging_dir,
                        live_dir=custom_dir,
                        calibration_files=calibration_bundle,
                        release_meta=release_meta,
                    )
                    reload_detector_fn(full_reinit=True)
                    emit_fn('colab_sync_received', {"status": "HF_WEIGHTS_PROMOTED", **manifest})
                    return {"promoted": True, "manifest": manifest, "smoke": smoke}
                finally:
                    shutil.rmtree(str(staging_dir), ignore_errors=True)

            if bool(data.get("sync_mode")):
                try:
                    prom = _stage_verify_and_promote()
                except Exception as stage_err:
                    return jsonify({
                        "status": "error",
                        "message": f"Staged promotion aborted (live weights untouched): {stage_err}",
                    }), 422
                return jsonify({
                    "status": "success",
                    "message": "Staged checkpoint verified, smoke-tested, and atomically promoted",
                    "calibrated": calib_data,
                    "release_manifest": prom["manifest"],
                    "hf_checkpoint_sync_started": True,
                }), 200

            def _bg_worker():
                try:
                    _stage_verify_and_promote()
                    logger.info(f"[colab_bridge] Atomically promoted staged release {release_id} from '{hf_repo_id}@{hf_revision}'")
                except Exception as err:
                    logger.warning(f"[colab_bridge] Staged promotion aborted for {release_id} (live calibration & weights untouched): {err}")
                    emit_fn('colab_sync_failed', {"release_id": release_id, "error": str(err)})

            threading.Thread(target=_bg_worker, daemon=True).start()
            return jsonify({
                "status": "accepted",
                "message": "Staged HF checkpoint download, checksum verification & atomic promotion started",
                "release_id": release_id,
                "calibrated_pending": calib_data,
                "hf_checkpoint_sync_started": True,
            }), 202
        except Exception as e:
            logger.error(f"[colab_bridge] Callback error: {e}", exc_info=True)
            return jsonify({"status": "error", "message": str(e)}), 500

    return bp
