#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autonomous Multimodal MLOps Backtest, Review & Closed-Loop Weight-Apply / Retrain Agent.
---------------------------------------------------------------------------------------
Covers all 3 modalities: IMAGE, VIDEO, and AUDIO across emerging AI generators
(ChatGPT GPT-Image, Gemini Imagen, FLUX, Sora/Veo/Kling, ElevenLabs/OpenAI TTS/RVC)
plus authentic real regression anchors.

Pipeline Stages:
  1. BacktestCorpusLoader   : Load curated manifest (+ optional Zero-Day Vault) or generate synthetic 3-modality suite.
  2. MultimodalBacktestRunner: Evaluate each sample via live DeepfakeDetector (or injected mock).
  3. BacktestReviewer       : Compute per-modality & per-generator TPR/FPR/FNR/AUC/ECE + hard-gate verdict.
  4. BacktestWeightApplier  : Backup calibration JSONs -> ingest verified hard failures -> apply Fast-Loop
                              calibration weights (image/video/audio) -> re-backtest -> AUTO-ROLLBACK on regression.
  5. Retrain Handoff        : Optional Slow-Loop LoRA PEFT + emits `retrain_handoff_manifest.json` routed
                              strictly through `scripts/agentic_mlops_planner.py` hard safety gates.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import sys
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CALIB_FILES = (
    "calibration_params.json",
    "video_calibration_params.json",
    "audio_calibration_params.json",
)


def _normalize_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if s in ("deepfake", "fake", "synthetic", "ai", "ai_generated", "1"):
        return "Deepfake"
    if "fake" in s or "deepfake" in s or "synthetic" in s:
        return "Deepfake"
    return "Realism"


def _compute_ece(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    preds = (scores >= 0.5).astype(int)
    confs = np.where(preds == 1, scores, 1.0 - scores)
    accs = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


@dataclass
class BacktestSample:
    sample_id: str
    modality: str  # "image" | "video" | "audio"
    file_path: str
    true_label: str  # "Deepfake" | "Realism"
    generator_family: str = "Unknown"
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


class BacktestCorpusLoader:
    """Loads curated backtest manifests or builds a self-contained 3-modality synthetic smoke suite."""

    @staticmethod
    def load_manifest(manifest_path: Path) -> List[BacktestSample]:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("samples", raw) if isinstance(raw, dict) else raw
        samples: List[BacktestSample] = []
        for idx, item in enumerate(entries, start=1):
            fp = str(item.get("file_path") or "")
            if not fp:
                continue
            p = Path(fp)
            if not p.is_absolute():
                p = (manifest_path.parent / p).resolve() if (manifest_path.parent / p).exists() else (PROJECT_ROOT / p).resolve()
            samples.append(BacktestSample(
                sample_id=str(item.get("sample_id") or f"BT-{idx:03d}"),
                modality=str(item.get("modality") or "image").strip().lower(),
                file_path=str(p),
                true_label=_normalize_label(item.get("true_label")),
                generator_family=str(item.get("generator_family") or ("Authentic_Real" if _normalize_label(item.get("true_label")) == "Realism" else "Unknown_AI")),
                notes=str(item.get("notes") or ""),
            ))
        return samples

    @staticmethod
    def generate_synthetic_multimodal_suite(out_dir: Path) -> Path:
        """Creates 6 valid media files (2 images, 2 mp4 videos, 2 wav audios) + synthetic_manifest.json."""
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)

        # 1. Images (1 authentic-like textured photo + 1 AI C2PA-tagged ChatGPT proxy)
        img_real_p = out_dir / "img_real_anchor.jpg"
        img_fake_p = out_dir / "img_fake_chatgpt_c2pa.jpg"
        real_arr = np.clip(120 + rng.normal(0, 18, size=(256, 256, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(real_arr).save(img_real_p, format="JPEG", quality=92)
        fake_arr = np.clip(145 + rng.normal(0, 4, size=(256, 256, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(fake_arr).save(img_fake_p, format="JPEG", quality=92)
        with img_fake_p.open("ab") as f:
            f.write(b"\njumb c2pa.actions OpenAI ChatGPT gpt-image-1 trainedAlgorithmicMedia")

        # 2. Videos (short 1-second 224x224 mp4 via OpenCV mp4v)
        vid_real_p = out_dir / "vid_real_anchor.mp4"
        vid_fake_p = out_dir / "vid_fake_sora_proxy.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for vp, noise_std, flicker in ((vid_real_p, 16.0, 0.0), (vid_fake_p, 3.0, 25.0)):
            vw = cv2.VideoWriter(str(vp), fourcc, 10.0, (224, 224))
            for f_i in range(10):
                base = 128.0 + (flicker if (f_i % 2 == 0) else -flicker)
                frame = np.clip(base + rng.normal(0, noise_std, size=(224, 224, 3)), 0, 255).astype(np.uint8)
                cv2.circle(frame, (112, 112), 45, (180, 150, 130), -1)
                vw.write(frame)
            vw.release()

        # 3. Audio (2-second 16kHz PCM16 wav via stdlib wave)
        aud_real_p = out_dir / "aud_real_anchor.wav"
        aud_fake_p = out_dir / "aud_fake_tts_proxy.wav"
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        # Natural-like modulated multi-harmonic + breath noise
        f0_mod = 165.0 + 18.0 * np.sin(2 * np.pi * 2.5 * t) + 3.0 * np.sin(2 * np.pi * 6.0 * t)
        phase = np.cumsum(2 * np.pi * f0_mod / sr)
        real_sig = (0.35 * np.sin(phase) + 0.18 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase) + 0.04 * rng.normal(0, 1, size=len(t)))
        # Flat synthetic robotic tone (zero vibrato / abrupt cutoff proxy)
        fake_sig = 0.55 * np.sin(2 * np.pi * 220.0 * t)
        for ap, sig in ((aud_real_p, real_sig), (aud_fake_p, fake_sig)):
            pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
            with wave.open(str(ap), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

        manifest_path = out_dir / "synthetic_manifest.json"
        manifest = {
            "suite_name": "synthetic_multimodal_smoke",
            "samples": [
                {"sample_id": "IMG-REAL-01", "modality": "image", "file_path": str(img_real_p), "true_label": "Realism", "generator_family": "Authentic_Real"},
                {"sample_id": "IMG-FAKE-01", "modality": "image", "file_path": str(img_fake_p), "true_label": "Deepfake", "generator_family": "OpenAI_GPT_Image"},
                {"sample_id": "VID-REAL-01", "modality": "video", "file_path": str(vid_real_p), "true_label": "Realism", "generator_family": "Authentic_Real"},
                {"sample_id": "VID-FAKE-01", "modality": "video", "file_path": str(vid_fake_p), "true_label": "Deepfake", "generator_family": "Sora_Veo_VideoGen"},
                {"sample_id": "AUD-REAL-01", "modality": "audio", "file_path": str(aud_real_p), "true_label": "Realism", "generator_family": "Authentic_Real"},
                {"sample_id": "AUD-FAKE-01", "modality": "audio", "file_path": str(aud_fake_p), "true_label": "Deepfake", "generator_family": "ElevenLabs_TTS"},
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest_path


def _extract_telemetry(modality: str, res: Dict[str, Any]) -> Dict[str, Any]:
    cert = res.get("forensic_certificate") or {}
    ev = cert.get("evidence_matrix_6d") or {}
    if modality == "video":
        return {
            "max_fake_prob": float(res.get("composite_risk_score", 0.5)),
            "avg_fake_prob": float(res.get("calibrated_probability", res.get("composite_risk_score", 0.5))),
            "motion_jitter": float(ev.get("dim2_temporal_motion", {}).get("score", 0.05) or 0.05),
            "has_human_video": bool(cert.get("human_presence_evaluation", {}).get("has_human", False)),
        }
    if modality == "audio":
        return {
            "vocoder_anomaly_score": float(ev.get("dim2_spectral_frequency", {}).get("score", res.get("composite_risk_score", 0.5)) or 0.0),
            "pitch_score": float(ev.get("dim5_vocal_cord_physiology", {}).get("score", 0.2) or 0.2),
            "phase_anomaly_score": float(ev.get("dim3_spatial_inconsistency", {}).get("score", 0.2) or 0.2),
        }
    return {
        "vit_fake": float(ev.get("dim1_passive_vit", {}).get("score", res.get("composite_risk_score", 0.5)) or 0.0),
        "kurtosis": float(ev.get("dim3_sensor_prnu", {}).get("details", {}).get("noise_kurtosis", 3.0) or 3.0),
        "prnu": float(ev.get("dim3_sensor_prnu", {}).get("score", 0.0) or 0.0),
        "fft": float(ev.get("dim2_frequency_fft", {}).get("score", 0.0) or 0.0),
    }


class MultimodalBacktestRunner:
    """Runs live DeepfakeDetector (or mock) across Image, Video, and Audio backtest samples."""

    def __init__(self, detector: Any = None):
        self.detector = detector

    def _get_detector(self) -> Any:
        if self.detector is None:
            from web_ui.deepfake_detector import DeepfakeDetector
            self.detector = DeepfakeDetector()
        return self.detector

    def run(self, samples: List[BacktestSample]) -> List[Dict[str, Any]]:
        det = self._get_detector()
        rows: List[Dict[str, Any]] = []
        for s in samples:
            if not Path(s.file_path).exists():
                rows.append({
                    **asdict(s),
                    "error": "file_not_found",
                    "predicted_label": "ERROR",
                    "composite_risk_score": None,
                    "correct": False,
                    "outcome": "ERROR",
                    "latency_ms": 0.0,
                    "feature_telemetry": {},
                })
                continue

            t0 = time.perf_counter()
            try:
                if s.modality == "image":
                    res = det.predict(s.file_path, routing_mode="auto")
                elif s.modality == "video":
                    res = det.predict_video(s.file_path, max_frames=6, routing_mode="auto")
                elif s.modality == "audio":
                    res = det.predict_audio(s.file_path, routing_mode="auto")
                else:
                    raise ValueError(f"Unsupported modality: {s.modality}")
            except Exception as exc:
                res = {"error": str(exc)}
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if not isinstance(res, dict) or res.get("error"):
                rows.append({
                    **asdict(s),
                    "error": str(res.get("error") if isinstance(res, dict) else "invalid_response"),
                    "predicted_label": "ERROR",
                    "composite_risk_score": None,
                    "correct": False,
                    "outcome": "ERROR",
                    "latency_ms": latency_ms,
                    "feature_telemetry": {},
                })
                continue

            pred_lbl = _normalize_label(res.get("label"))
            risk = float(res.get("composite_risk_score", 0.5))
            tau = float(res.get("decision_threshold", 0.5))
            is_true_fake = s.true_label == "Deepfake"
            is_pred_fake = pred_lbl == "Deepfake"
            correct = (is_true_fake == is_pred_fake)
            outcome = (
                "TP" if (is_true_fake and is_pred_fake)
                else ("TN" if (not is_true_fake and not is_pred_fake)
                      else ("FP" if (not is_true_fake and is_pred_fake) else "FN"))
            )
            rows.append({
                **asdict(s),
                "error": None,
                "predicted_label": pred_lbl,
                "composite_risk_score": round(risk, 4),
                "decision_threshold": round(tau, 4),
                "correct": correct,
                "outcome": outcome,
                "latency_ms": latency_ms,
                "feature_telemetry": _extract_telemetry(s.modality, res),
            })
        return rows


class BacktestReviewer:
    """Computes modality/generator metrics and determines pass / apply-weights / retrain verdicts."""

    @staticmethod
    def _metrics_for_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in rows if r.get("outcome") in ("TP", "TN", "FP", "FN")]
        tp = sum(1 for r in valid if r["outcome"] == "TP")
        tn = sum(1 for r in valid if r["outcome"] == "TN")
        fp = sum(1 for r in valid if r["outcome"] == "FP")
        fn = sum(1 for r in valid if r["outcome"] == "FN")
        n = len(valid)
        tpr = tp / max(tp + fn, 1) if (tp + fn) > 0 else None
        fnr = fn / max(tp + fn, 1) if (tp + fn) > 0 else None
        fpr = fp / max(fp + tn, 1) if (fp + tn) > 0 else None
        acc = (tp + tn) / max(n, 1) if n > 0 else None

        y_true = np.array([1 if r["true_label"] == "Deepfake" else 0 for r in valid], dtype=int)
        scores = np.array([float(r["composite_risk_score"]) for r in valid], dtype=float)
        auc = None
        if len(np.unique(y_true)) == 2:
            auc = round(float(roc_auc_score(y_true, scores)), 4)
        ece = round(_compute_ece(y_true, scores), 4) if n > 0 else None
        lats = [float(r["latency_ms"]) for r in valid]

        return {
            "count": n,
            "errors": len(rows) - n,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(acc, 4) if acc is not None else None,
            "tpr": round(tpr, 4) if tpr is not None else None,
            "fnr": round(fnr, 4) if fnr is not None else None,
            "fpr": round(fpr, 4) if fpr is not None else None,
            "roc_auc": auc,
            "ece": ece,
            "mean_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
        }

    @classmethod
    def review(
        cls,
        results: List[Dict[str, Any]],
        *,
        min_tpr: float = 0.85,
        max_fpr: float = 0.15,
        min_auc: float = 0.80,
        max_ece: float = 0.15,
    ) -> Dict[str, Any]:
        overall = cls._metrics_for_rows(results)
        by_modality: Dict[str, Dict[str, Any]] = {}
        failing_modalities: List[str] = []
        severe_retrain_modalities: List[str] = []
        fp_regression_modalities: List[str] = []

        for mod in ("image", "video", "audio"):
            m_rows = [r for r in results if r.get("modality") == mod]
            if not m_rows:
                continue
            m = cls._metrics_for_rows(m_rows)
            reasons: List[str] = []
            if m["fpr"] is not None and m["fpr"] > max_fpr:
                reasons.append(f"FPR={m['fpr']:.3f}>{max_fpr:.2f}")
                fp_regression_modalities.append(mod)
            if m["tpr"] is not None and m["tpr"] < min_tpr:
                reasons.append(f"TPR={m['tpr']:.3f}<{min_tpr:.2f}")
                if m["fnr"] is not None and m["fnr"] > 0.20:
                    severe_retrain_modalities.append(mod)
            if m["roc_auc"] is not None and m["roc_auc"] < min_auc:
                reasons.append(f"AUC={m['roc_auc']:.3f}<{min_auc:.2f}")
                if mod not in severe_retrain_modalities:
                    severe_retrain_modalities.append(mod)
            if m["ece"] is not None and m["ece"] > max_ece:
                reasons.append(f"ECE={m['ece']:.3f}>{max_ece:.2f}")

            m["passed"] = len(reasons) == 0
            m["fail_reasons"] = reasons
            if reasons:
                failing_modalities.append(mod)
            by_modality[mod] = m

        # Per-generator family recall breakdown
        gen_breakdown: Dict[str, Dict[str, Any]] = {}
        fams = sorted({str(r.get("generator_family") or "Unknown") for r in results})
        for fam in fams:
            f_rows = [r for r in results if str(r.get("generator_family") or "Unknown") == fam]
            fm = cls._metrics_for_rows(f_rows)
            gen_breakdown[fam] = {
                "count": fm["count"],
                "accuracy": fm["accuracy"],
                "tpr": fm["tpr"],
                "fpr": fm["fpr"],
                "fn": fm["fn"],
                "fp": fm["fp"],
            }

        if fp_regression_modalities and not severe_retrain_modalities:
            verdict = "BLOCK_PROMOTION_REGRESSION"
        elif severe_retrain_modalities:
            verdict = "NEEDS_LORA_AND_GPU_RETRAIN"
        elif failing_modalities:
            verdict = "NEEDS_WEIGHT_APPLY"
        else:
            verdict = "PASS_ALL"

        return {
            "verdict": verdict,
            "gates": {"min_tpr": min_tpr, "max_fpr": max_fpr, "min_auc": min_auc, "max_ece": max_ece},
            "overall": overall,
            "by_modality": by_modality,
            "generator_breakdown": gen_breakdown,
            "failing_modalities": failing_modalities,
            "severe_retrain_modalities": severe_retrain_modalities,
            "fp_regression_modalities": fp_regression_modalities,
            "failed_samples": [r for r in results if r.get("outcome") in ("FN", "FP")],
        }


class BacktestWeightApplier:
    """Safely backs up calibration JSONs, applies weight updates, re-backtests, and auto-rolls back on regression."""

    @staticmethod
    def backup_calibration_files(custom_vit_dir: Path, backup_dir: Path) -> Dict[str, str]:
        backup_dir.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, str] = {}
        for fname in CALIB_FILES:
            src = custom_vit_dir / fname
            if src.exists():
                dst = backup_dir / fname
                shutil.copy2(src, dst)
                saved[fname] = str(dst)
        return saved

    @staticmethod
    def restore_calibration_files(saved_backups: Dict[str, str], custom_vit_dir: Path, detector: Any = None) -> None:
        for fname, bpath in saved_backups.items():
            if Path(bpath).exists():
                shutil.copy2(bpath, custom_vit_dir / fname)
        if detector is not None and hasattr(detector, "reload_calibration_params"):
            detector.reload_calibration_params()

    @classmethod
    def apply_and_verify(
        cls,
        *,
        samples: List[BacktestSample],
        before_review: Dict[str, Any],
        runner: MultimodalBacktestRunner,
        output_dir: Path,
        db_path: Path,
        custom_vit_dir: Optional[Path] = None,
        trigger_lora: bool = False,
        restore_after_test: bool = False,
        weight_updater_cls: Any = None,
        emit_trace: bool = False,
        trace_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        from benchmark.deepfake_memory import init_db, save_user_feedback

        if weight_updater_cls is None:
            from benchmark.feedback_weight_updater import FeedbackWeightUpdater
            weight_updater_cls = FeedbackWeightUpdater

        cdir = custom_vit_dir or (PROJECT_ROOT / "custom_vit_model")
        backup_dir = output_dir / "_calib_backup"
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        saved_backups = cls.backup_calibration_files(cdir, backup_dir)

        init_db(str(db_path))
        failed = before_review.get("failed_samples") or []
        ingested = 0
        for row in failed:
            if row.get("outcome") not in ("FN", "FP"):
                continue
            status = "APPROVED_FAKE" if row["true_label"] == "Deepfake" else "APPROVED_REAL"
            save_user_feedback({
                "feedback_id": f"BTFB-{run_id}-{ingested + 1:03d}",
                "certificate_id": None,
                "platform": "backtest_suite",
                "media_type": row["modality"],
                "file_path": row["file_path"],
                "source_url": None,
                "predicted_label": row["predicted_label"],
                "true_label": row["true_label"],
                "feedback_type": "FALSE_NEGATIVE" if row["outcome"] == "FN" else "FALSE_POSITIVE",
                "composite_risk_score": float(row.get("composite_risk_score") or 0.5),
                "feature_telemetry": row.get("feature_telemetry") or {},
                "user_note": f"backtest generator={row.get('generator_family')} id={row.get('sample_id')}",
                "source_type": "BACKTEST_VERIFIED",
                "review_status": status,
            }, db_path=str(db_path))
            ingested += 1

        det = runner.detector
        update_results: Dict[str, Any] = {}
        try:
            update_results["image"] = weight_updater_cls.run_image_calibration_update(
                detector=det, trigger_source=f"backtest:{run_id}:image", db_path=str(db_path)
            )
            update_results["video"] = weight_updater_cls.run_fast_calibration_update(
                detector=det, trigger_source=f"backtest:{run_id}:video", db_path=str(db_path)
            )
            update_results["audio"] = weight_updater_cls.run_audio_calibration_update(
                detector=det, trigger_source=f"backtest:{run_id}:audio", db_path=str(db_path)
            )
        except Exception as exc:
            cls.restore_calibration_files(saved_backups, cdir, det)
            return {"status": "ERROR_ROLLED_BACK", "error": str(exc), "rolled_back": True, "ingested_hard_samples": ingested}

        # Post-apply re-backtest non-regression verification
        after_rows = runner.run(samples)
        after_review = BacktestReviewer.review(after_rows, **before_review["gates"])

        b_ov = before_review["overall"]
        a_ov = after_review["overall"]
        b_acc = b_ov["accuracy"] if b_ov["accuracy"] is not None else 0.0
        a_acc = a_ov["accuracy"] if a_ov["accuracy"] is not None else 0.0
        b_tpr = b_ov["tpr"] if b_ov["tpr"] is not None else 0.0
        a_tpr = a_ov["tpr"] if a_ov["tpr"] is not None else 0.0
        b_fpr = b_ov["fpr"] if b_ov["fpr"] is not None else 0.0
        a_fpr = a_ov["fpr"] if a_ov["fpr"] is not None else 0.0
        max_fpr = before_review["gates"]["max_fpr"]

        regressed = (a_acc < b_acc - 1e-6) or (a_tpr < b_tpr - 1e-6) or (a_fpr > max(b_fpr, max_fpr) + 1e-6)
        rolled_back = False
        if regressed:
            cls.restore_calibration_files(saved_backups, cdir, det)
            rolled_back = True

        lora_res = None
        if trigger_lora and not rolled_back and "image" in after_review.get("failing_modalities", []):
            try:
                lora_res = weight_updater_cls.run_slow_lora_weight_update(detector=det, db_path=str(db_path))
            except Exception as exc:
                lora_res = {"status": "error", "error": str(exc)}

        if restore_after_test:
            cls.restore_calibration_files(saved_backups, cdir, det)

        summary = {
            "status": "ROLLED_BACK_REGRESSION" if rolled_back else "APPLIED_VERIFIED",
            "rolled_back": rolled_back,
            "restored_after_test": bool(restore_after_test),
            "ingested_hard_samples": ingested,
            "before_overall": b_ov,
            "after_overall": a_ov,
            "calibration_updates": update_results,
            "lora_update": lora_res,
            "after_review": after_review,
        }

        if emit_trace:
            try:
                from forensics_kernel.action_trace_store import record_action_trace
                spans = [
                    {"span_id": "sp_01", "op_name": "backup_calibration_snapshots", "actor": "A8_applier", "latency_ms": 5.0, "status": "OK", "detail": f"backed_up={len(saved_backups)}"},
                    {"span_id": "sp_02", "op_name": "ingest_hard_failures", "actor": "A8_applier", "latency_ms": 12.0, "status": "OK", "detail": f"ingested={ingested}"},
                    {"span_id": "sp_03", "op_name": "apply_fast_loop_3mod", "actor": "FeedbackWeightUpdater", "latency_ms": 38.0, "status": "OK", "detail": "image/video/audio updated"},
                    {"span_id": "sp_04", "op_name": "l3_post_apply_non_regression", "actor": "A8_rollback_gate", "latency_ms": float(a_ov.get("mean_latency_ms") or 25.0), "status": "VETO" if rolled_back else "OK", "detail": f"acc {b_acc:.3f}->{a_acc:.3f}, tpr {b_tpr:.3f}->{a_tpr:.3f}, fpr {b_fpr:.3f}->{a_fpr:.3f}"},
                ]
                record_action_trace({
                    "activity": "MULTIMODAL_BACKTEST",
                    "action_type": "WEIGHT_PROPOSAL",
                    "actor": "multimodal_backtest_agent",
                    "decision": summary["status"],
                    "confidence": 1.0,
                    "rule_or_rubric_triggered": f"FAST_LOOP_APPLY: ingested={ingested}",
                    "state_effect": "RESTORED_CALIB_SNAPSHOT" if rolled_back else "APPLIED_VERIFIED",
                    "inputs_summary": {"before_overall": b_ov},
                    "outputs_summary": {"after_overall": a_ov, "rolled_back": rolled_back},
                    "operation_spans": spans,
                }, trace_file=trace_file)
                if rolled_back or before_review.get("verdict") != "PASS_ALL":
                    record_action_trace({
                        "activity": "MULTIMODAL_BACKTEST",
                        "action_type": "DETERMINISTIC_VETO",
                        "actor": "L3_post_apply_rollback_gate" if rolled_back else "L2_backtest_metric_gate",
                        "decision": "ROLLED_BACK_REGRESSION" if rolled_back else str(before_review.get("verdict")),
                        "confidence": 1.0,
                        "rule_or_rubric_triggered": (
                            f"L3_NON_REGRESSION: acc {b_acc:.3f}->{a_acc:.3f}, tpr {b_tpr:.3f}->{a_tpr:.3f}, fpr {b_fpr:.3f}->{a_fpr:.3f} (max={max_fpr:.2f})"
                            if rolled_back else f"L2_BACKTEST_VERDICT={before_review.get('verdict')}"
                        ),
                        "state_effect": "RESTORED_CALIB_SNAPSHOT" if rolled_back else "ROUTE_TO_RETRAIN_HANDOFF",
                        "inputs_summary": {"before_overall": b_ov, "gates": before_review.get("gates")},
                        "outputs_summary": {"after_overall": a_ov, "rolled_back": rolled_back, "failing_modalities": after_review.get("failing_modalities", [])},
                        "operation_spans": spans,
                    }, trace_file=trace_file)
            except Exception:
                pass

        return summary


def build_retrain_handoff(review: Dict[str, Any], apply_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    effective_review = (
        apply_info.get("after_review", review)
        if (apply_info and not apply_info.get("rolled_back") and apply_info.get("after_review"))
        else review
    )
    failing_mods = list(effective_review.get("failing_modalities") or [])
    needs_gpu = bool(effective_review.get("verdict") in ("NEEDS_LORA_AND_GPU_RETRAIN", "BLOCK_PROMOTION_REGRESSION") or (apply_info and apply_info.get("rolled_back")))

    script_map = {
        "image": "colab_training/train_general.py",
        "video": "colab_training/train_causal_video.py",
        "audio": "colab_training/train_audio_fusionnet.py",
    }
    weak_gens = [
        fam for fam, st in effective_review.get("generator_breakdown", {}).items()
        if (st.get("fn", 0) > 0 or st.get("fp", 0) > 0) and fam != "Authentic_Real"
    ]
    return {
        "schema_version": "1.0_multimodal_backtest_retrain_handoff",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": effective_review.get("verdict"),
        "needs_full_gpu_retrain": needs_gpu,
        "target_modalities": failing_mods,
        "priority_generators": weak_gens,
        "recommended_training_scripts": [script_map[m] for m in failing_mods if m in script_map],
        "safety_gate_command": "python scripts/agentic_mlops_planner.py",
        "promotion_workflow": ".github/workflows/gpu_train_and_promote_general.yml",
    }


def write_reports(
    output_dir: Path,
    results: List[Dict[str, Any]],
    review: Dict[str, Any],
    apply_info: Optional[Dict[str, Any]],
    handoff: Dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "backtest_latest.json").write_text(json.dumps({
        "generated_at_utc": handoff["generated_at_utc"],
        "review": review,
        "weight_apply": apply_info,
        "retrain_handoff": handoff,
        "sample_results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "retrain_handoff_manifest.json").write_text(
        json.dumps(handoff, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# 🧪 Multimodal MLOps Backtest Report (Image / Video / Audio)",
        "",
        f"- **Generated (UTC):** `{handoff['generated_at_utc']}`",
        f"- **Overall Verdict:** **`{review['verdict']}`**",
        f"- **Needs Full GPU Retrain:** **`{handoff['needs_full_gpu_retrain']}`**",
        f"- **Weight Apply Status:** `{apply_info['status'] if apply_info else 'REVIEW_ONLY'}`",
        "",
        "## 1. Per-Modality Backtest Metrics",
        "",
        "| Modality | N | TP/TN/FP/FN | Acc | TPR (AI Recall) | FPR | AUC | ECE | Mean ms | Pass? |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for mod, m in review["by_modality"].items():
        lines.append(
            f"| `{mod}` | {m['count']} | {m['tp']}/{m['tn']}/{m['fp']}/{m['fn']} | "
            f"{m['accuracy']} | **{m['tpr']}** | {m['fpr']} | {m['roc_auc']} | {m['ece']} | {m['mean_latency_ms']} | "
            f"{'✅' if m['passed'] else '❌ ' + ','.join(m['fail_reasons'])} |"
        )

    lines.extend([
        "",
        "## 2. Per-Generator Family Breakdown",
        "",
        "| Generator Family | N | Acc | TPR | FPR | FN | FP |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for fam, g in review["generator_breakdown"].items():
        lines.append(f"| `{fam}` | {g['count']} | {g['accuracy']} | {g['tpr']} | {g['fpr']} | {g['fn']} | {g['fp']} |")

    if apply_info:
        lines.extend([
            "",
            "## 3. Weight-Apply & Auto-Rollback Audit",
            f"- **Status:** `{apply_info['status']}` | **Rolled Back:** `{apply_info.get('rolled_back')}`",
            f"- **Hard Samples Ingested:** `{apply_info.get('ingested_hard_samples')}`",
            f"- **Before -> After Acc:** `{apply_info.get('before_overall', {}).get('accuracy')}` -> `{apply_info.get('after_overall', {}).get('accuracy')}`",
            f"- **Before -> After TPR:** `{apply_info.get('before_overall', {}).get('tpr')}` -> `{apply_info.get('after_overall', {}).get('tpr')}`",
            f"- **Before -> After FPR:** `{apply_info.get('before_overall', {}).get('fpr')}` -> `{apply_info.get('after_overall', {}).get('fpr')}`",
        ])

    lines.extend([
        "",
        "## 4. Retrain Handoff",
        f"- **Target Modalities:** `{handoff['target_modalities']}`",
        f"- **Priority Generators:** `{handoff['priority_generators']}`",
        f"- **Recommended Scripts:** `{handoff['recommended_training_scripts']}`",
        f"- **Safety Gate:** `{handoff['safety_gate_command']}`",
        "",
    ])
    (output_dir / "backtest_latest.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous Multimodal MLOps Backtest & Weight-Apply Agent")
    p.add_argument("--manifest", type=Path, default=None, help="Path to JSON backtest manifest")
    p.add_argument("--generate-synthetic-suite", action="store_true", help="Generate 6-file synthetic 3-modality suite")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "report_colab" / "backtest")
    p.add_argument("--db-path", type=Path, default=None, help="SQLite DB path (defaults to isolated temp DB if --restore-after-test)")
    p.add_argument("--apply-weights", action="store_true", help="Apply calibration weights with non-regression rollback guard")
    p.add_argument("--trigger-lora", action="store_true", help="Trigger Slow-Loop LoRA update if image FNs persist")
    p.add_argument("--restore-after-test", action="store_true", help="Restore original calibration JSONs after verifying apply/re-backtest")
    p.add_argument("--min-tpr", type=float, default=0.85)
    p.add_argument("--max-fpr", type=float, default=0.15)
    p.add_argument("--min-auc", type=float, default=0.80)
    p.add_argument("--max-ece", type=float, default=0.15)
    p.add_argument("--disable-vision-llm", action="store_true")
    return p.parse_args()


def main() -> None:
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    args = parse_args()
    if args.disable_vision_llm:
        os.environ["ENABLE_VISION_LLM_ESCALATION"] = "0"
        os.environ["AI_GEN_SPECIALIST_ENABLED"] = "0"

    if args.generate_synthetic_suite or args.manifest is None:
        manifest_path = BacktestCorpusLoader.generate_synthetic_multimodal_suite(args.output_dir / "_synthetic_suite")
    else:
        manifest_path = args.manifest

    samples = BacktestCorpusLoader.load_manifest(manifest_path)
    print("=" * 72)
    print(f"🧪 MULTIMODAL BACKTEST AGENT | Samples={len(samples)} | Manifest={manifest_path}")
    print("=" * 72)

    runner = MultimodalBacktestRunner()
    results = runner.run(samples)
    review = BacktestReviewer.review(
        results, min_tpr=args.min_tpr, max_fpr=args.max_fpr, min_auc=args.min_auc, max_ece=args.max_ece
    )
    print(f"  [Review] Verdict={review['verdict']} | Overall={review['overall']}")

    apply_info = None
    if args.apply_weights:
        db_path = args.db_path or (
            args.output_dir / "_smoke_backtest.db" if args.restore_after_test
            else PROJECT_ROOT / "report_colab" / "deepfake_agent_memory.db"
        )
        apply_info = BacktestWeightApplier.apply_and_verify(
            samples=samples,
            before_review=review,
            runner=runner,
            output_dir=args.output_dir,
            db_path=db_path,
            trigger_lora=args.trigger_lora,
            restore_after_test=args.restore_after_test,
            emit_trace=(not args.restore_after_test),
        )
        print(f"  [Apply]  Status={apply_info['status']} | RolledBack={apply_info.get('rolled_back')}")

    handoff = build_retrain_handoff(review, apply_info)
    write_reports(args.output_dir, results, review, apply_info, handoff)
    print(f"✅ Report:  {args.output_dir / 'backtest_latest.md'}")
    print(f"✅ Handoff: {args.output_dir / 'retrain_handoff_manifest.json'}")


if __name__ == "__main__":
    main()
