# -*- coding: utf-8 -*-
"""Unit & integration tests for MultimodalBacktestAgent (Image, Video, Audio + Auto-Rollback)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.multimodal_backtest_agent import (
    BacktestCorpusLoader,
    BacktestReviewer,
    BacktestSample,
    BacktestWeightApplier,
    MultimodalBacktestRunner,
    build_retrain_handoff,
)


class _MockDetector:
    def __init__(self, image_score: float = 0.90, video_score: float = 0.88, audio_score: float = 0.86, real_score: float = 0.12):
        self.image_score = image_score
        self.video_score = video_score
        self.audio_score = audio_score
        self.real_score = real_score
        self.reloaded = 0

    def reload_calibration_params(self) -> None:
        self.reloaded += 1

    def _resp(self, path: str, fake_score: float) -> Dict[str, Any]:
        is_fake = "fake" in Path(path).name.lower()
        score = fake_score if is_fake else self.real_score
        return {
            "label": "Deepfake" if score >= 0.5 else "Realism",
            "composite_risk_score": score,
            "decision_threshold": 0.5,
            "forensic_certificate": {"evidence_matrix_6d": {}},
        }

    def predict(self, path: str, **_kw) -> Dict[str, Any]:
        return self._resp(path, self.image_score)

    def predict_video(self, path: str, **_kw) -> Dict[str, Any]:
        return self._resp(path, self.video_score)

    def predict_audio(self, path: str, **_kw) -> Dict[str, Any]:
        return self._resp(path, self.audio_score)


def test_synthetic_multimodal_suite_and_review_pass(tmp_path: Path) -> None:
    manifest_p = BacktestCorpusLoader.generate_synthetic_multimodal_suite(tmp_path / "suite")
    samples = BacktestCorpusLoader.load_manifest(manifest_p)
    assert len(samples) == 6
    assert {s.modality for s in samples} == {"image", "video", "audio"}
    for s in samples:
        assert Path(s.file_path).exists() and Path(s.file_path).stat().st_size > 0

    runner = MultimodalBacktestRunner(detector=_MockDetector())
    rows = runner.run(samples)
    rev = BacktestReviewer.review(rows)
    assert rev["verdict"] == "PASS_ALL"
    assert rev["overall"]["tpr"] == 1.0
    assert rev["overall"]["fpr"] == 0.0
    assert rev["overall"]["roc_auc"] == 1.0


def test_reviewer_flags_retrain_and_regression() -> None:
    # Severe FN on new generator -> NEEDS_LORA_AND_GPU_RETRAIN
    fn_rows = [
        {"sample_id": "1", "modality": "image", "generator_family": "OpenAI_GPT_Image", "true_label": "Deepfake", "predicted_label": "Realism", "composite_risk_score": 0.20, "outcome": "FN", "latency_ms": 10},
        {"sample_id": "2", "modality": "image", "generator_family": "Authentic_Real", "true_label": "Realism", "predicted_label": "Realism", "composite_risk_score": 0.10, "outcome": "TN", "latency_ms": 10},
    ]
    rev_fn = BacktestReviewer.review(fn_rows)
    assert rev_fn["verdict"] == "NEEDS_LORA_AND_GPU_RETRAIN"
    handoff = build_retrain_handoff(rev_fn, None)
    assert handoff["needs_full_gpu_retrain"] is True
    assert "image" in handoff["target_modalities"]

    # High FPR on real anchor -> BLOCK_PROMOTION_REGRESSION
    fp_rows = [
        {"sample_id": "1", "modality": "audio", "generator_family": "ElevenLabs_TTS", "true_label": "Deepfake", "predicted_label": "Deepfake", "composite_risk_score": 0.90, "outcome": "TP", "latency_ms": 10},
        {"sample_id": "2", "modality": "audio", "generator_family": "Authentic_Real", "true_label": "Realism", "predicted_label": "Deepfake", "composite_risk_score": 0.80, "outcome": "FP", "latency_ms": 10},
    ]
    rev_fp = BacktestReviewer.review(fp_rows)
    assert rev_fp["verdict"] == "BLOCK_PROMOTION_REGRESSION"


def test_weight_apply_auto_rollback_on_regression(tmp_path: Path) -> None:
    manifest_p = BacktestCorpusLoader.generate_synthetic_multimodal_suite(tmp_path / "suite")
    samples = BacktestCorpusLoader.load_manifest(manifest_p)
    fake_cdir = tmp_path / "custom_vit_model"
    fake_cdir.mkdir()
    calib_file = fake_cdir / "calibration_params.json"
    calib_file.write_text(json.dumps({"optimal_threshold_tau": 0.8118}), encoding="utf-8")

    det = _MockDetector(image_score=0.90, video_score=0.88, audio_score=0.86, real_score=0.10)
    runner = MultimodalBacktestRunner(detector=det)
    before = BacktestReviewer.review(runner.run(samples))

    class _BadUpdater:
        @staticmethod
        def run_image_calibration_update(detector=None, **_kw):
            # Simulate a bad update that degrades real photo scores (causes FP regression!)
            calib_file.write_text(json.dumps({"optimal_threshold_tau": 0.45}), encoding="utf-8")
            if detector is not None:
                detector.real_score = 0.95
            return {"status": "updated", "accepted": True}

        @staticmethod
        def run_fast_calibration_update(**_kw):
            return {"status": "skipped"}

        @staticmethod
        def run_audio_calibration_update(**_kw):
            return {"status": "skipped"}

    res = BacktestWeightApplier.apply_and_verify(
        samples=samples,
        before_review=before,
        runner=runner,
        output_dir=tmp_path / "out",
        db_path=tmp_path / "bt.db",
        custom_vit_dir=fake_cdir,
        weight_updater_cls=_BadUpdater,
    )
    assert res["rolled_back"] is True
    assert res["status"] == "ROLLED_BACK_REGRESSION"
    # Backup must be restored cleanly!
    restored = json.loads(calib_file.read_text(encoding="utf-8"))
    assert restored["optimal_threshold_tau"] == 0.8118
    assert det.reloaded >= 1
