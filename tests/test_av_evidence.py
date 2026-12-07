import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch

from benchmark.compare_audio_scores import compare, read_scores
from forensics_kernel.lipsync_engine import LipSyncTemporalAnalyzer
from web_ui.deepfake_detector import DeepfakeDetector


class TestAudioWindows(unittest.TestCase):
    def setUp(self):
        self.detector = DeepfakeDetector.__new__(DeepfakeDetector)
        self.detector.device = "cpu"
        self.detector._audio_neural_model = mock.Mock()
        self.detector._audio_neural_model.config.id2label = {0: "real", 1: "fake"}
        self.detector._audio_neural_model.side_effect = lambda x: SimpleNamespace(
            logits=torch.stack([1 - x.mean(), x.mean()]).reshape(1, 2))
        self.detector._audio_feature_extractor = lambda signal, **kw: {"x": torch.from_numpy(signal)}
        self.env = mock.patch.dict(os.environ, ENABLE_NEURAL_AUDIO_MODEL="1")
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_short_and_exact_boundary(self):
        for seconds, count in [(1, 1), (10, 1), (20, 2)]:
            with self.subTest(seconds=seconds):
                info = {}
                p = self.detector._predict_neural_audio(np.zeros(seconds * 8000, np.float32), 8000, info)
                self.assertAlmostEqual(p, 1 / (1 + np.exp(1)), places=5)
                self.assertEqual((info["count"], info["covered_seconds"]), (count, seconds))

    def test_late_signal_and_partial_window(self):
        y = np.repeat(np.array([0, 0, 1], dtype=np.float32), [160000, 160000, 80000])
        info = {}
        p = self.detector._predict_neural_audio(y, 16000, info)
        expected = (20 / (1 + np.exp(1)) + 5 * 0.5) / 25
        self.assertAlmostEqual(p, expected, places=6)
        self.assertEqual((info["peak_start_sec"], info["peak_end_sec"]), (15, 25))
        self.assertEqual(info["count"], 3)

    def test_unmapped_or_failed_model_does_not_publish_partial_evidence(self):
        y = np.zeros(11 * 16000, dtype=np.float32)
        info = {}
        self.detector._audio_neural_model.config.id2label = {0: "LABEL_0", 1: "LABEL_1"}
        self.assertIsNone(self.detector._predict_neural_audio(y, 16000, info))
        self.detector._audio_neural_model.config.id2label = {0: "fake", 1: "real"}
        self.detector._audio_neural_model.side_effect = [
            SimpleNamespace(logits=torch.zeros(1, 2)), ValueError("unavailable window")]
        self.assertIsNone(self.detector._predict_neural_audio(y, 16000, info))
        self.assertEqual(info, {})


class TestVideoEvidence(unittest.TestCase):
    def test_single_frame_flat_frames_and_textured_frames(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "video.avi"
            path.touch()
            textured = np.repeat(np.arange(64, dtype=np.uint8)[None, :, None], 64, axis=0).repeat(3, axis=2)
            flat = np.zeros_like(textured)
            for frames, status in [([textured], "INSUFFICIENT_FRAMES"), ([flat, flat], "INSUFFICIENT_TEXTURE"),
                                   ([textured, textured], "OK")]:
                with self.subTest(status=status):
                    cap = mock.Mock()
                    cap.get.return_value = len(frames)
                    cap.read.side_effect = [(True, frame) for frame in frames]
                    with mock.patch.object(cv2, "VideoCapture", return_value=cap):
                        result = LipSyncTemporalAnalyzer().analyze(path)
                    cap.release.assert_called_once()
                    self.assertEqual(result["status"], status)
                    self.assertEqual(result["visual_roi_continuity"], 1.0 if status == "OK" else None)
                    self.assertEqual(result["av_sync_status"], "NOT_MEASURED")
                    for key in ("is_synchronized", "lipsync_desync", "df26_lipsync_correlation"):
                        self.assertIsNone(result[key])


class TestPairedScores(unittest.TestCase):
    def test_polarity_id_alignment_and_ties(self):
        samples = [{"sample_id": "r", "true_label": "Realism"}, {"sample_id": "f", "true_label": "Deepfake"}]
        with tempfile.TemporaryDirectory() as td:
            score_path = Path(td) / "scores.csv"
            score_path.write_text("sample_id,score\nf,0.2\nr,0.8\n", encoding="utf-8")
            candidate = read_scores(score_path, higher_real=True)
        result = compare(samples, {"r": 0.3, "f": 0.3}, candidate)
        self.assertEqual(result["baseline"], {"auroc": 0.5, "eer": 0.5})
        self.assertEqual(result["candidate"], {"auroc": 1.0, "eer": 0.0})
        with self.assertRaisesRegex(ValueError, "missing 1"):
            compare(samples, {"r": 0.3}, candidate)
