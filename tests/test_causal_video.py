import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from colab_training import train_causal_video as training
from forensics_kernel.causal_video import CausalVisualTCN, VisualCandidate, read_video, score_observations


def fixture(root):
    rows = []
    for i, split in enumerate(("train", "dev", "calibration", "test")):
        for fake in (False, True):
            key = f"{split}-{int(fake)}"
            path = root / (key + ".avi")
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (64, 64))
            if not writer.isOpened():
                raise RuntimeError("OpenCV MJPG encoder unavailable")
            try:
                for j in range(24):
                    frame = np.full((64, 64, 3), (30 + 20*i, 90, 100), np.uint8)
                    color = (245, 20, 40) if fake and 4 <= j < 16 else (20, 30, 150)
                    cv2.rectangle(frame, (j, 9), (j+25, 55), color, -1)
                    writer.write(frame)
            finally:
                writer.release()
            rows.append(dict(clip_id=key, source_id=key, session_id=key, account_id=split,
                             speaker_ids=[], sha256=training.file_hash(path), file_path=path.name,
                             platform="fixture", label_source="fixture generation log", data_kind="smoke",
                             split=split, duration_sec=6.0, generator_family=split if fake else None,
                             audio_label="unknown", visual_label="fake" if fake else "real",
                             visual_segments=[[1, 4]] if fake else []))
    path = root / "fixture.jsonl"
    write_rows(path, rows)
    return path, rows


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_cli(*args):
    output = io.StringIO()
    with patch("sys.argv", ["train_causal_video", *map(str, args)]), redirect_stdout(output):
        training.main()
    return json.loads(output.getvalue())


class TestCausalVideo(unittest.TestCase):
    def test_future_frames_and_gaps(self):
        model = CausalVisualTCN().eval()
        rng = np.random.default_rng(8)
        x = rng.normal(size=(25, 64)).astype("float32")
        times = np.arange(25) * 0.5
        original = score_observations(model, times, x)
        x[14:] *= -5
        changed = score_observations(model, times, x)
        np.testing.assert_allclose(original[:14], changed[:14], atol=1e-6)
        rolling = score_observations(model, times[7:14], x[7:14])
        self.assertAlmostEqual(rolling[-1], original[13], places=6)
        times[14:] += 2.0
        self.assertTrue(np.isnan(score_observations(model, times, x)[14]))

    def test_manifest_rejects_leakage_and_false_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            path, rows = fixture(Path(td))
            for change, pattern in [
                ({"source_id": rows[0]["source_id"]}, "crosses splits"),
                ({"account_id": rows[0]["account_id"]}, "crosses splits"),
                ({"data_kind": "empirical"}, "Separate empirical"),
                ({"sha256": "0" * 64}, "SHA-256 mismatch"),
                ({"visual_label": "real"}, "disagree"),
            ]:
                with self.subTest(change=change):
                    write_rows(path, [*rows[:-1], {**rows[-1], **change}])
                    with self.assertRaisesRegex(ValueError, pattern):
                        training.read_manifest(path)

    def test_train_calibrate_reload_and_locked_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path, rows = fixture(root)
            inventory = run_cli("validate", path)["inventory"]["train"]
            self.assertEqual(inventory["sources"], 2)
            self.assertEqual(inventory["visual_audio_labels"], {"real/unknown": 1, "fake/unknown": 1})
            ckpt = root / "candidate.pt"
            report = run_cli("train", path, "--checkpoint", ckpt, "--epochs", 1,
                             "--holdout-generator", "test")
            candidate = VisualCandidate(ckpt)
            self.assertEqual(report["checkpoint_sha256"], candidate.sha256)
            self.assertEqual(candidate.data_kind, "smoke")
            self.assertEqual(report["calibration"]["events"], 1)
            test = run_cli("evaluate", path, "--checkpoint", ckpt)["test"]
            self.assertEqual((test["clips"], test["events"]), (2, 1))
            self.assertAlmostEqual(test["clean_hours"], 6 / 3600)
            times, features = read_video(root / rows[-1]["file_path"])
            evidence = candidate.summarize(times, features)
            self.assertEqual(evidence["status"], "SCORED")
            self.assertEqual(evidence["total_observations"], 12)
            self.assertEqual(candidate.summarize(times[:1], features[:1], live=True)["status"], "INSUFFICIENT_EVIDENCE")

    def test_event_denominators_and_repeated_alerts(self):
        times = np.arange(7) * 0.5
        preds = [
            ({"spans": [], "duration_sec": 3600}, times, np.array([np.nan, .9, .8, .1, .9, .1, .0])),
            ({"spans": [[0.5, 1.5], [2, 3]], "duration_sec": 4}, times,
             np.array([np.nan, .1, .9, .0, .1, .2, .1])),
        ]
        result = training.event_metrics(preds, .7)
        self.assertEqual(result["false_alerts_per_hour"], 2)
        self.assertEqual(result["missed_events"], 1)
        self.assertEqual(result["recall_2s"], 0.5)
        self.assertEqual(result["detected_delay_p50_s"], 0.5)
