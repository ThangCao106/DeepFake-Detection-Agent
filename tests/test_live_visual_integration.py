"""Run the real Flask application in an isolated process (it patches sockets at import)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def exercise():
    import base64
    from unittest.mock import patch

    sys.path.insert(0, str(ROOT))
    from web_ui import app as web
    import cv2
    from colab_training.temporal_mil_video import train_temporal_mil_model
    from forensics_kernel.causal_video import read_video
    from test_causal_video import fixture, run_cli

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        manifest, rows = fixture(root)
        checkpoint = root / "tcn.pt"
        run_cli("train", manifest, "--checkpoint", checkpoint, "--epochs", 1)
        mil = train_temporal_mil_model(epochs=1, output_dir=td, manifest_path=manifest)
        assert mil["data_kind"] == "smoke" and mil["sample_count"] == 4
        with patch.dict(os.environ, DEEPTRACE_CAUSAL_VIDEO_CHECKPOINT=str(checkpoint)):
            detector = web.get_shared_detector()
        with patch.object(detector, "custom_dir", root):
            assert detector._load_video_temporal_mil()

        media = root / rows[-1]["file_path"]
        times, x = read_video(media)
        expected = detector.visual_candidate.summarize(times, x, live=True)
        frames = []
        cap = cv2.VideoCapture(str(media))
        try:
            for t in times[-7:]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * 4))  # fixture is encoded at 4 FPS
                ok, frame = cap.read()
                assert ok
                ok, buf = cv2.imencode(".png", frame)
                assert ok
                frames.append({"time_sec": float(t), "image_base64": base64.b64encode(buf).decode()})
        finally:
            cap.release()
        client = web.app.test_client()
        for url in ("/api/live-stream-audit/window", "/dfagent/api/live-stream-audit/window"):
            response = client.post(url, json={"frames": frames})
            assert response.status_code == 200, response.data
            assert abs(response.json["score"] - expected["score"]) < 1e-6
        face_window = client.post(url, json={"frames": frames[:1], "routing_mode": "call"})
        assert face_window.status_code == 200, face_window.data
        assert face_window.json["label"] == "INSUFFICIENT_EVIDENCE"
        assert "forensic_certificate" not in face_window.json
        recording = client.post("/api/analyze", json={"filepath": str(media), "routing_mode": "live",
                                                       "source_url": "fixture", "language": "vi"})
        assert recording.status_code == 200, recording.data
        result = recording.json["detection_result"]
        assert result["analysis_mode"] == "LIVE_FACE_REGIONS" and result["source_url"] == "fixture"
        assert recording.json["explanation"] == result["summary"]
        assert "forensic_certificate" not in result and "confidence" not in result
        assert client.post(url, json={"frames": frames[::-1]}).status_code == 400
        assert client.post(url, json={"frames": frames[:1]}).json["status"] == "INSUFFICIENT_EVIDENCE"
        with patch.object(detector, "visual_candidate", None), patch.object(detector, "visual_candidate_status", "NOT_CONFIGURED"):
            assert client.post(url, json={"frames": frames}).status_code == 503
        video = detector.predict_video(str(media), max_frames=3)
        assert video["temporal_visual_candidate"]["status"] == "SCORED", video.get("error")
        assert video["temporal_visual_candidate"] == video["forensic_certificate"]["temporal_visual_candidate"]
        assert video["temporal_mil_baseline"]["data_kind"] == "smoke"


class TestLiveVisualIntegration(unittest.TestCase):
    def test_file_and_live_window_with_trained_fixture_models(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   OMP_NUM_THREADS="2", DEEPFAKE_SKIP_CERT_DB_PERSIST="1")
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", __file__, "--exercise"],
                                cwd=ROOT, env=env, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace")[-2500:])


if __name__ == "__main__":
    if "--exercise" in sys.argv:
        exercise()
    else:
        unittest.main()
