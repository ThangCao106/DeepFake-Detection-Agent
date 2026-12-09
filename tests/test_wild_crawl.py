import hashlib
import json
from datetime import date
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from crawler import drive_snapshot, wild_batch
from crawler.daily_pentest_pipeline import generate_adversarial_fakes
from crawler.open_harvester import _commons_media_pages


class WildCrawlTests(unittest.TestCase):
    def test_mount_roundtrip_five_buckets_independent_audio_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "batch"
            mount = Path(tmp) / "drive"
            agent = SimpleNamespace(colab_mount_path=str(mount), target_folder_id="root")
            files = []
            def asset(bucket, name):
                p = base / bucket / name
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(name.encode())
                files.append(p)
                return p
            buckets = wild_batch.BUCKETS
            img = asset(buckets[0], "photo.jpg")
            video = asset(buckets[0], "recording.mp4")
            audio = asset(buckets[0], "voice.wav")
            track = asset(buckets[0], "track.wav")
            metadata = {img.name: {"vietnamese_category": "vn_street_outdoor"},
                        video.name: {"origin_id": "post-42", "source_url": "https://example.org/42"},
                        track.name: {"parent_file": video.name, "collection_kind": "video_audio"},
                        audio.name: {"collection_kind": "pronunciation", "origin_id": "commons:1"}}
            for bucket in buckets[1:]:
                inp = asset(bucket, bucket + ".png")
                metadata[inp.name] = {"verified": True, "collection_kind": "documented_manipulation"}
            wanted = {"images": 1, "videos": 2, "audios": 1, "fakes": 4}
            day = date(2026, 12, 8)
            _, rows = wild_batch.write_batch(base, files, metadata, day.isoformat(), wanted)
            summary = json.loads((base / "crawl_summary.json").read_text())
            self.assertFalse(summary["quota_met"])
            self.assertEqual(summary["shortfall"]["videos"], 1)
            self.assertEqual(summary["derived_audio"], 1)
            self.assertTrue(all(summary["bucket_counts_excluding_controls"].values()))
            self.assertEqual(rows[3]["origin_id"], rows[1]["origin_id"])
            self.assertIsNone(rows[1]["ground_truth"])
            for _ in range(2):
                self.assertEqual(wild_batch.save_daily_batch(agent, base, day.isoformat(), rows), len(rows)+3)
            pointer = mount / day.isoformat() / "dataset_manifest.jsonl"
            published = [json.loads(line) for line in pointer.read_text().splitlines()]
            self.assertTrue(all((pointer.parent / r["path"]).is_file() for r in published))
            self.assertTrue(all(p.exists() for p in files))
            hydrated = wild_batch.collect_drive_av(agent, base / "cache", 2, 2, day)
            self.assertEqual({r["origin_id"] for r in hydrated}, {"post-42", "commons:1"})
            (pointer.parent / rows[1]["path"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(IOError, "Corrupt"):
                wild_batch.collect_drive_av(agent, base / "fresh_cache", 1, 1, day)

    def test_api_failure_withholds_manifest_and_retry_checks_remote(self):
        f = MagicMock()
        agent = MagicMock(colab_mount_path=None, sync_mode="API_USER_OAUTH", target_folder_id="root")
        agent.service.files.return_value = f
        agent._find_or_create_drive_folder.return_value = "folder-id"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "clip.wav"
            p.write_bytes(b"123")
            checksum = hashlib.md5(b"123").hexdigest()
            payload = [(p.name, p), ("dataset_manifest.jsonl", p)]
            f.list.return_value.execute.return_value = {"files": []}
            f.create.return_value.execute.return_value = {"id": "media", "md5Checksum": "bad"}
            with self.assertRaisesRegex(RuntimeError, "verified 0/2"):
                drive_snapshot.publish_snapshot(agent, "daily", payload)
            self.assertEqual(f.create.call_count, 1)
            f.list.return_value.execute.return_value = {"files": [{"id": "media", "name": p.name, "md5Checksum": checksum}]}
            f.create.return_value.execute.return_value = {"id": "manifest", "name": "dataset_manifest.jsonl", "md5Checksum": checksum}
            self.assertEqual(drive_snapshot.publish_snapshot(agent, "daily", payload), 2)
            self.assertEqual(f.create.call_count, 2)
            self.assertTrue(p.is_file())

    def test_no_mock_cloud_success(self):
        agent = SimpleNamespace(colab_mount_path=None, sync_mode="MOCK_LOCAL_STORAGE", service=None)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            drive_snapshot.publish_snapshot(agent, "day", [])

    def test_dropzone_requires_evidence_and_handles_zero_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            drop = base / "drop"
            drop.mkdir()
            for bucket in wild_batch.BUCKETS:
                (base / bucket).mkdir()
            (drop / "clip.mp4").write_bytes(b"video")
            (drop / "loose.jpg").write_bytes(b"unverified")
            (drop / "provenance.jsonl").write_text(json.dumps({"filename": "clip.mp4",
                "subfolder": wild_batch.BUCKETS[4], "generator": "declared", "source_url": "https://example.org/post"}))
            dirs = {"base": base, "dropzone": drop}
            self.assertEqual(generate_adversarial_fakes(dirs, [], 0), [])
            meta = {}
            result = generate_adversarial_fakes(dirs, [], 4, meta)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].parent.name, wild_batch.BUCKETS[4])
            self.assertEqual(meta[result[0].name]["source"], "declared_import")

    def test_video_transcode_preserves_optional_audio(self):
        import shutil
        import subprocess
        from crawler.open_harvester import _download_clip
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "with_audio.mkv"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=12",
                            "-f", "lavfi", "-i", "sine=frequency=400", "-t", "1", "-c:v", "mpeg4",
                            "-c:a", "pcm_s16le", str(source)], check=True)
            page = {"pageid": 101, "imageinfo": [{"mime": "video/x-matroska", "size": source.stat().st_size,
                                                  "url": source.as_uri()}]}
            clip = _download_clip(page, "video", base, ffmpeg)
            self.assertIsNotNone(clip)
            subprocess.run([ffmpeg, "-v", "error", "-i", str(clip), "-map", "0:v:0", "-map", "0:a:0",
                            "-f", "null", "-"], check=True)

    def test_training_job_reads_daily_drive_and_publishes_portable_bundle(self):
        import tarfile
        from datetime import datetime, timezone
        from PIL import Image
        from crawler import training_corpus_harvester as trainer
        with tempfile.TemporaryDirectory(dir=trainer.PROJECT_ROOT) as tmp:
            root = Path(tmp)
            drive = SimpleNamespace(colab_mount_path=str(root / "drive"), target_folder_id="test")
            base = root / "daily"
            raw = base / wild_batch.BUCKETS[0]
            raw.mkdir(parents=True)
            video, audio = raw / "recording.mp4", raw / "audio.wav"
            video.write_bytes(b"video fixture")
            audio.write_bytes(b"audio fixture")
            day = datetime.now(timezone.utc).date().isoformat()
            _, rows = wild_batch.write_batch(base, [video, audio], {}, day,
                                              {"images": 0, "videos": 1, "audios": 1, "fakes": 0})
            wild_batch.save_daily_batch(drive, base, day, rows)
            image = root / "original.jpg"
            Image.new("RGB", (80,80), "green").save(image)
            pool = [{"sample_id": "original", "filename": image.name, "local_path": str(image),
                     "label": 0, "source": "fixture", "origin_id": "original"}]
            with patch("crawler.gdrive_sync.GDriveSyncAgent", return_value=drive), \
                 patch.object(trainer, "_collect_local_image_pools", return_value=pool), \
                 patch.object(trainer, "_collect_feedback_hard_negatives", return_value=[]):
                summary = trainer.harvest_training_corpus(str(root / "corpus"), target_images=1,
                          target_sbi_pairs=0, target_audios=0, target_videos=2, target_wild_audios=1,
                          sync_gdrive=True)
            self.assertEqual(summary["wild_av_counts"], {"audio": 1, "video": 1})
            self.assertFalse(summary["snapshot_readiness"]["wild_av_quota_met"])
            published = root / "drive" / "training_corpus" / summary["dataset_version"]
            self.assertTrue((published / "corpus_summary.json").is_file())
            with tarfile.open(published / summary["media_bundle_file"]) as bundle:
                archived = set(bundle.getnames())
                for mf in ("wild_av_manifest.jsonl", "training_corpus_manifest.jsonl"):
                    for line in (published/mf).read_text().splitlines():
                        local = trainer.PROJECT_ROOT / json.loads(line)["local_path"]
                        self.assertIn(local.relative_to(root / "corpus").as_posix(), archived)

    def test_commons_pagination(self):
        import io
        import time
        first = {"query": {"pages": {"1": {"pageid": 1}}}, "continue": {"continue": "x", "gcmcontinue": "next"}}
        last = {"query": {"pages": {"2": {"pageid": 2}}}}
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(json.dumps(p).encode()) for p in (first,last)]) as get:
            self.assertEqual([p["pageid"] for p in _commons_media_pages({}, time.monotonic()+10)], [1,2])
            self.assertIn("gcmcontinue=next", get.call_args.args[0].full_url)


if __name__ == "__main__":
    unittest.main()
