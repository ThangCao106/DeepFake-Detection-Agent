import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from crawler import drive_target
from crawler.drive_snapshot import publish_snapshot
from crawler.gdrive_sync import GDriveSyncAgent
from crawler.wild_batch import collect_drive_av
from tools.test_gdrive_oauth import verify_upload

TARGET = "1TTRDDFFKzRlqAf1dx-xt3bMpYiBCcBp4"
OLD = "1s6G-cscNpEMBbUlvJfb4i24s9_7UVjet"


class DriveDestinationTests(unittest.TestCase):
    def test_workflows_and_environment_use_new_target(self):
        import yaml
        root = Path(__file__).resolve().parents[1]
        for name in ("crawl_training_corpus", "threads_crawler_data_ingestion",
                     "threads_pentest_job", "test_gdrive_oauth"):
            workflow = yaml.safe_load((root / ".github/workflows" / f"{name}.yml").read_text(encoding="utf8"))
            targets = [step["env"]["GDRIVE_TARGET_FOLDER_ID"]
                       for job in workflow["jobs"].values() for step in job["steps"]
                       if "GDRIVE_TARGET_FOLDER_ID" in step.get("env", {})]
            self.assertEqual(targets, [TARGET], name)
        for name in ("Colab_Free_4h_Scheduler", "Colab_Pro_Scheduled_Runner"):
            notebook = json.loads((root / "colab_training" / f"{name}.ipynb").read_text(encoding="utf8"))
            code = "".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
            self.assertIn(f".shortcut-targets-by-id/{TARGET}", code)
            self.assertNotIn("/MyDrive/Thread_Data", code)
        for filename in (".env", ".env.example"):
            values = [line.split("=", 1)[1].strip().strip(chr(34)).strip(chr(39))
                      for line in (root / filename).read_text(encoding="utf8").splitlines()
                      if line.startswith("GDRIVE_TARGET_FOLDER_ID=")]
            self.assertEqual(values, [TARGET], filename)

    def test_default_retired_and_explicit_targets(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(drive_target.configured_folder_id(), TARGET)
            os.environ["GDRIVE_FOLDER_ID"] = OLD
            self.assertEqual(drive_target.configured_folder_id(), TARGET)
            os.environ["GDRIVE_TARGET_FOLDER_ID"] = "test-folder"
            self.assertEqual(drive_target.configured_folder_id(), "test-folder")
            with self.assertRaises(ValueError):
                drive_target.drive_mount_path("../other")

    def test_colab_legacy_folder_cannot_receive_new_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            base = Path(tmp)
            legacy = base / "MyDrive" / "Thread_Data"
            legacy.mkdir(parents=True)
            with patch.object(drive_target, "COLAB_DRIVE", base):
                target = drive_target.drive_mount_path()
                agent = GDriveSyncAgent()
                self.assertIsNone(agent.colab_mount_path)
                self.assertFalse(target.exists())
                target.mkdir(parents=True)
                agent = GDriveSyncAgent()
                self.assertEqual(agent.sync_mode, "COLAB_DIRECT_MOUNT")
                self.assertEqual(Path(agent.colab_mount_path), target)
                media = base / "clip.wav"
                media.write_bytes(b"audio fixture")
                saved = Path(agent.upload_file(str(media), "2026-12-08"))
                self.assertEqual(saved, target / "2026-12-08/01_raw_originals/clip.wav")
                self.assertEqual(saved.read_bytes(), media.read_bytes())
                self.assertEqual(list(legacy.iterdir()), [])

    def test_snapshot_and_wild_intake_use_same_api_parent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            with patch.object(GDriveSyncAgent, "_initialize_service"):
                agent = GDriveSyncAgent()
            agent.sync_mode = "API_USER_OAUTH"
            agent.service = MagicMock()
            files = agent.service.files.return_value
            files.list.return_value.execute.return_value = {"files": []}
            src = Path(tmp) / "manifest"
            src.write_bytes(b"123")
            files.create.return_value.execute.return_value = {
                "id": "item", "md5Checksum": "202cb962ac59075b964b07152d234b70"}
            with patch.object(agent, "_find_or_create_drive_folder", return_value="child") as folder:
                publish_snapshot(agent, "training_corpus", [(src.name, src)])
                folder.assert_called_once_with("training_corpus", parent_id=TARGET, share_publicly=False)
            self.assertEqual(files.create.call_args.kwargs["body"]["parents"], ["child"])
            self.assertEqual(collect_drive_av(agent, Path(tmp), 1, 1, date.today()), [])
            self.assertIn(f"'{TARGET}' in parents", files.list.call_args.kwargs["q"])

    def test_oauth_probe_checks_permission_parent_and_download(self):
        service = MagicMock()
        files = service.files.return_value
        folder = {"id": TARGET, "mimeType": "application/vnd.google-apps.folder",
                  "capabilities": {"canAddChildren": False}}
        files.get.return_value.execute.return_value = folder
        with self.assertRaises(PermissionError):
            verify_upload(service, TARGET)
        files.create.assert_not_called()
        folder["capabilities"]["canAddChildren"] = True
        files.create.return_value.execute.return_value = {"id": "probe", "parents": [OLD]}
        with self.assertRaisesRegex(IOError, "parent"):
            verify_upload(service, TARGET)
        files.create.return_value.execute.return_value = {"id": "probe", "parents": [TARGET]}
        files.get_media.return_value.execute.return_value = b"wrong content"
        with self.assertRaisesRegex(IOError, "readback"):
            verify_upload(service, TARGET)

        def upload(**kwargs):
            self.assertEqual(kwargs["body"]["parents"], [TARGET])
            media = kwargs["media_body"]
            files.get_media.return_value.execute.return_value = media.getbytes(0, media.size())
            return files.create.return_value
        files.create.side_effect = upload
        self.assertEqual(verify_upload(service, TARGET), "probe")
        files.get_media.assert_called_with(fileId="probe", supportsAllDrives=True)


if __name__ == "__main__":
    unittest.main()
