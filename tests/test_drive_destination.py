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
from tools import test_gdrive_oauth as oauth_probe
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

    def test_drive_404_stops_before_vault_or_crawler(self):
        from httplib2 import Response
        from googleapiclient.errors import HttpError
        from crawler import daily_pentest_pipeline as pipeline

        service = MagicMock()
        files = service.files.return_value
        files.get.return_value.execute.side_effect = HttpError(
            Response({"status": "404"}), b'{"error":{"message":"File not found"}}')
        with (
            patch.dict(os.environ, {"GDRIVE_REFRESH_TOKEN": "fake"}, clear=True),
            patch("crawler.gdrive_sync.drive_mount_path", return_value=Path("nonexistent-mount")),
            patch("crawler.oauth_gdrive_sync.get_oauth_drive_service", return_value=service),
            patch.object(pipeline.subprocess, "run") as prime,
            patch.object(pipeline, "ensure_directory_structure") as staging,
            patch.object(pipeline, "harvest_real_media") as harvest,
            patch.object(pipeline, "save_daily_batch") as publish,
        ):
            with self.assertRaisesRegex(drive_target.DriveFolderAccessError, "404.*GDRIVE_REFRESH_TOKEN"):
                pipeline.run_daily_pipeline(mode="crawl_only", prime_vault=True)
        self.assertEqual(files.get.call_args.kwargs["fileId"], TARGET)
        self.assertTrue(files.get.call_args.kwargs["supportsAllDrives"])
        for operation in (prime, staging, harvest, publish, files.create):
            operation.assert_not_called()

    def test_write_access_denied_can_use_authorized_shared_drive_identity(self):
        oauth, service_account = MagicMock(), MagicMock()
        folder = {"id": TARGET, "mimeType": "application/vnd.google-apps.folder",
                  "capabilities": {"canAddChildren": False}}
        oauth.files.return_value.get.return_value.execute.return_value = folder
        shared_folder = dict(folder, capabilities={"canAddChildren": True}, driveId="shared")
        service_account.files.return_value.get.return_value.execute.return_value = shared_folder
        with (
            patch.dict(os.environ, {"GDRIVE_REFRESH_TOKEN": "fake"}, clear=True),
            patch("crawler.gdrive_sync.drive_mount_path", return_value=Path("nonexistent-mount")),
            patch("crawler.oauth_gdrive_sync.get_oauth_drive_service", return_value=oauth),
            patch("google.oauth2.service_account.Credentials.from_service_account_info"),
            patch("googleapiclient.discovery.build", return_value=service_account),
        ):
            agent = GDriveSyncAgent({"client_email": "test@example.invalid"}, require_writable=True)
            self.assertEqual(agent.sync_mode, "API_SERVICE_ACCOUNT")
            self.assertIs(agent.service, service_account)
            self.assertEqual(agent.target_folder_id, TARGET)
            for service in (oauth, service_account):
                self.assertEqual(service.files.return_value.get.call_args.kwargs["fileId"], TARGET)
            del shared_folder["driveId"]
            with self.assertRaisesRegex(RuntimeError, "My Drive"):
                GDriveSyncAgent({"client_email": "test@example.invalid"}, require_writable=True)

    def test_bot_confirms_shared_folder_but_oauth_smoke_test_still_fails(self):
        import io
        from contextlib import redirect_stdout
        from httplib2 import Response
        from googleapiclient.errors import HttpError

        user, bot = MagicMock(), MagicMock()
        user.files.return_value.get.return_value.execute.side_effect = HttpError(
            Response({"status": "404"}), b'{"error":{"message":"File not found"}}')
        user.about.return_value.get.return_value.execute.return_value = {"user": {"emailAddress": "caller@example.invalid"}}
        credentials = {"GDRIVE_REFRESH_TOKEN": "test-token", "GDRIVE_CREDENTIALS_JSON": "test-key"}
        with (
            patch.dict(os.environ, credentials, clear=True),
            patch("crawler.oauth_gdrive_sync.get_oauth_drive_service", return_value=user),
            patch("crawler.gdrive_sync.build_service_account_drive", return_value=(bot, "bot@example.invalid")) as build,
        ):
            for owner, diagnosis in (("owner@example.invalid", "differs from the folder owner"),
                                     ("CALLER@example.invalid", "OAuth user owns this folder")):
                with self.subTest(owner=owner):
                    folder = {"id": TARGET, "mimeType": "application/vnd.google-apps.folder",
                              "owners": [{"emailAddress": owner}]}
                    bot.files.return_value.get.return_value.execute.return_value = folder
                    with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(SystemExit, "404"):
                        oauth_probe.run_test()
                    self.assertIn("ca***@example.invalid", output.getvalue())
                    self.assertIn("confirmed the target folder ID in My Drive", output.getvalue())
                    self.assertIn(diagnosis, output.getvalue())
                    self.assertNotIn("caller@example.invalid", output.getvalue().lower())
                    self.assertNotIn("test-token", output.getvalue())
                    build.assert_called_with("test-key", scope="https://www.googleapis.com/auth/drive.metadata.readonly")
                    self.assertEqual(bot.files.return_value.get.call_args.kwargs["fileId"], TARGET)
            bot.files.return_value.get.return_value.execute.side_effect = HttpError(
                Response({"status": "404"}), b'{"error":{"message":"File not found"}}')
            with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(SystemExit, "User OAuth upload failed"):
                oauth_probe.run_test()
            self.assertIn("Service account lookup of the configured ID returned HTTP 404", output.getvalue())
            user.files.return_value.create.assert_not_called()
            bot.files.return_value.create.assert_not_called()

    def test_identity_lookup_is_optional_on_success(self):
        import io
        from contextlib import redirect_stdout

        user = MagicMock()
        user.about.return_value.get.return_value.execute.side_effect = OSError("timeout")
        with (
            patch.dict(os.environ, {"GDRIVE_REFRESH_TOKEN": "test-token"}, clear=True),
            patch("crawler.oauth_gdrive_sync.get_oauth_drive_service", return_value=user),
            patch.object(oauth_probe, "verify_upload", return_value="test-file") as upload,
            patch("crawler.gdrive_sync.build_service_account_drive") as bot,
            redirect_stdout(io.StringIO()) as output,
        ):
            oauth_probe.run_test()
        upload.assert_called_once_with(user, TARGET)
        bot.assert_not_called()
        self.assertIn("Verified upload and readback", output.getvalue())

    def test_refresh_reports_grant_without_logging_tokens(self):
        import io
        from contextlib import redirect_stdout
        from crawler.oauth_gdrive_sync import exchange_refresh_token_for_access_token

        for scope, message in (("drive.file", "Google Picker"), ("drive", "read/write"),
                               ("drive.readonly", "No Drive scope for uploading"), (None, "did not report")):
            body = {"access_token": "sensitive-access-value"}
            if scope:
                body["scope"] = "https://www.googleapis.com/auth/" + scope
            with self.subTest(scope=scope), patch("requests.post") as post, redirect_stdout(io.StringIO()) as output:
                post.return_value.status_code = 200
                post.return_value.json.return_value = body
                self.assertEqual(exchange_refresh_token_for_access_token("sensitive-refresh-value"), body["access_token"])
                self.assertIn(message, output.getvalue())
                self.assertNotIn("sensitive-", output.getvalue())

    def test_ci_rejects_access_only_token_before_building_drive(self):
        from crawler.oauth_gdrive_sync import get_oauth_drive_service

        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=True), patch("requests.post") as post:
            for token in ("ya29.temporary", json.dumps({"access_token": "temporary"})):
                with self.subTest(token=token), self.assertRaisesRegex(ValueError, "short-lived access token"):
                    get_oauth_drive_service(token)
            post.assert_not_called()

    def test_drive_credentials_can_renew_after_initial_exchange(self):
        from urllib.parse import parse_qs
        from crawler.oauth_gdrive_sync import get_oauth_drive_service

        env = {"GITHUB_ACTIONS": "true", "GDRIVE_CLIENT_ID": "own-client", "GDRIVE_CLIENT_SECRET": "own-secret"}
        with patch.dict(os.environ, env, clear=True), patch("requests.post") as post, patch("googleapiclient.discovery.build") as build:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"access_token": "first", "expires_in": 3600}
            get_oauth_drive_service(json.dumps({"refresh_token": "offline-grant", "access_token": "ya29.old"}))
        creds = build.call_args.kwargs["credentials"]
        self.assertIsNotNone(creds.expiry)
        request = MagicMock()
        request.return_value.status = 200
        request.return_value.data = b'{"access_token":"renewed","expires_in":3600}'
        creds.refresh(request)
        self.assertEqual(creds.token, "renewed")
        params = parse_qs(request.call_args.kwargs["body"].decode())
        self.assertEqual(params["refresh_token"], ["offline-grant"])
        self.assertEqual(params["client_id"], ["own-client"])
        self.assertEqual(params["client_secret"], ["own-secret"])
        self.assertEqual(request.call_args.kwargs["url"], "https://oauth2.googleapis.com/token")

    def test_preflight_preserves_transient_errors(self):
        from httplib2 import Response
        from googleapiclient.errors import HttpError
        service = MagicMock()
        request = service.files.return_value.get.return_value
        for status, reason in [(403, "rateLimitExceeded"), (503, "backendError"), (403, "insufficientPermissions")]:
            with self.subTest(status=status, reason=reason):
                error = {"error": {"message": reason, "errors": [{"reason": reason}]}}
                request.execute.side_effect = HttpError(Response({"status": str(status)}), json.dumps(error).encode())
                expected = drive_target.DriveFolderAccessError if reason == "insufficientPermissions" else HttpError
                with self.assertRaises(expected):
                    drive_target.require_writable_drive_folder(service, TARGET, "GDRIVE_REFRESH_TOKEN")
                request.execute.assert_called_with(num_retries=3)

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
