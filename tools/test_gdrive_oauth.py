"""
Fast Diagnostic & Verification Script for Google Drive OAuth2 Sync (Option B).
Tests OAuth2 token exchange and uploads a test file to the target Google Drive folder.
"""

import io
import os
import sys
from uuid import uuid4
from pathlib import Path
from datetime import datetime, timezone

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass

from crawler.drive_target import configured_folder_id


def run_test():
    target_folder_id = configured_folder_id()
    refresh_token = os.environ.get("GDRIVE_REFRESH_TOKEN") or os.environ.get("GOOGLE_REFRESH_TOKEN")

    print("=" * 75)
    print("🔍 [TEST] Google Drive OAuth2 Verification (Option B)")
    print(f"   Target Folder ID: {target_folder_id}")
    print(f"   URL: https://drive.google.com/drive/folders/{target_folder_id}")
    print("=" * 75)

    if not refresh_token:
        print("❌ ERROR: GDRIVE_REFRESH_TOKEN environment variable is NOT set!")
        print("   Please ensure GDRIVE_REFRESH_TOKEN is added to GitHub Repository Secrets.")
        sys.exit(1)

    print("OAuth refresh token configured.")

    try:
        from crawler.oauth_gdrive_sync import get_oauth_drive_service
        service = get_oauth_drive_service(refresh_token)
        print("✅ Google Drive API v3 Service successfully initialized!")
    except Exception as e:
        print(f"❌ Failed to initialize Google Drive service: {e}")
        sys.exit(1)

    try:
        file_id = verify_upload(service, target_folder_id)
    except Exception as exc:
        sys.exit(f"Drive verification failed: {exc}")
    print(f"Verified upload and readback: https://drive.google.com/open?id={file_id}")


def verify_upload(service, target_folder_id):
    from googleapiclient.http import MediaIoBaseUpload

    files = service.files()
    info = files.get(fileId=target_folder_id, fields="id,mimeType,trashed,capabilities(canAddChildren)",
                     supportsAllDrives=True).execute()
    if (info["id"] != target_folder_id or info["mimeType"] != "application/vnd.google-apps.folder"
            or info.get("trashed") or not info.get("capabilities", {}).get("canAddChildren")):
        raise PermissionError(f"Drive folder {target_folder_id} is unavailable for uploads")

    payload = f"Drive sync check {datetime.now(timezone.utc).isoformat()}".encode("utf-8")
    with io.BytesIO(payload) as stream:
        uploaded = files.create(
            body={"name": f"test_oauth_sync_success_{uuid4().hex}.txt", "parents": [target_folder_id]},
            media_body=MediaIoBaseUpload(stream, mimetype="text/plain"),
            fields="id,parents", supportsAllDrives=True,
        ).execute()
    if target_folder_id not in uploaded.get("parents", []):
        raise IOError("Drive returned a different parent folder")
    actual = files.get_media(fileId=uploaded["id"], supportsAllDrives=True).execute()
    if actual != payload:
        raise IOError("Drive readback differs from uploaded content")
    return uploaded["id"]


if __name__ == "__main__":
    run_test()
