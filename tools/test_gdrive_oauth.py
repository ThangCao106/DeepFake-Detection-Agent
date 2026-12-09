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

from crawler.drive_target import DriveFolderAccessError, configured_folder_id, require_writable_drive_folder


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

    oauth_email = report_oauth_identity(service)
    try:
        file_id = verify_upload(service, target_folder_id)
    except DriveFolderAccessError as exc:
        credentials = os.environ.get("GDRIVE_CREDENTIALS_JSON")
        if credentials:
            check_folder_as_bot(credentials, target_folder_id, oauth_email)
        sys.exit(f"User OAuth upload failed: {exc}")
    except Exception as exc:
        sys.exit(f"Drive verification failed: {exc}")
    print(f"Verified upload and readback: https://drive.google.com/open?id={file_id}")


def report_oauth_identity(service):
    """Show enough of the OAuth email to recognize the account in an Actions log."""
    try:
        about = service.about().get(fields="user(emailAddress)").execute(num_retries=2)
        email = about.get("user", {}).get("emailAddress", "")
        local, sep, domain = email.rpartition("@")
        if sep and local and domain:
            print(f"Google account used by GDRIVE_REFRESH_TOKEN: {local[:2]}***@{domain}")
            return email
    except Exception:
        pass
    print("Drive did not return the OAuth account email. Continuing the folder test.")
    return None


def check_folder_as_bot(credentials, folder_id, oauth_email):
    """Cross-check only the target metadata. A bot lookup cannot pass the OAuth upload test."""
    from googleapiclient.errors import HttpError
    from crawler.gdrive_sync import build_service_account_drive

    try:
        bot, _ = build_service_account_drive(credentials, scope="https://www.googleapis.com/auth/drive.metadata.readonly")
        folder = bot.files().get(
            fileId=folder_id, supportsAllDrives=True, fields="id,mimeType,trashed,driveId,owners(emailAddress)",
        ).execute(num_retries=2)
    except HttpError as exc:
        print(f"Service account lookup of the configured ID returned HTTP {exc.resp.status}. "
              "Compare the folder ID in the owner's Copy link with the workflow target.")
        return
    except Exception:
        print("Could not complete the comparison using GDRIVE_CREDENTIALS_JSON.")
        return
    if folder.get("id") != folder_id or folder.get("mimeType") != "application/vnd.google-apps.folder" or folder.get("trashed"):
        print("The configured ID does not identify an active dataset folder for the service account.")
        return
    location = "shared drive" if folder.get("driveId") else "My Drive"
    print(f"Service account confirmed the target folder ID in {location}.")
    owners = {owner["emailAddress"].casefold() for owner in folder.get("owners", []) if owner.get("emailAddress")}
    if owners and oauth_email:
        if oauth_email.casefold() in owners:
            print("The OAuth user owns this folder. Check that the app's Drive grant covers this folder.")
        else:
            print("The OAuth user differs from the folder owner. Check the masked user's Editor access "
                  "and the app's Drive grant, or authorize the OAuth client as the owner.")


def verify_upload(service, target_folder_id):
    from googleapiclient.http import MediaIoBaseUpload

    require_writable_drive_folder(service, target_folder_id, "GDRIVE_REFRESH_TOKEN")
    files = service.files()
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
