"""Resolve the dataset destination shared by crawlers, trainers and diagnostics."""
import os
import re
from pathlib import Path

DEFAULT_TARGET_FOLDER_ID = "1TTRDDFFKzRlqAf1dx-xt3bMpYiBCcBp4"
COLAB_DRIVE = Path("/content/drive")
_RETIRED_TARGETS = {
    "1s6G-cscNpEMBbUlvJfb4i24s9_7UVjet",
    "1MipTWpXt0o0xz2IyUc_pTvMzo0tcXRlr",
    "1M9s_pCn7nd9yaqXmJlf062uzrYm7ASa6",
    "1Tgcijz7CdD2J9Db7Hc2xGxP32ZrcBbxs",
    "01_raw_originals",
}


def configured_folder_id(folder_id=None):
    target = (folder_id or os.getenv("GDRIVE_TARGET_FOLDER_ID")
              or os.getenv("GDRIVE_FOLDER_ID") or DEFAULT_TARGET_FOLDER_ID).strip()
    if not target or target in _RETIRED_TARGETS:
        return DEFAULT_TARGET_FOLDER_ID
    if not re.fullmatch(r"[A-Za-z0-9_-]+", target):
        raise ValueError("GDRIVE_TARGET_FOLDER_ID must contain a Drive folder ID")
    return target


def drive_mount_path(folder_id=None):
    """DriveFS exposes shortcut targets by ID, independent of their display name."""
    return COLAB_DRIVE / ".shortcut-targets-by-id" / configured_folder_id(folder_id)


class DriveFolderAccessError(PermissionError):
    """The configured identity cannot access the dataset root for uploads."""


def require_writable_drive_folder(service, folder_id, identity):
    from googleapiclient.errors import HttpError

    hint = (f"Check https://drive.google.com/drive/folders/{folder_id} and grant Editor "
            f"access to the Google account used by {identity}, or authorize that account for this folder.")
    try:
        folder = service.files().get(
            fileId=folder_id, supportsAllDrives=True,
            fields="id,mimeType,trashed,driveId,capabilities(canAddChildren)",
        ).execute(num_retries=3)
    except HttpError as exc:
        if exc.resp.status == 404:
            raise DriveFolderAccessError(f"Google Drive 404: folder missing or invisible to {identity}. {hint}") from exc
        details = exc.error_details
        if exc.resp.status == 403 and isinstance(details, list) and any(
            isinstance(item, dict) and item.get("reason") in {"insufficientFilePermissions", "insufficientPermissions"}
            for item in details
        ):
            raise DriveFolderAccessError(f"Google Drive 403: {identity} lacks folder or OAuth permissions. {hint}") from exc
        raise
    if folder.get("id") != folder_id or folder.get("mimeType") != "application/vnd.google-apps.folder":
        raise ValueError(f"Drive target {folder_id} must identify the dataset folder itself.")
    if folder.get("trashed"):
        raise ValueError(f"Drive folder {folder_id} is in the trash.")
    if not folder.get("capabilities", {}).get("canAddChildren"):
        raise DriveFolderAccessError(f"Drive folder {folder_id} is visible but disallows uploads. {hint}")
    return folder
