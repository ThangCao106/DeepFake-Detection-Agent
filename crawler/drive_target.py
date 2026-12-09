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
