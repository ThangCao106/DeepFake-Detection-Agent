"""Publish the listed files in order. Callers put their commit manifest last."""
import hashlib
import mimetypes
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


def _checksum(path):
    digest = hashlib.md5()  # Google Drive exposes md5Checksum for binary content.
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_verified(source, dest, checksum):
    if dest.is_file() and _checksum(dest) == checksum:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        shutil.copyfile(source, name)
        if _checksum(name) != checksum:
            raise IOError(f"Checksum mismatch for {dest.name}")
        os.replace(name, dest)
    finally:
        name.unlink(missing_ok=True)


def _drive_index(service, parent):
    entries = {}
    token = None
    while True:
        result = service.files().list(
            q=f"'{parent}' in parents and trashed = false", pageSize=1000, pageToken=token,
            fields="nextPageToken,files(id,name,md5Checksum)", supportsAllDrives=True,
            includeItemsFromAllDrives=True).execute(num_retries=3)
        for entry in result.get("files", []):
            entries.setdefault(entry["name"], entry)
        token = result.get("nextPageToken")
        if not token:
            return entries


def publish_snapshot(agent, prefix, files, *, directories=()):
    """Write to a mounted Drive or its API. Local mock storage cannot acknowledge delivery."""
    mount = agent.colab_mount_path
    if not mount and (agent.sync_mode not in {"API_SERVICE_ACCOUNT", "API_USER_OAUTH"} or not agent.service):
        raise RuntimeError("Google Drive unavailable: configure OAuth, a service account or a Colab mount")
    files = list(files)
    if not files:
        raise ValueError("Empty Drive snapshot")
    folders = {(): agent.target_folder_id}
    indexes = {}

    def ensure_directory(path):
        if path.is_absolute() or ".." in path.parts or "\\" in str(path):
            raise ValueError(f"Invalid snapshot directory: {path}")
        if mount:
            (Path(mount) / path).mkdir(parents=True, exist_ok=True)
            return
        parts = ()
        for component in path.parts:
            child = parts + (component,)
            if child not in folders:
                folders[child] = agent._find_or_create_drive_folder(
                    component, parent_id=folders[parts], share_publicly=False)
            parts = child
        return folders[parts]

    for relative in directories:
        ensure_directory(PurePosixPath(prefix) / relative)
    for index, (relative, source) in enumerate(files):
        path = PurePosixPath(prefix) / relative
        if path.is_absolute() or ".." in path.parts or "\\" in str(path):
            raise ValueError(f"Invalid snapshot path: {path}")
        source = Path(source)
        try:
            checksum = _checksum(source)
            if mount:
                _copy_verified(source, Path(mount).joinpath(*path.parts), checksum)
                continue
            from googleapiclient.http import MediaIoBaseUpload
            parent = ensure_directory(path.parent)
            if parent not in indexes:
                indexes[parent] = _drive_index(agent.service, parent)
            existing = indexes[parent].get(path.name)
            if existing and existing.get("md5Checksum") == checksum:
                continue
            with source.open("rb") as stream:
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                body = MediaIoBaseUpload(stream, mimetype=mime, resumable=source.stat().st_size >= 2 * 1024**2)
                options = dict(media_body=body, fields="id,name,md5Checksum", supportsAllDrives=True)
                if existing:
                    request = agent.service.files().update(fileId=existing["id"], **options)
                else:
                    request = agent.service.files().create(body={"name": path.name, "parents": [parent]}, **options)
                uploaded = request.execute()
            if not uploaded.get("id") or uploaded.get("md5Checksum") != checksum:
                raise IOError(f"Drive checksum mismatch for {path.name}")
            indexes[parent][path.name] = uploaded
        except Exception as exc:
            raise RuntimeError(f"Drive stopped at {path}; verified {index}/{len(files)} files: {exc}") from exc
    return len(files)
