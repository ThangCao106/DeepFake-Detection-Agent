"""Daily wild intake and its portable Drive manifest."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from crawler.drive_snapshot import publish_snapshot


BUCKETS = ("01_raw_originals", "02_manipulated_faceswap", "03_manipulated_openweight",
           "04_manipulated_commercial_frontier", "05_manipulated_autoregressive")
COHORTS = ("vn_id_official", "vn_selfie_lifestyle", "vn_street_outdoor",
           "vn_occlusion_glasses_mask", "vn_mature_aging")
MEDIA_TYPES = {".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image",
               ".mp4": "video", ".webm": "video", ".mov": "video", ".wav": "audio",
               ".mp3": "audio", ".flac": "audio", ".ogg": "audio", ".m4a": "audio"}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_batch(base, files, metadata, date, targets, previous=()):
    records = []
    seen = set()
    parents = {}
    for path in files:
        path = Path(path)
        bucket = path.parent.name
        if bucket not in BUCKETS or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Invalid intake file: {path}")
        kind = MEDIA_TYPES[path.suffix.lower()]
        sha = digest(path)
        meta = metadata.get(path.name, {})
        parent = parents.get(meta.get("parent_file"), {})
        origin = meta.get("origin_id") or parent.get("origin_id") or sha
        parents[path.name] = {"origin_id": origin, "source": meta.get("source"), "source_url": meta.get("source_url"),
                              "vietnamese_category": meta.get("vietnamese_category")}
        if sha in seen:
            continue
        seen.add(sha)
        if bucket == BUCKETS[0] and kind == "image" and f"image:{sha}" in previous:
            continue
        collection = meta.get("collection_kind", "collected")
        if kind in {"audio", "video"} and (f"{kind}:{sha}" in previous or f"origin:{kind}:{origin}" in previous):
            continue
        cohort = meta.get("vietnamese_category") or parent.get("vietnamese_category")
        verified = meta.get("verified", False)
        label = ("FAKE" if bucket != BUCKETS[0] else "REAL") if verified else "UNVERIFIED"
        relative = f"{bucket}/{sha}{path.suffix.lower()}"
        records.append({
            "sample_id": sha, "sha256": sha, "origin_id": origin, "date": date,
            "filename": Path(relative).name, "path": relative, "local_path": f"{bucket}/{path.name}",
            "subfolder": bucket, "type": kind, "label": label,
            "ground_truth": {"FAKE": 1, "REAL": 0}.get(label), "collection_kind": collection,
            "generator": meta.get("generator"), "source": meta.get("source") or parent.get("source") or "unknown",
            "source_url": meta.get("source_url") or parent.get("source_url"),
            "vietnamese_category": "not_applicable" if kind == "audio" else (cohort if cohort in COHORTS else "unknown"),
        })
    counts = Counter(r["type"] for r in records)
    raw = [r for r in records if r["subfolder"] == BUCKETS[0]]
    achieved = {"images": sum(r["type"] == "image" for r in raw),
                "videos": len({r["origin_id"] for r in raw if r["type"] == "video"}),
                "audios": len({r["origin_id"] for r in raw if r["type"] == "audio" and r["collection_kind"] != "video_audio"}),
                "fakes": len(records) - len(raw)}
    real_sources = [r for r in records if r["collection_kind"] != "synthetic_control"]
    buckets = Counter(r["subfolder"] for r in real_sources)
    cohorts = Counter(r["vietnamese_category"] for r in real_sources)
    deficits = {k: max(0, v-achieved[k]) for k, v in targets.items()}
    platform_counts = {}
    for platform in ("facebook", "instagram", "threads"):
        hits = [r for r in raw if r["source"] == platform]
        platform_counts[platform] = {
            "images": sum(r["type"] == "image" for r in hits),
            "videos": len({r["origin_id"] for r in hits if r["type"] == "video"}),
            "audios": len({r["origin_id"] for r in hits if r["type"] == "audio" and r["collection_kind"] != "video_audio"}),
            "video_audio": sum(r["collection_kind"] == "video_audio" for r in hits),
        }
    summary = {"social_sources": platform_counts, "date": date, "targets": targets, "collected": achieved, "shortfall": deficits,
               "quota_met": not any(deficits.values()), "modality_counts": dict(counts),
               "derived_audio": sum(r["collection_kind"] == "video_audio" for r in records),
               "source_origins": len({r["origin_id"] for r in real_sources}),
               "bucket_counts_excluding_controls": {k: buckets[k] for k in BUCKETS},
               "visual_cohorts_excluding_controls": {k: cohorts[k] for k in COHORTS},
               "unverified_labels": sum(r["ground_truth"] is None for r in records)}
    manifest = base / "dataset_manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (base / "crawl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Wild intake] {achieved}; shortfall {deficits}")
    return manifest, records


def save_daily_batch(agent, base, date, records):
    if not records:
        raise ValueError("Empty wild batch; no Drive manifest published")
    manifest = base / "dataset_manifest.jsonl"
    summary = base / "crawl_summary.json"
    batch = digest(manifest)[:20]
    files = []
    for row in records:
        source = base / row["local_path"]
        if digest(source) != row["sha256"]:
            raise ValueError(f"Source changed after manifest creation: {source}")
        files.append((row["path"], source))
    files += [(f"batches/{batch}_summary.json", summary), (f"batches/{batch}.jsonl", manifest),
              ("dataset_manifest.jsonl", manifest)]
    return publish_snapshot(agent, date, files, directories=BUCKETS)


def collect_drive_av(agent, directory, target_audio, target_video, day, lookback=7):
    """Hydrate independent raw AV from recent verified daily manifests, newest first."""
    from datetime import timedelta
    import json
    from crawler.drive_snapshot import _drive_index

    directory.mkdir(parents=True, exist_ok=True)
    mount = agent.colab_mount_path
    if not mount and (agent.sync_mode not in {"API_USER_OAUTH", "API_SERVICE_ACCOUNT"} or not agent.service):
        raise RuntimeError("Drive unavailable for wild AV intake")
    root = Path(mount) if mount else None
    service = None if mount else agent.service
    roots = {} if mount else _drive_index(service, agent.target_folder_id)
    rows, seen = [], set()
    counts = Counter()
    targets = {"audio": target_audio, "video": target_video}
    for age in range(lookback):
        date = (day - timedelta(days=age)).isoformat()
        if mount:
            manifest = root / date / "dataset_manifest.jsonl"
            if not manifest.is_file():
                continue
            archive = sorted((manifest.parent / "batches").glob("*.jsonl"))
            manifests = (p.read_bytes() for p in [manifest, *archive])
        else:
            if date not in roots:
                continue
            daily = _drive_index(service, roots[date]["id"])
            if "dataset_manifest.jsonl" not in daily or BUCKETS[0] not in daily:
                continue
            ids = [daily["dataset_manifest.jsonl"]["id"]]
            if "batches" in daily:
                archive = _drive_index(service, daily["batches"]["id"])
                ids.extend(entry["id"] for name, entry in archive.items() if name.endswith(".jsonl"))
            manifests = (service.files().get_media(fileId=fid, supportsAllDrives=True).execute(num_retries=3) for fid in ids)
            media_index = _drive_index(service, daily[BUCKETS[0]]["id"])
        for data in manifests:
            for line in data.splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                kind = r.get("type")
                if (kind not in targets or counts[kind] >= targets[kind] or r.get("subfolder") != BUCKETS[0] or
                        r.get("collection_kind") == "video_audio" or not r.get("sha256")):
                    continue
                sha = r["sha256"]
                name = r["filename"]
                if (len(sha) != 64 or name != sha + Path(name).suffix.lower() or
                        any(c not in "0123456789abcdef" for c in sha) or MEDIA_TYPES.get(Path(name).suffix) != kind):
                    raise ValueError("Invalid filename in Drive intake manifest")
                key = (kind, r["origin_id"])
                if key in seen:
                    continue
                dest = directory / name
                if not dest.exists() or digest(dest) != sha:
                    if mount:
                        content = (root / date / BUCKETS[0] / name).read_bytes()
                    else:
                        content = service.files().get_media(fileId=media_index[name]["id"], supportsAllDrives=True).execute(num_retries=3)
                    if hashlib.sha256(content).hexdigest() != sha:
                        raise IOError(f"Corrupt Drive sample {name}")
                    dest.write_bytes(content)
                seen.add(key)
                counts[kind] += 1
                rows.append({**r, "local_path": str(dest), "drive_path": f"{date}/{r['path']}"})
            if all(counts[k] >= target for k, target in targets.items()):
                return rows
    return rows
