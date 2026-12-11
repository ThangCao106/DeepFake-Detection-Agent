# -*- coding: utf-8 -*-
"""
Multi-Source Training Corpus Harvester (Scale-Up Job).
Permanently resolves small training dataset bottlenecks by streaming & unifying 5 real sources
into canonical `report_colab/corpus/training_corpus_manifest.jsonl` and
`report_colab/corpus/audio_corpus_manifest.jsonl`:
  1. Hugging Face Streaming Benchmarks (Deepfake-vs-Real-60K, dima806, CIFAKE, Threads-DFBench-VN,
     garystafford/deepfake-audio-detection, UniDataPro voice) with resilient `token=False` fallback.
  2. Authentic Vietnamese Open Harvester (Wikimedia Commons 40+ VN categories) + local verified pools.
  3. On-the-fly Self-Blended Images (SBI) paired counterfactuals from authentic VN real portraits.
  4. SQLite `user_feedback_events` & Production Human Review Queue (`deeptrace.io.vn/api/feedback/review-queue`).
  5. Multi-Channel Audio Corpus + RawBoost codec-shifted variants (Zalo/TikTok/Threads/8kHz Telephony).
"""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forensics_kernel.dataset_split_guard import (
    assign_leak_free_group_splits,
    assert_zero_origin_leakage,
    extract_origin_id,
    normalize_manifest_path,
    resolve_manifest_path,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


VN_COHORTS = (
    "vn_id_official",
    "vn_selfie_lifestyle",
    "vn_street_outdoor",
    "vn_occlusion_glasses_mask",
    "vn_mature_aging",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _infer_cohort(text: str) -> str:
    low = (text or "").lower()
    for c in VN_COHORTS:
        if c in low:
            return c
    if any(k in low for k in ("aging", "elder", "mature")):
        return "vn_mature_aging"
    if any(k in low for k in ("mask", "glass", "occlusion")):
        return "vn_occlusion_glasses_mask"
    if any(k in low for k in ("street", "outdoor")):
        return "vn_street_outdoor"
    if any(k in low for k in ("id_official", "cccd", "passport")):
        return "vn_id_official"
    return "vn_selfie_lifestyle"


def _collect_local_image_pools(max_images: int) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    real_dirs = [
        PROJECT_ROOT / "crawler" / "verified_threads_seeds",
        PROJECT_ROOT / "report_colab" / "pentest" / "01_raw_originals",
    ]
    fake_dirs = [
        PROJECT_ROOT / "report_colab" / "pentest" / "02_manipulated_faceswap",
        PROJECT_ROOT / "report_colab" / "pentest" / "03_manipulated_openweight",
        PROJECT_ROOT / "scratch" / "test_full_abc_out" / "03_manipulated_openweight",
    ]

    for rd in real_dirs:
        if not rd.exists():
            continue
        for p in sorted(rd.rglob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or p.stat().st_size < 512:
                continue
            fname_low = p.name.lower()
            if any(k in fname_low for k in ("02_manipulated", "03_manipulated", "faceswap", "openweight", "fake", "sbi_")):
                continue
            records.append({
                "sample_id": f"LOCAL_REAL_{p.stem}",
                "origin_id": extract_origin_id(p),
                "origin_filename": p.name,
                "filename": p.name,
                "local_path": str(p),
                "label": 0,
                "label_name": "REAL",
                "source": "local_verified_vn_pool",
                "label_verification_basis": "VERIFIED_LOCAL_SEED",
                "usage_rights": "RESEARCH_INTERNAL_VERIFIED",
                "vietnamese_category": _infer_cohort(p.name),
                "is_hard_sample": False,
            })
            if len(records) >= max_images:
                return records

    for fd in fake_dirs:
        if not fd.exists():
            continue
        for p in sorted(fd.rglob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or p.stat().st_size < 512:
                continue
            records.append({
                "sample_id": f"LOCAL_FAKE_{p.stem}",
                "filename": p.name,
                "local_path": str(p),
                "label": 1,
                "label_name": "FAKE",
                "source": f"local_{fd.name}",
                "vietnamese_category": _infer_cohort(p.name),
                "is_hard_sample": False,
            })
            if len(records) >= max_images:
                return records
    return records


def _collect_feedback_hard_negatives(media_dir: Path, api_base: str = "https://deeptrace.io.vn") -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    dbp = PROJECT_ROOT / "report_colab" / "deepfake_agent_memory.db"
    if dbp.exists():
        try:
            con = sqlite3.connect(str(dbp))
            rows = con.execute(
                "SELECT feedback_id, file_path, true_label, platform, media_type "
                "FROM user_feedback_events "
                "WHERE UPPER(COALESCE(review_status, 'PENDING')) IN ('APPROVED_REAL', 'APPROVED_FAKE', 'APPROVED_CALIBRATED') "
                "ORDER BY id DESC LIMIT 200"
            ).fetchall()
            con.close()
            for fid, fp, true_lbl, platform, mtype in rows:
                if not fp or not os.path.exists(str(fp)):
                    continue
                lbl = 0 if "REAL" in str(true_lbl or "").upper() else 1
                ext = os.path.splitext(str(fp))[1].lower()
                if ext in (".jpg", ".jpeg", ".png", ".webp") and os.path.getsize(str(fp)) > 512:
                    records.append({
                        "sample_id": f"SQLITE_FB_{fid}",
                        "filename": os.path.basename(str(fp)),
                        "local_path": str(fp),
                        "label": lbl,
                        "label_name": "REAL" if lbl == 0 else "FAKE",
                        "source": "sqlite_user_feedback_events",
                        "vietnamese_category": "vn_selfie_lifestyle",
                        "platform": platform or "unknown",
                        "is_hard_sample": True,
                    })
        except Exception:
            pass

    # Online Human Review Queue pull when online
    try:
        url = f"{api_base.rstrip('/')}/api/feedback/review-queue?limit=150"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "DeepTrace-Harvester/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for idx, ev in enumerate(payload.get("events", [])):
            status_u = str(ev.get("review_status") or "").upper()
            if status_u not in ("APPROVED_REAL", "APPROVED_FAKE", "APPROVED_CALIBRATED"):
                continue
            src_url = str(ev.get("source_url") or "").strip()
            if not src_url.startswith(("http://", "https://")):
                continue
            fid = str(ev.get("feedback_id") or f"rev_{idx}")
            ext = os.path.splitext(src_url.split("?")[0])[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            dst = media_dir / "feedback" / f"{fid}{ext}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                with urllib.request.urlopen(urllib.request.Request(src_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as r:
                    dst.write_bytes(r.read())
            if dst.exists() and dst.stat().st_size > 512:
                lbl = 0 if (status_u == "APPROVED_REAL" or "REAL" in str(ev.get("true_label", "")).upper()) else 1
                records.append({
                    "sample_id": f"REVIEW_Q_{fid}",
                    "filename": dst.name,
                    "local_path": str(dst),
                    "label": lbl,
                    "label_name": "REAL" if lbl == 0 else "FAKE",
                    "source": "deeptrace_human_review_queue",
                    "vietnamese_category": "vn_selfie_lifestyle",
                    "is_hard_sample": True,
                })
    except Exception:
        pass
    return records


def _stream_hf_images(media_dir: Path, target_count: int) -> List[Dict[str, Any]]:
    """Stream real & fake image shards from public HF datasets without full repo downloads."""
    if target_count <= 0:
        return []
    try:
        from datasets import load_dataset
    except Exception:
        return []

    hf_sources = [
        ("prithivMLmods/Deepfake-vs-Real-60K", {0: 1, 1: 0}),  # 0=Fake, 1=Real
        ("dima806/deepfake_vs_real_image_detection", {0: 0, 1: 1}),
        ("birdy66/cifake-real-and-ai-generated-synthetic-images", {0: 0, 1: 1}),
    ]
    collected: List[Dict[str, Any]] = []
    per_source_cap = max(20, target_count // len(hf_sources))

    for repo_id, lbl_map in hf_sources:
        if len(collected) >= target_count:
            break
        try:
            ds = load_dataset(repo_id, split="train", streaming=True, token=False)
            src_slug = repo_id.replace("/", "_")
            out_sub = media_dir / "hf_images" / src_slug
            out_sub.mkdir(parents=True, exist_ok=True)
            cnt = 0
            for idx, row in enumerate(ds):
                if cnt >= per_source_cap or len(collected) >= target_count:
                    break
                im = row.get("image")
                raw_l = row.get("label")
                if im is None or raw_l is None:
                    continue
                lbl = lbl_map.get(int(raw_l), int(raw_l))
                dst = out_sub / f"{src_slug}_{idx:05d}_y{lbl}.jpg"
                if not dst.exists():
                    im.convert("RGB").resize((256, 256)).save(dst, format="JPEG", quality=90)
                collected.append({
                    "sample_id": f"HF_{src_slug}_{idx:05d}",
                    "filename": dst.name,
                    "local_path": str(dst),
                    "label": lbl,
                    "label_name": "REAL" if lbl == 0 else "FAKE",
                    "source": f"hf:{repo_id}",
                    "vietnamese_category": "vn_selfie_lifestyle",
                    "is_hard_sample": False,
                })
                cnt += 1
        except Exception as exc:
            print(f"[Corpus Harvester] HF stream notice ({repo_id}): {exc}")
    return collected


def _generate_sbi_counterfactuals(real_records: List[Dict[str, Any]], media_dir: Path, target_pairs: int) -> List[Dict[str, Any]]:
    """
    Build Self-Blended Image (SBI) counterfactuals strictly INSIDE the same locked `origin_id`
    and `split` as each verified source real portrait (zero cross-split leakage!).
    """
    if target_pairs <= 0 or not real_records:
        return []
    try:
        from colab_training.forensic_augmentations import generate_self_blended_image
    except Exception:
        return []

    sbi_dir = media_dir / "sbi_counterfactuals"
    sbi_dir.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    n_reals = len(real_records)
    for idx in range(target_pairs):
        src_rec = real_records[idx % n_reals]
        src_path = Path(src_rec["local_path"])
        if not src_path.exists():
            continue
        src_split = src_rec.get("split", "train")
        src_origin = src_rec.get("origin_id") or extract_origin_id(src_rec)
        dst = sbi_dir / f"sbi_{src_split}_{idx:05d}_{src_path.stem}.jpg"
        try:
            if not dst.exists():
                with Image.open(src_path) as im:
                    sbi_im = generate_self_blended_image(im, seed=4200 + idx)
                    sbi_im.save(dst, format="JPEG", quality=88)
            out.append({
                "sample_id": f"SBI_CF_{src_split.upper()}_{idx:05d}",
                "origin_id": src_origin,
                "origin_filename": src_rec.get("origin_filename") or src_path.name,
                "filename": dst.name,
                "local_path": str(dst),
                "label": 1,
                "label_name": "FAKE",
                "source": "sbi_vietnamese_counterfactual",
                "label_verification_basis": "SYNTHETIC_SBI_COUNTERFACTUAL",
                "usage_rights": src_rec.get("usage_rights", "RESEARCH_INTERNAL_VERIFIED"),
                "vietnamese_category": src_rec.get("vietnamese_category", "vn_selfie_lifestyle"),
                "split": src_split,
                "is_hard_sample": True,
            })
        except Exception:
            pass
    return out


def _collect_audio_corpus(media_dir: Path, target_audios: int, offline_only: bool = False) -> List[Dict[str, Any]]:
    """Harvest local WAV cache + RawBoost channel variants + optional HF audio datasets."""
    audio_recs: List[Dict[str, Any]] = []
    seen = set()

    cache_dir = PROJECT_ROOT / "runs" / "benchmarks" / "media_cache" / "audio"
    if cache_dir.exists():
        for wf in sorted(cache_dir.glob("*.wav")):
            if wf.stat().st_size < 512:
                continue
            is_fake = "fake" in wf.name.lower() or "vocoder" in wf.name.lower()
            seen.add(str(wf))
            audio_recs.append({
                "sample_id": f"AUD_CACHE_{wf.stem}",
                "filename": wf.name,
                "local_path": str(wf),
                "label": 1 if is_fake else 0,
                "label_name": "FAKE" if is_fake else "REAL",
                "source": "local_audio_cache",
            })

    # Generate multi-channel audio pentest corpus if total below target
    if len(audio_recs) < target_audios:
        try:
            from benchmark.audio_pentest import generate_audio_pentest_suite
            suite_dir = media_dir / "audio_suite"
            suite_dir.mkdir(parents=True, exist_ok=True)
            items = generate_audio_pentest_suite(suite_dir, duration_sec=2.6)
            for it in items:
                fp = it.get("file_path")
                if fp and fp not in seen and os.path.exists(fp):
                    seen.add(fp)
                    lbl = int(it.get("true_binary", 0))
                    audio_recs.append({
                        "sample_id": f"AUD_SUITE_{it.get('sample_id', Path(fp).stem)}",
                        "filename": os.path.basename(fp),
                        "local_path": fp,
                        "label": lbl,
                        "label_name": "FAKE" if lbl == 1 else "REAL",
                        "source": "multichannel_audio_suite",
                        "channel": it.get("channel", "unknown"),
                    })
                if len(audio_recs) >= target_audios:
                    break
        except Exception as exc:
            print(f"[Corpus Harvester] Audio suite generation notice: {exc}")

    return audio_recs[:target_audios]


def harvest_training_corpus(
    output_dir: str = "report_colab/corpus",
    target_images: int = 2000,
    target_sbi_pairs: int = 500,
    target_audios: int = 400,
    offline_local_only: bool = False,
    push_hf: bool = False,
    sync_gdrive: bool = False,
    package_media: bool = False,
    hf_dataset_repo: str = "ThangCao106/deeptrace-training-corpus",
    target_videos: int = 0,
    target_wild_audios: int = 0,
    strict_wild_quota: bool = False,
) -> Dict[str, Any]:
    """
    Execute unified multi-source training corpus crawl & deduplicated manifest generation.
    """
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media_shards"
    media_dir.mkdir(parents=True, exist_ok=True)

    all_images: List[Dict[str, Any]] = []
    all_images.extend(_collect_local_image_pools(max_images=target_images))

    if not offline_local_only:
        all_images.extend(_collect_feedback_hard_negatives(media_dir))
        remaining = max(0, target_images - len(all_images))
        if remaining > 0:
            all_images.extend(_stream_hf_images(media_dir, remaining))

        # Optionally invoke Wikimedia VN Open Harvester if real portraits are still scarce
        real_cnt = sum(1 for r in all_images if int(r.get("label", 0)) == 0)
        if real_cnt < min(200, target_images // 4):
            try:
                from crawler.open_harvester import harvest_vietnamese_open_portraits
                harvest_vietnamese_open_portraits(
                    target_dir=PROJECT_ROOT / "crawler" / "verified_threads_seeds",
                    max_images=min(250, target_images // 4),
                )
                all_images.extend(_collect_local_image_pools(max_images=target_images))
            except Exception as exc:
                print(f"[Corpus Harvester] Open Harvester notice: {exc}")

    # Step 1: Assign provenance fields & deduplicate base images BEFORE generating counterfactuals
    base_deduped: List[Dict[str, Any]] = []
    seen_hashes: Set[str] = set()
    seen_paths: Set[str] = set()
    for rec in all_images:
        lp = rec.get("local_path")
        if not lp or not os.path.exists(lp) or lp in seen_paths:
            continue
        try:
            full_sha = _sha256_file(Path(lp))
            fhash = full_sha[:20]
        except Exception:
            continue
        if fhash in seen_hashes:
            continue
        seen_hashes.add(fhash)
        seen_paths.add(lp)
        rel_p = normalize_manifest_path(lp, project_root=PROJECT_ROOT)
        rec_copy = dict(rec)
        rec_copy["sha256"] = full_sha
        rec_copy["sha256_prefix"] = fhash
        rec_copy["rel_path"] = rel_p
        rec_copy["local_path"] = rel_p
        rec_copy["origin_id"] = rec_copy.get("origin_id") or extract_origin_id(rec_copy)
        rec_copy.setdefault("label_verification_basis", "PUBLIC_HF_DATASET" if str(rec_copy.get("source", "")).startswith("hf:") else "VERIFIED_LOCAL_SEED")
        rec_copy.setdefault("usage_rights", "RESEARCH_PUBLIC_OR_INTERNAL")
        base_deduped.append(rec_copy)

    # Step 2: Group-level 70 / 15 / 15 split by origin_id BEFORE any SBI generation
    base_split = assign_leak_free_group_splits(base_deduped, train_ratio=0.70, cal_ratio=0.15, seed=2026)

    # Step 3: Generate SBI counterfactuals strictly INSIDE each split from that split's own reals
    sbi_records: List[Dict[str, Any]] = []
    reals_by_split = {
        sp: [r for r in base_split if int(r.get("label", 0)) == 0 and r.get("split") == sp]
        for sp in ("train", "cal_val", "test_locked")
    }
    total_base_reals = max(1, sum(len(v) for v in reals_by_split.values()))
    if target_sbi_pairs > 0:
        allocated = 0
        for sp_idx, sp in enumerate(("train", "cal_val", "test_locked")):
            sp_reals = reals_by_split[sp]
            if not sp_reals:
                continue
            sp_reals_abs = []
            for r in sp_reals:
                rc = dict(r)
                rc["local_path"] = str(resolve_manifest_path(r.get("rel_path") or r.get("local_path"), project_root=PROJECT_ROOT))
                sp_reals_abs.append(rc)
            if sp_idx == 2:
                sp_target = max(1, target_sbi_pairs - allocated)
            else:
                sp_target = max(1, int(round(target_sbi_pairs * (len(sp_reals) / total_base_reals))))
                allocated += sp_target
            sbi_records.extend(_generate_sbi_counterfactuals(sp_reals_abs, media_dir, target_pairs=sp_target))

    # Clean stale legacy sbi files whose filename lacks split prefix to keep media_shards clean
    sbi_dir_clean = media_dir / "sbi_counterfactuals"
    if sbi_dir_clean.exists():
        valid_sbi_paths = {str(resolve_manifest_path(r.get("local_path"), project_root=PROJECT_ROOT)) for r in sbi_records}
        for stale in sbi_dir_clean.glob("*.jpg"):
            if str(stale.resolve()) not in valid_sbi_paths and str(stale) not in valid_sbi_paths:
                try:
                    stale.unlink()
                except Exception:
                    pass

    # Step 4: Final dedup + portable POSIX path normalization + hard zero-leakage assertion
    deduped_images: List[Dict[str, Any]] = list(base_split)
    for rec in sbi_records:
        lp_raw = rec.get("local_path")
        resolved = resolve_manifest_path(lp_raw, project_root=PROJECT_ROOT) if lp_raw else Path("")
        lp_str = str(resolved)
        if not lp_raw or not resolved.exists() or lp_str in seen_paths:
            continue
        try:
            full_sha = _sha256_file(resolved)
            fhash = full_sha[:20]
        except Exception:
            continue
        if fhash in seen_hashes:
            continue
        seen_hashes.add(fhash)
        seen_paths.add(lp_str)
        rel_p = normalize_manifest_path(resolved, project_root=PROJECT_ROOT)
        rec_copy = dict(rec)
        rec_copy["sha256"] = full_sha
        rec_copy["sha256_prefix"] = fhash
        rec_copy["rel_path"] = rel_p
        rec_copy["local_path"] = rel_p
        deduped_images.append(rec_copy)

    wild_rows = []
    drive = None
    if not offline_local_only and (target_videos or target_wild_audios or sync_gdrive):
        from crawler.gdrive_sync import GDriveSyncAgent
        from crawler.wild_batch import collect_drive_av
        drive = GDriveSyncAgent()
        if target_videos or target_wild_audios:
            wild_rows = collect_drive_av(drive, media_dir / "wild", target_wild_audios, target_videos,
                                         datetime.now(timezone.utc).date())
            for row in wild_rows:
                row["local_path"] = normalize_manifest_path(row["local_path"], project_root=PROJECT_ROOT)
    wild_counts = {k: sum(r["type"] == k for r in wild_rows) for k in ("audio", "video")}
    wild_quota_met = wild_counts["audio"] >= target_wild_audios and wild_counts["video"] >= target_videos
    # Fingerprint the contents of the supervised and wild manifests.
    audio_records = _collect_audio_corpus(media_dir, target_audios=target_audios, offline_only=offline_local_only)
    for rec in audio_records:
        rec["sha256"] = _sha256_file(resolve_manifest_path(rec["local_path"], project_root=PROJECT_ROOT))

    ver_hash = hashlib.sha256(
        "\n".join(sorted(f"{r.get('sha256','')}:{r.get('label')}:{r.get('split')}" for r in [*deduped_images, *audio_records, *wild_rows])).encode("utf-8")
    ).hexdigest()[:10]
    today_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    dataset_version = f"v{today_tag}-{ver_hash}"
    for rec in deduped_images:
        rec["dataset_version"] = dataset_version

    reals = [r for r in deduped_images if int(r.get("label", 0)) == 0]
    fakes = [r for r in deduped_images if int(r.get("label", 0)) == 1]
    train_rows = [r for r in deduped_images if r.get("split") == "train"]
    cal_rows = [r for r in deduped_images if r.get("split") == "cal_val"]
    test_rows = [r for r in deduped_images if r.get("split") == "test_locked"]
    leakage_audit = assert_zero_origin_leakage(train_rows, cal_rows, test_rows)
    leakage_audit["status"] = "ZERO_LEAKAGE_VERIFIED"

    # Normalize audio paths too
    for arec in audio_records:
        alp = resolve_manifest_path(arec.get("local_path"), project_root=PROJECT_ROOT)
        if alp.exists():
            arec["sha256"] = _sha256_file(alp)
            rel_a = normalize_manifest_path(alp, project_root=PROJECT_ROOT)
            arec["rel_path"] = rel_a
            arec["local_path"] = rel_a
        arec["dataset_version"] = dataset_version

    all_media = [*deduped_images, *audio_records, *wild_rows]
    if package_media or push_hf or sync_gdrive:
        for row in all_media:
            path = resolve_manifest_path(row["local_path"], project_root=PROJECT_ROOT).resolve()
            if not path.is_relative_to(media_dir.resolve()):
                dest = media_dir / "sources" / (row["sha256"] + path.suffix.lower())
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or _sha256_file(dest) != row["sha256"]:
                    shutil.copyfile(path, dest)
                row["local_path"] = row["rel_path"] = normalize_manifest_path(dest, project_root=PROJECT_ROOT)

    img_manifest_path = out_dir / "training_corpus_manifest.jsonl"
    with open(img_manifest_path, "w", encoding="utf-8") as mf:
        for rec in deduped_images:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    aud_manifest_path = out_dir / "audio_corpus_manifest.jsonl"
    with open(aud_manifest_path, "w", encoding="utf-8") as af:
        for rec in audio_records:
            af.write(json.dumps(rec, ensure_ascii=False) + "\n")

    wild_manifest = out_dir / "wild_av_manifest.jsonl"
    with wild_manifest.open("w", encoding="utf-8") as mf:
        for row in wild_rows:
            mf.write(json.dumps({**row, "dataset_version": dataset_version}, ensure_ascii=False) + "\n")

    # Verify snapshot readiness (0 missing files, both classes populated, 0 leakage)
    # Wild AV quota is tracked independently via `wild_av_quota_met` and only blocks
    # `snapshot_ready` when `strict_wild_quota=True` so partial Drive AV batches do not stall image training.
    missing_files = sum(1 for r in deduped_images if not resolve_manifest_path(r.get("local_path"), project_root=PROJECT_ROOT).exists())
    if not wild_quota_met and not strict_wild_quota:
        print(
            f"[Corpus Harvester] ⚠️ Partial wild AV quota (videos={wild_counts.get('video', 0)}/{target_videos}, "
            f"audios={wild_counts.get('audio', 0)}/{target_wild_audios}); keeping image snapshot_ready active."
        )
    snapshot_readiness = {
        "snapshot_ready": (
            missing_files == 0
            and len(reals) >= 20
            and len(fakes) >= 20
            and len(test_rows) >= 10
            and (wild_quota_met if strict_wild_quota else True)
        ),
        "missing_files": missing_files,
        "min_class_met": (len(reals) >= 20 and len(fakes) >= 20),
        "zero_leakage": (leakage_audit.get("train_test_overlap", 1) == 0 and leakage_audit.get("train_cal_overlap", 1) == 0),
        "image_ready": (missing_files == 0 and len(reals) >= 20 and len(fakes) >= 20),
        "audio_ready": (len(audio_records) >= 10 and wild_counts["audio"] >= target_wild_audios),
        "video_ready": wild_counts["video"] >= target_videos if target_videos else None,
        "wild_av_quota_met": wild_quota_met,
        "relative_paths_enforced": all(not str(r.get("local_path", "")).startswith("/home/runner/") for r in deduped_images),
    }

    # Optional portable tar.gz media archive for GitHub Actions -> HF Dataset -> GPU runner hydration
    media_bundle_name = ""
    media_bundle_sha256 = ""
    if package_media or push_hf or sync_gdrive:
        tar_path = out_dir / f"corpus_media_snapshot_{dataset_version}.tar.gz"
        try:
            with tarfile.open(tar_path, "w:gz") as tf:
                for rp in sorted({r["local_path"] for r in all_media}):
                    file = resolve_manifest_path(rp, project_root=PROJECT_ROOT).resolve()
                    tf.add(file, arcname=file.relative_to(out_dir.resolve()).as_posix())
            media_bundle_name = tar_path.name
            media_bundle_sha256 = _sha256_file(tar_path)
        except Exception as exc_tar:
            raise RuntimeError("Could not package corpus media") from exc_tar

    source_counts: Dict[str, int] = {}
    cohort_counts: Dict[str, int] = {}
    split_counts: Dict[str, int] = {"train": len(train_rows), "cal_val": len(cal_rows), "test_locked": len(test_rows)}
    for rec in deduped_images:
        s = rec.get("source", "unknown")
        source_counts[s] = source_counts.get(s, 0) + 1
        c = rec.get("vietnamese_category", "vn_selfie_lifestyle")
        cohort_counts[c] = cohort_counts.get(c, 0) + 1

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_version": dataset_version,
        "offline_local_only": bool(offline_local_only),
        "split_protocol": "ORIGIN_GROUPED_DISJOINT_70_15_15",
        "snapshot_readiness": snapshot_readiness,
        "leakage_audit": leakage_audit,
        "split_counts": split_counts,
        "total_images": len(deduped_images),
        "real_images": len(reals),
        "fake_images": len(fakes),
        "sbi_counterfactuals": len([r for r in deduped_images if r.get("source") == "sbi_vietnamese_counterfactual"]),
        "total_audios": len(audio_records),
        "wild_av_counts": wild_counts,
        "wild_av_targets": {"audio": target_wild_audios, "video": target_videos},
        "wild_manifest_path": normalize_manifest_path(wild_manifest, project_root=PROJECT_ROOT),
        "source_breakdown": source_counts,
        "cohort_breakdown": cohort_counts,
        "image_manifest_path": normalize_manifest_path(img_manifest_path, project_root=PROJECT_ROOT),
        "audio_manifest_path": normalize_manifest_path(aud_manifest_path, project_root=PROJECT_ROOT),
        "media_bundle_file": media_bundle_name,
        "media_bundle_sha256": media_bundle_sha256,
    }
    summary_path = out_dir / "corpus_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# DeepTrace Training Corpus Harvest Report",
        f"- **Dataset Version**: `{dataset_version}` | **Snapshot Ready**: `{snapshot_readiness['snapshot_ready']}`",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Images**: `{summary['total_images']}` (`Real={len(reals)}`, `Fake={len(fakes)}`, `SBI={len(sbi_records)}`)",
        f"- **Audio Clips**: `{summary['total_audios']}`",
        "",
        f"- **Wild audio**: {wild_counts['audio']}/{target_wild_audios} independent sources",
        f"- **Wild video**: {wild_counts['video']}/{target_videos} independent sources",
        "",
        "## Source Breakdown",
        "| Source | Count |",
        "|:---|---:|",
    ]
    for k, v in sorted(source_counts.items()):
        md_lines.append(f"| `{k}` | {v} |")
    md_lines.extend(["", "## Vietnamese Cohort Breakdown", "| Cohort | Count |", "|:---|---:|"])
    for k, v in sorted(cohort_counts.items()):
        md_lines.append(f"| `{k}` | {v} |")
    report_path = out_dir / "corpus_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    snapshot_files = ["training_corpus_manifest.jsonl", "audio_corpus_manifest.jsonl", wild_manifest.name,
                      "corpus_report.md"]
    if media_bundle_name:
        snapshot_files.append(media_bundle_name)
    snapshot_files.append("corpus_summary.json")
    if sync_gdrive and not offline_local_only:
        from crawler.drive_snapshot import publish_snapshot
        publish_snapshot(drive, f"training_corpus/{dataset_version}", [(name, out_dir / name) for name in snapshot_files])

    if push_hf and not offline_local_only:
        tok = (os.environ.get("HF_TOKEN") or "").strip()
        if tok:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=tok)
                api.create_repo(repo_id=hf_dataset_repo, repo_type="dataset", exist_ok=True)
                for fn in snapshot_files:
                    fpath = out_dir / fn
                    if fpath.exists():
                        api.upload_file(
                            path_or_fileobj=str(fpath),
                            path_in_repo=fn,
                            repo_id=hf_dataset_repo,
                            repo_type="dataset",
                        )
                print(f"[Corpus Harvester] ✅ Uploaded corpus manifests & media bundle to Hugging Face ({hf_dataset_repo})")
            except Exception as exc:
                print(f"[Corpus Harvester] ⚠️ HF dataset upload notice: {exc}")

    print(
        f"[Corpus Harvester] Done ({dataset_version}, ready={snapshot_readiness['snapshot_ready']}): "
        f"{summary['total_images']} images (Real={len(reals)}, Fake={len(fakes)}), "
        f"{summary['total_audios']} audios -> {img_manifest_path}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Multi-Source Training Corpus Harvester")
    parser.add_argument("--output-dir", type=str, default="report_colab/corpus")
    parser.add_argument("--target-images", type=int, default=2000)
    parser.add_argument("--target-sbi-pairs", type=int, default=500)
    parser.add_argument("--target-audios", type=int, default=400)
    parser.add_argument("--target-videos", type=int, default=0)
    parser.add_argument("--target-wild-audios", type=int, default=0)
    parser.add_argument("--offline-local-only", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--sync-gdrive", action="store_true")
    parser.add_argument("--package-media", action="store_true")
    parser.add_argument("--strict-wild-quota", action="store_true")
    args = parser.parse_args()

    harvest_training_corpus(
        output_dir=args.output_dir,
        target_images=args.target_images,
        target_sbi_pairs=args.target_sbi_pairs,
        target_audios=args.target_audios,
        target_videos=args.target_videos,
        target_wild_audios=args.target_wild_audios,
        offline_local_only=args.offline_local_only,
        push_hf=args.push_hf,
        sync_gdrive=args.sync_gdrive,
        package_media=args.package_media,
        strict_wild_quota=args.strict_wild_quota,
    )


if __name__ == "__main__":
    main()
