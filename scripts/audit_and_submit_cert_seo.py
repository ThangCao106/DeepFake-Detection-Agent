# -*- coding: utf-8 -*-
"""
Audit, Junk Scrub & Batch Indexing CLI for DeepTrace Forensic Certificates.
Cleanly removes legacy soft-404 fabricated rows, audits indexable vs excluded counts,
verifies XML Sitemap Index & Chunks, and optionally dispatches IndexNow batch URLs.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.deepfake_memory import (
    count_indexable_certificates,
    get_all_certificates,
    purge_synthetic_junk_certificates,
)
from benchmark.google_indexing import publish_indexnow_urls
from forensics_kernel.certificate_seo import (
    CANONICAL_PUBLIC_ORIGIN,
    build_sitemap_certificates_chunk_xml,
    build_sitemap_index_xml,
    format_immutable_iso_utc,
)


def run_audit(
    base_origin: str = CANONICAL_PUBLIC_ORIGIN,
    purge_junk: bool = True,
    submit_indexnow: bool = False,
    limit: int = 500,
    db_path=None,
) -> dict:
    purged = purge_synthetic_junk_certificates(db_path=db_path) if purge_junk else 0
    total_indexable = count_indexable_certificates(db_path=db_path)
    total_all = len(get_all_certificates(limit=100000, exclude_pentest=False, db_path=db_path))
    excluded = max(0, total_all - total_indexable)

    latest = get_all_certificates(limit=1, exclude_pentest=True, db_path=db_path)
    latest_date = format_immutable_iso_utc(latest[0].get("created_at"))[:10] if latest else ""
    idx_xml = build_sitemap_index_xml(base_origin, total_indexable, chunk_size=500, latest_lastmod=latest_date)

    sample_chunk = get_all_certificates(limit=min(500, limit), offset=0, exclude_pentest=True, db_path=db_path)
    chunk_xml = build_sitemap_certificates_chunk_xml(base_origin, sample_chunk)

    indexnow_res = None
    if submit_indexnow:
        urls = [f"{base_origin.rstrip('/')}/", f"{base_origin.rstrip('/')}/certificates"] + [
            f"{base_origin.rstrip('/')}/certificate/{c['certificate_id']}"
            for c in get_all_certificates(limit=limit, offset=0, exclude_pentest=True, db_path=db_path)
            if c.get("certificate_id")
        ]
        indexnow_res = publish_indexnow_urls(urls)

    summary = {
        "purged_synthetic_junk": purged,
        "total_certificates_raw": total_all,
        "total_indexable_certificates": total_indexable,
        "excluded_pentest_or_invalid": excluded,
        "sitemap_chunks": max(1, (total_indexable + 499) // 500),
        "sitemap_index_valid": "<sitemapindex" in idx_xml and "/verify/" not in chunk_xml,
        "chunk_sample_locs": chunk_xml.count("<loc>"),
        "indexnow": indexnow_res,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit & submit clean canonical DeepTrace certificate URLs for search indexing.")
    parser.add_argument("--no-purge", action="store_true", help="Skip deleting legacy synthetic junk rows")
    parser.add_argument("--submit-indexnow", action="store_true", help="Submit canonical URLs to IndexNow API")
    parser.add_argument("--limit", type=int, default=500, help="Max canonical certificate URLs for chunk preview/IndexNow")
    args = parser.parse_args()
    res = run_audit(purge_junk=not args.no_purge, submit_indexnow=args.submit_indexnow, limit=args.limit)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
