# -*- coding: utf-8 -*-
"""
Pure-Stdlib Forensic Certificate SEO, Sitemap Index & Crawlability Engine.
100% compatible with bare `python -S` CI regression checks (stdlib only).

Addresses Google Search Console indexing bottlenecks for `deeptrace.io.vn`:
  1. Eliminates duplicate `/verify/<id>` vs `/certificate/<id>` sitemap waste.
  2. Filters synthetic soft-404 and automated pentest harness records from sitemaps.
  3. Provides immutable UTC timestamps, conditional ETag generation, unique titles/descriptions,
     conditional ClaimReview Schema.org JSON-LD, and scalable XML Sitemap Index + Chunks.
"""

import hashlib
import html
import json
import re
from datetime import datetime, timezone
from email.utils import format_datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

CANONICAL_PUBLIC_ORIGIN = "https://deeptrace.io.vn"

_PENTEST_MARKERS = (
    "short_vid_pentest_",
    "audio_pentest_",
    "pentest_img_fake_",
)

_RE_SYNTH_SHA = re.compile(r"^662cbe7b.+a8f902472e389b0129$", re.IGNORECASE)
_RE_SAFE_CERT_ID = re.compile(r"^[A-Za-z0-9_-]{4,80}$")


def resolve_public_origin(host_header: str = "") -> str:
    """Resolve canonical public HTTPS origin, normalizing retired/proxy hostnames to deeptrace.io.vn."""
    host = (host_header or "").strip().lower().split(",")[0].strip()
    host_no_port = host.split(":")[0]
    if host_no_port in ("localhost", "127.0.0.1"):
        return f"http://{host}"
    if not host or "dtpsoft.vn" in host_no_port or host_no_port in ("deepfake-web-ui", "observability"):
        return CANONICAL_PUBLIC_ORIGIN
    return f"https://{host}"


def is_valid_certificate_id_format(cert_id: str) -> bool:
    """Guard against arbitrary garbage/scanner paths before querying or rendering."""
    cid = (cert_id or "").strip()
    return bool(_RE_SAFE_CERT_ID.match(cid))


def is_indexable_certificate(rec: Dict[str, Any]) -> bool:
    """
    Determine whether a certificate row represents a genuine indexable forensic record.
    Excludes non-CERT probes, fabricated soft-404 SHA-256 hashes, and pentest harness artifacts.
    """
    if not isinstance(rec, dict):
        return False
    cid = str(rec.get("certificate_id") or "").strip().upper()
    if not cid.startswith("CERT-"):
        return False
    if "NONEXISTENT" in cid or "FAKE-TEST" in cid:
        return False

    sha = str(
        rec.get("media_sha256")
        or (rec.get("media_integrity") or {}).get("sha256")
        or ""
    ).strip()
    if sha and _RE_SYNTH_SHA.match(sha):
        return False

    meta_blob = " ".join(
        [
            str(rec.get("image_metadata_json") or ""),
            str(rec.get("full_certificate_json") or ""),
            str(rec.get("media_filename") or ""),
            str((rec.get("image_metadata") or {}).get("media_filename") or ""),
            str((rec.get("video_metadata") or {}).get("filename") or ""),
            str((rec.get("audio_metadata") or {}).get("filename") or ""),
        ]
    ).lower()
    if any(marker in meta_blob for marker in _PENTEST_MARKERS):
        return False
    return True


def _parse_datetime_utc(raw_ts: Any) -> Optional[datetime]:
    """Parse common SQLite/ISO timestamp strings deterministically into UTC datetime."""
    if raw_ts is None:
        return None
    s = str(raw_ts).strip()
    if not s:
        return None
    s_clean = s.replace(" UTC", "").replace("Z", "+00:00").strip()
    for candidate in (s_clean, s_clean.split(".")[0]):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt
        except Exception:
            pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s_clean[:19], fmt).replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return None


def format_immutable_iso_utc(raw_ts: Any, fallback: str = "2026-11-01T00:00:00Z") -> str:
    """Return deterministic ISO-8601 UTC timestamp without mutating on each crawler fetch."""
    dt = _parse_datetime_utc(raw_ts)
    if dt is None:
        return fallback
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_rfc2822_utc(raw_ts: Any) -> Optional[str]:
    """Format timestamp for HTTP Last-Modified header."""
    dt = _parse_datetime_utc(raw_ts)
    if dt is None:
        return None
    return format_datetime(dt, usegmt=True)


def compute_certificate_etag(
    cert_id: str,
    timestamp: Any,
    verdict: str,
    sha256_hash: str,
    lang: str = "vi",
) -> str:
    """Compute stable strong ETag for conditional HTTP 304 responses."""
    raw = f"v3|{cert_id}|{timestamp}|{verdict}|{sha256_hash}|{lang}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f'"{digest}"'


def infer_modality_vi(cert: Dict[str, Any]) -> Tuple[str, str]:
    """Infer modality slug and Vietnamese human-readable label."""
    cid_upper = str(cert.get("certificate_id") or "").upper()
    explicit = str(cert.get("media_type") or "").strip().lower()
    if explicit == "video" or any(tok in cid_upper for tok in ("-VID-", "-CALL-", "-LIVE-")) or cert.get("video_metadata"):
        if "-CALL-" in cid_upper:
            return ("video", "Cuộc Gọi Video")
        if "-LIVE-" in cid_upper:
            return ("video", "Luồng Trực Tiếp")
        return ("video", "Video")
    if explicit == "audio" or "-AUD-" in cid_upper or cert.get("audio_metadata"):
        return ("audio", "Âm Thanh")
    return ("image", "Ảnh Số")


def verdict_to_vi_label(verdict: str) -> Tuple[str, bool]:
    """Map internal verdict string to clear Vietnamese verdict + is_fake flag."""
    v = (verdict or "").upper()
    is_fake = any(tok in v for tok in ("SUSPECTED", "DETECTED", "FAKE", "SYNTHETIC"))
    if is_fake:
        return ("NGHI NGỜ GIẢ MẠO (DEEPFAKE)", True)
    return ("XÁC THỰC NGUYÊN BẢN (CHÂN THẬT)", False)


def certificate_locale(lang: Any) -> str:
    return "en" if str(lang or "").strip().lower() == "en" else "vi"


def certificate_modality_label(cert: Dict[str, Any], lang: str) -> str:
    _, vi = infer_modality_vi(cert)
    return {
        "Ảnh Số": "Image", "Âm Thanh": "Audio", "Video": "Video",
        "Cuộc Gọi Video": "Video call", "Luồng Trực Tiếp": "Live stream",
    }[vi] if lang == "en" else vi


def certificate_verdict_label(verdict: Any, lang: str) -> Tuple[str, bool]:
    label, is_fake = verdict_to_vi_label(str(verdict or ""))
    if lang == "en":
        label = "Suspected deepfake" if is_fake else "Likely authentic"
    return label, is_fake


def build_certificate_seo_payload(cert: Dict[str, Any], base_origin: str = CANONICAL_PUBLIC_ORIGIN, lang: str = "vi") -> Dict[str, Any]:
    """
    Build unique, indexable SEO metadata, conditional Schema.org JSON-LD, and distinct
    forensic summary copy for a single certificate SSR page in the selected language.
    """
    cid = str(cert.get("certificate_id") or "").strip()
    origin = (base_origin or CANONICAL_PUBLIC_ORIGIN).rstrip("/")
    lang = certificate_locale(lang)
    en = lang == "en"
    certificate_url = f"{origin}/certificate/{cid}"
    canonical_url = certificate_url + ("?lang=en" if en else "")

    verdict_raw = str(cert.get("auditable_verdict") or "VERIFIED")
    verdict_vi, is_fake = verdict_to_vi_label(verdict_raw)
    mod_slug, mod_vi = infer_modality_vi(cert)
    modality = certificate_modality_label(cert, lang)
    verdict = certificate_verdict_label(verdict_raw, lang)[0]

    risk_val = float(cert.get("composite_risk_score") or 0.0)
    risk_val = max(0.0, min(1.0, risk_val))
    risk_pct = f"{risk_val * 100:.2f}"
    rating_val = f"{max(1, min(5, int((1.0 - risk_val) * 5)))}"

    raw_ts = cert.get("timestamp") or cert.get("created_at") or ""
    iso_utc = format_immutable_iso_utc(raw_ts)
    date_only = iso_utc[:10]

    sha256_hash = str(
        (cert.get("media_integrity") or {}).get("sha256")
        or cert.get("media_sha256")
        or (cert.get("audio_metadata") or {}).get("sha256")
        or (cert.get("video_metadata") or {}).get("sha256")
        or "N/A"
    ).strip()
    sha_short = sha256_hash[:12] if sha256_hash and sha256_hash != "N/A" else "N/A"

    source_url = str(
        cert.get("source_url")
        or (cert.get("media_integrity") or {}).get("source_url")
        or ""
    ).strip()
    compliance = str(cert.get("compliance_standard") or "EU AI Act Article 50 & DSA Auditable Media")
    ev = cert.get("multi_dimensional_evidence") or {}
    passive = ev.get("passive_model_score") or {}
    conf_pct = f"{float(passive.get('confidence', max(risk_val, 1.0 - risk_val))) * 100:.1f}%"

    seo_title = f"{cid} — Chứng Thư {mod_vi}: {verdict_vi} ({risk_pct}% Rủi ro) | DeepTrace.io.vn"
    seo_description = (
        f"Tra cứu chứng thư giám định {mod_vi.lower()} mã {cid} (ngày {date_only}, SHA-256: {sha_short}...). "
        f"Kết luận: {verdict_vi}, điểm rủi ro tổng hợp {risk_pct}%, độ tin cậy {conf_pct}, chuẩn {compliance}."
    )

    if en:
        seo_title = f"{cid} — {modality} forensic certificate: {verdict} ({risk_pct}% risk) | DeepTrace.io.vn"
        seo_description = (
            f"Review DeepTrace certificate {cid} for {modality.lower()} media, issued {date_only}. "
            f"Verdict: {verdict}. Composite risk: {risk_pct}%. SHA-256 prefix: {sha_short}."
        )

    graph: List[Dict[str, Any]] = [
        {
            "@type": "WebPage",
            "@id": f"{canonical_url}#webpage",
            "url": canonical_url,
            "name": seo_title,
            "description": seo_description,
            "inLanguage": "en" if en else "vi-VN",
            "isPartOf": {"@id": f"{origin}/#website"},
            "breadcrumb": {"@id": f"{canonical_url}#breadcrumb"},
            "datePublished": iso_utc,
            "dateModified": iso_utc,
        },
        {
            "@type": "DigitalDocument",
            "@id": f"{canonical_url}#document",
            "name": f"Digital forensic certificate {cid}" if en else f"Chứng thư Giám định Kỹ thuật số {cid}",
            "identifier": cid,
            "description": seo_description,
            "url": canonical_url,
            "encodingFormat": "text/html",
            "datePublished": iso_utc,
            "dateModified": iso_utc,
            "mainEntityOfPage": canonical_url,
            "creator": {
                "@type": "Organization",
                "name": "DeepTrace.io.vn AI Forensic Authority",
                "url": origin,
            },
            "publisher": {
                "@type": "Organization",
                "name": "DeepTrace.io.vn AI Forensic",
                "url": origin,
                "logo": {
                    "@type": "ImageObject",
                    "url": f"{origin}/static/images/favicon.png",
                },
            },
        },
        {
            "@type": "BreadcrumbList",
            "@id": f"{canonical_url}#breadcrumb",
            "itemListElement": [
                {"@type": "ListItem", "position": 1, "name": "DeepTrace home" if en else "Trang chủ DeepTrace", "item": f"{origin}/"},
                {"@type": "ListItem", "position": 2, "name": "Certificate directory" if en else "Kho Chứng Thư Giám Định", "item": f"{origin}/certificates" + ("?lang=en" if en else "")},
                {"@type": "ListItem", "position": 3, "name": cid, "item": canonical_url},
            ],
        },
        {
            "@type": "FAQPage",
            "@id": f"{canonical_url}#faq",
            "mainEntity": [
                {
                    "@type": "Question",
                    "name": f"What was the result for {cid}?" if en else f"Kết quả kiểm định mã chứng thư {cid} trên DeepTrace là gì?",
                    "acceptedAnswer": {
                        "@type": "Answer",
                        "text": seo_description if en else f"Hồ sơ {cid} ({mod_vi}, SHA-256 bắt đầu {sha_short}) được cấp lúc {iso_utc} với kết luận {verdict_raw} ({verdict_vi}) và điểm rủi ro {risk_pct}% theo chuẩn {compliance}.",
                    },
                },
                {
                    "@type": "Question",
                    "name": f"How can I verify {cid}?" if en else f"Cách xác minh độc lập tính nguyên vẹn của chứng thư {cid}?",
                    "acceptedAnswer": {
                        "@type": "Answer",
                        "text": "Search by certificate ID or SHA-256, or download the signed JSON record." if en else f"Đối chiếu trực tiếp mã {cid} hoặc dấu vân tay SHA-256 tại cổng công khai {origin}/certificates hoặc tải bản kiểm định JSON có chữ ký số.",
                    },
                },
            ],
        },
    ]

    # Emit ClaimReview only when an external public claim URL (`source_url`) is genuinely present
    if source_url.startswith(("http://", "https://")):
        graph.append(
            {
                "@type": "ClaimReview",
                "@id": f"{canonical_url}#claimreview",
                "url": canonical_url,
                "claimReviewed": f"{modality} provenance for certificate {cid}" if en else f"Xác thực nguồn đa phương tiện ({mod_vi}) liên kết {source_url} theo chứng thư {cid}",
                "itemReviewed": {
                    "@type": "Claim",
                    "appearance": {"@type": "CreativeWork", "url": source_url},
                },
                "datePublished": iso_utc,
                "reviewRating": {
                    "@type": "Rating",
                    "ratingValue": rating_val,
                    "bestRating": "5",
                    "worstRating": "1",
                    "alternateName": verdict_raw,
                },
                "author": {
                    "@type": "Organization",
                    "name": "DeepTrace AI Forensic Authority",
                    "url": origin,
                },
            }
        )

    json_ld_str = json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False, indent=2)

    if is_fake:
        posture_note = (
            "Phân tích phát hiện bất thường nhất quán với dấu vết tổng hợp AI hoặc thao túng khuôn mặt/tín hiệu, "
            "đề nghị kiểm chứng nguồn gốc gốc trước khi chia sẻ."
        )
    else:
        posture_note = (
            "Các chỉ dấu sinh trắc học, phổ tần số và phân bố nhiễu không gian cho thấy tính nhất quán tự nhiên, "
            "chưa ghi nhận bằng chứng can thiệp Deepfake vượt ngưỡng cảnh báo."
        )

    summary_html = (
        f"<p style=\"margin:0; font-size:0.9rem; color:#1e293b; line-height:1.6;\">"
        f"Chứng thư pháp y kỹ thuật số <strong>{html.escape(cid)}</strong> (loại phương tiện: <strong>{html.escape(mod_vi)}</strong>, "
        f"mốc ghi nhận <code>{html.escape(iso_utc)}</code>) có mã băm toàn vẹn SHA-256 bắt đầu bằng <code>{html.escape(sha_short)}</code>. "
        f"Kết luận hiện hành: <strong>{html.escape(verdict_raw)}</strong> ({html.escape(verdict_vi)}), "
        f"điểm rủi ro tổng hợp <strong>{risk_pct}%</strong>. {posture_note}</p>"
    )

    if en:
        summary_html = (
            f'<p>Certificate <strong>{html.escape(cid)}</strong> records a {html.escape(modality.lower())} analysis '
            f'issued at <time>{html.escape(iso_utc)}</time> with SHA-256 prefix <code>{html.escape(sha_short)}</code>. '
            f'Verdict: <strong>{html.escape(verdict)}</strong>. Composite risk: <strong>{risk_pct}%</strong>.</p>'
        )

    return {
        "canonical_url": canonical_url,
        "certificate_url": certificate_url,
        "modality_label": modality,
        "verdict_label": verdict,
        "seo_title": seo_title,
        "seo_description": seo_description,
        "iso_utc": iso_utc,
        "date_only": date_only,
        "mod_slug": mod_slug,
        "mod_vi": mod_vi,
        "verdict_vi": verdict_vi,
        "is_fake": is_fake,
        "risk_pct": risk_pct,
        "rating_val": rating_val,
        "sha256_hash": sha256_hash,
        "sha_short": sha_short,
        "json_ld_script": json_ld_str,
        "unique_summary_html": summary_html,
    }


def build_robots_txt(base_origin: str = CANONICAL_PUBLIC_ORIGIN) -> str:
    """
    Generate crawl-budget optimized robots.txt:
      - Explicitly allows SSR pages (`/`, `/certificates`, `/certificate/`, `/sitemap*.xml`).
      - Disallows API/JSON/duplicate `/verify/` and internal admin `/dfagent/` paths.
    """
    origin = (base_origin or CANONICAL_PUBLIC_ORIGIN).rstrip("/")
    return "\n".join(
        [
            "User-agent: *",
            "Allow: /",
            "Allow: /certificates",
            "Allow: /certificate/",
            "Allow: /sitemap.xml",
            "Allow: /sitemap-core.xml",
            "Allow: /sitemap-certificates-",
            "Disallow: /verify/",
            "Disallow: /api/",
            "Disallow: /dfagent/",
            "Disallow: /obsagent/",
            "Disallow: /uploads/",
            "Disallow: /benchmark",
            "Disallow: /editorial-diagrams",
            f"Sitemap: {origin}/sitemap.xml",
            "",
        ]
    )


def build_sitemap_index_xml(
    base_origin: str,
    total_certs: int,
    chunk_size: int = 500,
    latest_lastmod: str = "",
) -> str:
    """Build XML `<sitemapindex>` referencing core hub pages and 500-URL certificate chunks."""
    origin = (base_origin or CANONICAL_PUBLIC_ORIGIN).rstrip("/")
    today = (latest_lastmod or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    n_chunks = max(1, (max(0, int(total_certs)) + chunk_size - 1) // chunk_size)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
        f"  <sitemap><loc>{origin}/sitemap-core.xml</loc><lastmod>{today}</lastmod></sitemap>",
    ]
    for page in range(1, n_chunks + 1):
        lines.append(f"  <sitemap><loc>{origin}/sitemap-certificates-{page}.xml</loc><lastmod>{today}</lastmod></sitemap>")
    lines.append("</sitemapindex>")
    return "\n".join(lines)


def build_sitemap_core_xml(
    base_origin: str,
    total_directory_pages: int = 1,
    latest_lastmod: str = "",
) -> str:
    """Build XML `<urlset>` for `/` and paginated `/certificates` crawlable hubs."""
    origin = (base_origin or CANONICAL_PUBLIC_ORIGIN).rstrip("/")
    today = (latest_lastmod or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
        f"  <url><loc>{origin}/</loc><lastmod>{today}</lastmod><changefreq>daily</changefreq><priority>1.0</priority></url>",
        f"  <url><loc>{origin}/certificates</loc><lastmod>{today}</lastmod><changefreq>hourly</changefreq><priority>0.9</priority></url>",
    ]
    max_pages = min(40, max(1, int(total_directory_pages)))
    for p in range(2, max_pages + 1):
        lines.append(
            f"  <url><loc>{origin}/certificates?page={p}</loc><lastmod>{today}</lastmod><changefreq>daily</changefreq><priority>0.7</priority></url>"
        )
    lines.append("</urlset>")
    return "\n".join(lines)


def build_sitemap_certificates_chunk_xml(base_origin: str, certs: Sequence[Dict[str, Any]]) -> str:
    """Build canonical `<urlset>` containing ONLY `/certificate/{cid}` URLs (zero `/verify/` duplicates)."""
    origin = (base_origin or CANONICAL_PUBLIC_ORIGIN).rstrip("/")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ]
    for c in certs:
        if not is_indexable_certificate(c):
            continue
        cid = str(c.get("certificate_id") or "").strip()
        if not cid:
            continue
        iso = format_immutable_iso_utc(c.get("created_at") or c.get("timestamp") or "")[:10]
        lines.append(
            f"  <url><loc>{origin}/certificate/{html.escape(cid)}</loc><lastmod>{iso}</lastmod><changefreq>monthly</changefreq><priority>0.8</priority></url>"
        )
    lines.append("</urlset>")
    return "\n".join(lines)
