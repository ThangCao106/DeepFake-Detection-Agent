"""
Google Search Indexing & IndexNow Notification Engine for DeepTrace Forensic Certificates.

Provides automated discovery notifications via:
1. IndexNow batch/single URL submission (Bing, Yandex, Naver, Seznam when INDEXNOW_KEY is configured)
2. Google Indexing API v3 (Using Google Cloud Service Account JSON key if configured)
3. Canonical sitemap reference: https://deeptrace.io.vn/sitemap.xml
"""

import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_HOST = "deeptrace.io.vn"
DEFAULT_SITEMAP_URL = "https://deeptrace.io.vn/sitemap.xml"


def ping_google_sitemap(sitemap_url: str = DEFAULT_SITEMAP_URL) -> dict:
    """
    Google deprecated unauthenticated sitemap pings in late 2023.
    Only sends an explicit HTTP ping if ENABLE_SITEMAP_PING=1.
    """
    if os.environ.get("ENABLE_SITEMAP_PING", "0") != "1":
        return {"status": "SKIPPED", "message": "Google sitemap ping is deprecated", "sitemap_url": sitemap_url}

    encoded_url = urllib.parse.quote(sitemap_url, safe="")
    ping_endpoint = f"https://www.google.com/ping?sitemap={encoded_url}"

    try:
        req = urllib.request.Request(
            ping_endpoint,
            headers={"User-Agent": "DeepTraceForensicPublisher/3.0"},
        )
        with urllib.request.urlopen(req, timeout=8) as response:
            status_code = response.getcode()
            logger.info(f"[google_indexing] Google Sitemap Ping successful (HTTP {status_code}) for '{sitemap_url}'.")
            return {
                "status": "SUCCESS",
                "http_code": status_code,
                "ping_url": ping_endpoint,
                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
    except Exception as e:
        logger.warning(f"[google_indexing] Google Sitemap Ping warning: {e}")
        return {
            "status": "WARNING",
            "error": str(e),
            "ping_url": ping_endpoint,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }


def publish_indexnow_urls(
    urls: Sequence[str],
    host: str = DEFAULT_HOST,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Notify IndexNow-compatible search engines (Bing/Yandex/Naver) of new canonical certificate URLs.
    Requires `INDEXNOW_KEY` env var (matching `https://<host>/<key>.txt`).
    """
    api_key = (key or os.environ.get("INDEXNOW_KEY") or "").strip()
    clean_urls = [str(u).strip() for u in urls if str(u).strip().startswith("http")]
    if not api_key:
        return {"status": "SKIPPED", "reason": "INDEXNOW_KEY_NOT_CONFIGURED", "url_count": len(clean_urls)}
    if not clean_urls:
        return {"status": "SKIPPED", "reason": "EMPTY_URLS", "url_count": 0}

    payload = json.dumps(
        {
            "host": host,
            "key": api_key,
            "keyLocation": f"https://{host}/{api_key}.txt",
            "urlList": clean_urls[:10000],
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            "https://api.indexnow.org/indexnow",
            data=payload,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "DeepTraceForensicPublisher/3.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return {
                "status": "SUCCESS",
                "http_code": resp.getcode(),
                "submitted": len(clean_urls[:10000]),
            }
    except Exception as e:
        logger.warning(f"[indexnow] Submission warning: {e}")
        return {"status": "WARNING", "error": str(e), "submitted": 0}


def publish_google_indexing_url(cert_url: str, action: str = "URL_UPDATED") -> dict:
    """
    Publish instant indexing notification to Google Indexing API v3.
    Requires Service Account credentials (`GOOGLE_APPLICATION_CREDENTIALS` or `google_service_account.json`).
    """
    sa_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or os.path.join(
        os.path.dirname(__file__), "..", "google_service_account.json"
    )

    if not os.path.exists(sa_path):
        return {
            "status": "SKIPPED",
            "reason": "GOOGLE_SERVICE_ACCOUNT_MISSING",
            "url": cert_url,
        }

    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build

        scopes = ["https://www.googleapis.com/auth/indexing"]
        credentials = service_account.Credentials.from_service_account_file(sa_path, scopes=scopes)
        indexing_service = build("indexing", "v3", credentials=credentials)

        body = {"url": cert_url, "type": action}
        response = indexing_service.urlNotifications().publish(body=body).execute()
        logger.info(f"[google_indexing] Google Indexing API success for '{cert_url}': {response}")
        return {"status": "SUCCESS", "api_response": response, "url": cert_url}
    except Exception as e:
        logger.warning(f"[google_indexing] Google Indexing API notification failed: {e}")
        return {"status": "WARNING", "error": str(e), "url": cert_url}


def publish_certificate_seo_notifications(
    cert_id: str,
    base_origin: str = "https://deeptrace.io.vn",
) -> Dict[str, Any]:
    """Dispatch non-blocking search discovery notifications for a newly minted canonical certificate URL."""
    origin = (base_origin or "https://deeptrace.io.vn").rstrip("/")
    cert_url = f"{origin}/certificate/{cert_id}"
    host = urllib.parse.urlparse(origin).netloc or DEFAULT_HOST
    return {
        "canonical_url": cert_url,
        "google_indexing": publish_google_indexing_url(cert_url),
        "indexnow": publish_indexnow_urls([cert_url, f"{origin}/certificates"], host=host),
    }


if __name__ == "__main__":
    print("Default Sitemap:", DEFAULT_SITEMAP_URL)
    print("Ping check:", ping_google_sitemap())
