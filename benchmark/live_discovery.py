"""Search public livestreams and record a bounded visual sample from a confirmed live session."""
import json
import os
import re
import shutil
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import requests


def canonical(platform, url):
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.username or parts.password or parts.port:
            return None
    except ValueError:
        return None
    path = parts.path.rstrip("/")
    if platform == "tiktok_live" and parts.hostname in {"www.tiktok.com", "tiktok.com", "m.tiktok.com"}:
        match = re.fullmatch(r"/@([a-zA-Z0-9_.]{1,24})(?:/live)?", path)
        if match:
            return f"https://www.tiktok.com/@{match[1].lower()}/live"
    if platform == "youtube_live" and parts.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        if parts.hostname == "youtu.be":
            video_id = path[1:]
        elif path == "/watch":
            video_id = parse_qs(parts.query).get("v", [""])[0]
        elif path.startswith("/live/"):
            video_id = path[6:]
        else:
            return None
        if re.fullmatch(r"[\w-]{11}", video_id, re.ASCII):
            return f"https://www.youtube.com/watch?v={video_id}"
    return None


def discover(platform, query, limit):
    candidates = []
    if platform == "youtube_live" and os.environ.get("YOUTUBE_API_KEY"):
        response = requests.get("https://www.googleapis.com/youtube/v3/search", params={
            "part": "id", "type": "video", "eventType": "live", "regionCode": "VN",
            "relevanceLanguage": "vi", "q": query, "maxResults": min(50, limit),
        }, headers={"X-Goog-Api-Key": os.environ["YOUTUBE_API_KEY"]}, timeout=15)
        response.raise_for_status()
        for item in response.json()["items"]:
            candidates.append("https://www.youtube.com/watch?v=" + item["id"]["videoId"])
    else:
        from ddgs import DDGS
        scope = 'site:tiktok.com inurl:live' if platform == "tiktok_live" else 'site:youtube.com/watch'
        results = DDGS(timeout=12).text(f"{scope} trực tiếp {query}", region="vn-vi", max_results=limit)
        candidates.extend(item.get("href") for item in results)
    urls = [canonical(platform, url) for url in candidates]
    return list(dict.fromkeys(url for url in urls if url))[:limit]


class SourceUnavailable(ValueError):
    pass


def live_info(platform, url):
    # Use one video rendition and keep signed media URLs in memory.
    cmd = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-warnings",
           "--skip-download", "--dump-single-json", "--socket-timeout", "10", "--retries", "1",
           "-f", "best[height<=720]/bestvideo[height<=720]/best/bestvideo", "--", url]
    process = subprocess.run(cmd, capture_output=True, timeout=40)
    if process.returncode:
        raise SourceUnavailable("unavailable")
    info = json.loads(process.stdout)
    if info.get("live_status") != "is_live":
        raise SourceUnavailable("not_live")
    account = urlsplit(url).path.split("/")[1] if platform == "tiktok_live" else info.get("channel_id")
    identity = str(info.get("id") or "")
    if not identity or not account or not str(info.get("url", "")).startswith("https://"):
        raise SourceUnavailable("missing_live_metadata")
    return info, str(account), identity


def capture(info, output, seconds):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    headers = info.get("http_headers") or {}
    options = []
    for key, opt in (("User-Agent", "-user_agent"), ("Referer", "-referer")):
        value = headers.get(key)
        if value and "\r" not in value and "\n" not in value:
            options.extend([opt, value])
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *options,
           "-protocol_whitelist", "http,https,tcp,tls,crypto", "-rw_timeout", "15000000",
           "-i", info["url"], "-t", str(seconds), "-map", "0:v:0", "-an", "-c:v", "copy",
           "-map_metadata", "-1", str(output)]
    process = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=seconds + 45)
    if process.returncode or not output.is_file() or output.stat().st_size == 0:
        raise SourceUnavailable("capture_failed")
