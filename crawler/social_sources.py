"""Public Meta page targets and bounded downloads for the daily media collector."""
import hashlib
import itertools
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from crawler.trending_keywords import EXPANDED_FACEBOOK_TARGETS, EXPANDED_INSTAGRAM_TARGETS


DOMAINS = {"facebook": ("facebook.com",), "instagram": ("instagram.com",),
           "threads": ("threads.com", "threads.net")}
MEDIA_LIMITS = {"image": 12_000_000, "audio": 10_000_000, "video": 35_000_000}


def page_url(url, platform):
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if (parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443)
                or host not in {prefix + domain for domain in DOMAINS[platform] for prefix in ("", "m.", "www.")}):
            return ""
    except ValueError:
        return ""
    query = [(key, value) for key, value in parse_qsl(parts.query)
             if key in {"id", "v", "fbid", "story_fbid", "set", "q"}]
    return urlunsplit(("https", "www." + DOMAINS[platform][0], parts.path.rstrip("/") or "/",
                       urlencode(sorted(query)), ""))


def is_post(url):
    parts = urlsplit(url)
    return bool(re.search(r"/(?:post|posts|p|reels?|videos|photos)/[^/]+", parts.path)
                or any(k in {"fbid", "story_fbid", "v"} for k, _ in parse_qsl(parts.query)))


def page_targets(profiles, keywords, discovered=None):
    defaults = {
        "facebook": ["https://www.facebook.com/tintucvtv24/reels/",
                     "https://www.facebook.com/tintucvtv24/photos/", *EXPANDED_FACEBOOK_TARGETS],
        "instagram": ["https://www.instagram.com/vtv24news/reels/", "https://www.instagram.com/vtv24news/",
                      *EXPANDED_INSTAGRAM_TARGETS],
        "threads": ["https://www.threads.com/search?q=livestream", "https://www.threads.com/search?q=ban+hang",
                    *(f"https://www.threads.com/@{name}" for name in profiles)],
    }
    topics = {
        "facebook": (f"https://www.facebook.com/hashtag/{kw}" for kw in keywords),
        "instagram": (f"https://www.instagram.com/explore/tags/{kw}/" for kw in keywords),
        "threads": (f"https://www.threads.com/search?{urlencode({'q': kw})}" for kw in keywords),
    }

    def targets_for(platform):
        custom = re.split(r"[,\s]+", os.getenv(f"CRAWL_{platform.upper()}_URLS", "").strip())
        seen = set()
        for target in itertools.chain(custom, defaults[platform], topics[platform]):
            url = page_url(target, platform)
            if url and url not in seen:
                seen.add(url)
                yield platform, url
                # Open a few actual posts or Reels found on this listing; give the other
                # platforms a turn between each visit and keep progressing through seeds.
                if discovered is not None:
                    followed = 0
                    while discovered[platform] and followed < 2:
                        post = discovered[platform].popleft()
                        if post not in seen:
                            seen.add(post)
                            followed += 1
                            yield platform, post

    queues = [targets_for(platform) for platform in defaults]
    for group in itertools.zip_longest(*queues):
        yield from (entry for entry in group if entry)


def media_url_allowed(url):
    try:
        u = urlsplit(url)
        return (u.scheme == "https" and not u.username and not u.password and u.port in (None, 443)
                and any(u.hostname == d or (u.hostname or "").endswith("." + d)
                        for d in ("fbcdn.net", "cdninstagram.com", "facebook.com", "instagram.com", "threads.com", "threads.net")))
    except ValueError:
        return False


def image_media_key(url):
    """Ignore rotating CDN signatures only on numbered, asset-specific image paths."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if not any(host == d or host.endswith("." + d) for d in ("fbcdn.net", "cdninstagram.com")):
        return ""
    if not re.search(r"/[^/]*[0-9]{6,}[^/]*\.(?:jpe?g|webp|png)$", parts.path, re.I):
        return ""
    return hashlib.sha256((host + parts.path).encode()).hexdigest()


async def download_media(client, url, kind):
    if not media_url_allowed(url):
        return None
    limit = MEDIA_LIMITS[kind]
    async with client.stream("GET", url) as response:
        if response.status_code != 200 or int(response.headers.get("content-length") or 0) > limit:
            return None
        data = bytearray()
        async for chunk in response.aiter_bytes(64 * 1024):
            if len(data) + len(chunk) > limit:
                return None
            data.extend(chunk)
    return bytes(data)


def normalize_clip(data, kind, root, *, already_seen=(), history=(), video_check=None):
    """Return a short, decoded clip. Only an audio-only source can supply independent audio."""
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        source = Path(tmp) / "original"
        source.write_bytes(data)
        protocol = ["-protocol_whitelist", "file,pipe"]
        if kind == "audio":
            # The streamhash muxer reports one typed line per mapped stream, including
            # video tracks whose packets have not arrived yet. Reject video-backed audio.
            probe = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *protocol, "-i", str(source),
                                    "-map", "0:a:0", "-map", "0:v?", "-t", "0.1", "-c", "copy",
                                    "-f", "streamhash", "-"], capture_output=True, timeout=10)
            if probe.returncode or re.findall(rb"(?m)^\d+,([av]),", probe.stdout) != [b"a"]:
                return None
            suffix = ".wav"
            args = ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]
        else:
            suffix = ".mp4"
            args = ["-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac"]
        output = Path(tmp) / ("clip" + suffix)
        proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *protocol, "-i", str(source),
                               "-t", "15", *args, str(output)], capture_output=True, timeout=45)
        if proc.returncode or not output.exists() or output.stat().st_size < 4096:
            return None
        checksum = hashlib.sha256(output.read_bytes()).hexdigest()
        if checksum in already_seen or f"{kind}:{checksum}" in history:
            return None
        if kind == "video" and video_check is not None and not video_check(output):
            return None
        dest = root / f"social_{kind}_{checksum}{suffix}"
        output.replace(dest)
        return dest, checksum
