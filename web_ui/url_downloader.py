# -*- coding: utf-8 -*-
"""
Social Media & Web Stream URL Downloader Module
PhD Research & In-The-Wild Digital Forensic Deepfake Detection Agent
Supports automated link ingestion from TikTok, Instagram Reels, YouTube Shorts,
Facebook Watch, Threads, Twitter/X, and direct media URLs (image/video/audio).
"""

import os
import shutil
import subprocess
import tempfile
import uuid
import logging
import urllib.parse
from datetime import datetime
from typing import Any, Dict

import requests

try:
    import yt_dlp
    HAS_YT_DLP = True
except ImportError:
    HAS_YT_DLP = False

logger = logging.getLogger("url_downloader")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

MAX_FILESIZE_BYTES = 100 * 1024 * 1024  # 100 MB Limit for in-the-wild media
SOCKET_TIMEOUT_SECS = 30
LIVE_CLIP_SECONDS = 10
LIVE_CAPTURE_TIMEOUT_SECS = 45
USER_AGENT_DESKTOP = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".flv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".aac", ".m4a", ".wma"}


def detect_platform(url: str) -> str:
    """Identify the source platform of the incoming link."""
    u = url.lower()
    if "tiktok.com" in u:
        return "TikTok"
    elif "instagram.com" in u:
        return "Instagram"
    elif "youtube.com" in u or "youtu.be" in u:
        return "YouTube"
    elif "facebook.com" in u or "fb.watch" in u:
        return "Facebook"
    elif "threads.net" in u:
        return "Threads"
    elif "twitter.com" in u or "x.com" in u:
        return "X/Twitter"
    elif "reddit.com" in u or "v.redd.it" in u:
        return "Reddit"
    return "WebMedia"


def get_media_type_from_filename(filename: str) -> str:
    """Classify media type into image, video, or audio based on filename."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in VIDEO_EXTS:
        return "video"
    elif ext in IMAGE_EXTS:
        return "image"
    elif ext in AUDIO_EXTS:
        return "audio"
    return "image"


def is_direct_media_url(url: str) -> bool:
    """Check if URL points directly to a known media file extension."""
    parsed = urllib.parse.urlparse(url)
    clean_path = parsed.path.lower()
    all_exts = VIDEO_EXTS | IMAGE_EXTS | AUDIO_EXTS
    return any(clean_path.endswith(ext) for ext in all_exts)


def download_direct_media(url: str, dest_dir: str) -> Dict[str, Any]:
    """
    Download direct media URL via HTTP streaming with strict size & timeout guards.
    """
    os.makedirs(dest_dir, exist_ok=True)
    platform = detect_platform(url)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rand_id = uuid.uuid4().hex[:6]

    headers = {
        "User-Agent": USER_AGENT_DESKTOP,
        "Accept": "*/*",
        "Referer": url
    }

    try:
        # Pre-flight HEAD or GET stream
        with requests.get(url, headers=headers, stream=True, timeout=SOCKET_TIMEOUT_SECS, allow_redirects=True) as resp:
            resp.raise_for_status()

            # Check content length
            content_length = resp.headers.get("content-length")
            if content_length and int(content_length) > MAX_FILESIZE_BYTES:
                return {
                    "success": False,
                    "error": f"Tệp vượt quá giới hạn dung lượng cho phép ({int(content_length)/(1024*1024):.1f}MB > {MAX_FILESIZE_BYTES/(1024*1024):.0f}MB)."
                }

            # Determine extension
            content_type = resp.headers.get("content-type", "").lower()
            if any(non_media in content_type for non_media in ("text/html", "text/plain", "application/json", "application/xml", "application/xhtml")):
                return {
                    "success": False,
                    "error": f"Liên kết trả về trang web ({content_type.split(';')[0]}) thay vì tệp media trực tiếp."
                }

            ext = ""
            parsed_path = urllib.parse.urlparse(resp.url).path
            for candidate in (VIDEO_EXTS | IMAGE_EXTS | AUDIO_EXTS):
                if parsed_path.lower().endswith(candidate):
                    ext = candidate
                    break

            if not ext:
                if "video/mp4" in content_type: ext = ".mp4"
                elif "video/webm" in content_type: ext = ".webm"
                elif "video/" in content_type: ext = ".mp4"
                elif "image/png" in content_type: ext = ".png"
                elif "image/jpeg" in content_type or "image/jpg" in content_type: ext = ".jpg"
                elif "image/webp" in content_type: ext = ".webp"
                elif "audio/mpeg" in content_type or "audio/mp3" in content_type: ext = ".mp3"
                elif "audio/wav" in content_type or "audio/x-wav" in content_type: ext = ".wav"
                else:
                    return {
                        "success": False,
                        "error": f"Không nhận diện được định dạng media hợp lệ (Content-Type: {content_type or 'unknown'})."
                    }

            filename = f"social_{timestamp}_{platform.lower()}_{rand_id}{ext}"
            filepath = os.path.join(dest_dir, filename)

            downloaded = 0
            with open(filepath, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        downloaded += len(chunk)
                        if downloaded > MAX_FILESIZE_BYTES:
                            f.close()
                            if os.path.exists(filepath):
                                os.remove(filepath)
                            return {
                                "success": False,
                                "error": f"Dung lượng vượt quá {MAX_FILESIZE_BYTES/(1024*1024):.0f}MB trong khi tải."
                            }
                        f.write(chunk)

            media_type = get_media_type_from_filename(filename)
            return {
                "success": True,
                "filename": filename,
                "filepath": os.path.abspath(filepath),
                "media_type": media_type,
                "source_url": url,
                "platform": platform,
                "title": os.path.basename(parsed_path) or f"Media from {platform}",
                "author": platform,
                "duration": None,
                "thumbnail_url": None,
                "filesize_bytes": downloaded
            }

    except Exception as e:
        logger.error(f"Direct media download failed: {e}")
        return {
            "success": False,
            "error": f"Lỗi khi tải tệp trực tiếp: {str(e)}"
        }


class LiveCaptureError(RuntimeError):
    pass


def _is_youtube_live(info: Dict[str, Any]) -> bool:
    return info.get("extractor_key") == "Youtube" and (
        info.get("is_live") is True or info.get("live_status") == "is_live"
    )


def _defer_youtube_live(info: Dict[str, Any], *, incomplete) -> str | None:
    # Leave unresolved playlist entries alone. yt-dlp returns the resolved video
    # metadata when this filter skips its download before format selection.
    if info.get("formats") and _is_youtube_live(info):
        return "Capturing a bounded YouTube livestream sample with FFmpeg"
    return None


def _capture_youtube_live(info: Dict[str, Any], output_path: str, ffmpeg: str | None) -> None:
    if not ffmpeg:
        raise LiveCaptureError("Máy chủ cần FFmpeg để lấy mẫu livestream YouTube.")

    hls_formats = [
        fmt for fmt in reversed(info.get("formats") or [])
        if fmt.get("protocol") in ("m3u8", "m3u8_native")
        and (fmt.get("url") or "").startswith("https://")
    ]
    video_formats = [fmt for fmt in hls_formats if fmt.get("vcodec") not in (None, "none")]
    if not video_formats:
        raise LiveCaptureError("YouTube không cung cấp luồng hình HLS khả dụng cho livestream này.")
    video = next(
        (fmt for fmt in video_formats if (fmt.get("height") or 0) <= 1080),
        video_formats[0],
    )
    audio = None
    if video.get("acodec") in (None, "none"):
        # YouTube's separate HLS audio can omit acodec (e.g. itags 233/234).
        audio = next(
            (fmt for fmt in hls_formats if fmt.get("vcodec") == "none" and fmt.get("acodec") != "none"),
            None,
        )

    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-abort_on", "empty_output_stream"]
    for fmt in [video, audio] if audio else [video]:
        headers = fmt.get("http_headers") or info.get("http_headers") or {}
        for header, option in (("User-Agent", "-user_agent"), ("Referer", "-referer")):
            value = headers.get(header)
            if value and "\r" not in value and "\n" not in value:
                cmd.extend([option, value])
        cmd.extend([
            "-protocol_whitelist", "http,https,tcp,tls,crypto",
            "-rw_timeout", "15000000", "-i", fmt["url"],
        ])

    with tempfile.TemporaryDirectory(dir=os.path.dirname(output_path)) as temp_dir:
        temp_path = os.path.join(temp_dir, "clip.mp4")
        cmd.extend([
            "-map", "0:v:0", "-map", "1:a:0" if audio else "0:a:0?",
            "-c:v", "copy", "-c:a", "aac", "-t", str(LIVE_CLIP_SECONDS),
            "-fs", str(MAX_FILESIZE_BYTES), "-movflags", "+faststart", temp_path,
        ])
        try:
            process = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=LIVE_CAPTURE_TIMEOUT_SECS,
            )
        except subprocess.TimeoutExpired:
            raise LiveCaptureError("Quá thời gian lấy mẫu livestream YouTube.") from None
        filesize = os.path.getsize(temp_path) if os.path.isfile(temp_path) else 0
        if process.returncode or not filesize:
            raise LiveCaptureError("Không lấy được mẫu video từ livestream YouTube.")
        if filesize > MAX_FILESIZE_BYTES:
            raise LiveCaptureError("Mẫu livestream vượt quá giới hạn dung lượng.")
        os.replace(temp_path, output_path)


def download_with_ytdlp(url: str, dest_dir: str) -> Dict[str, Any]:
    """
    Download video or audio using yt-dlp across TikTok, Reels, Shorts, Threads, etc.
    """
    if not HAS_YT_DLP:
        return {
            "success": False,
            "error": "yt-dlp chưa được cài đặt trên hệ thống."
        }

    os.makedirs(dest_dir, exist_ok=True)
    platform = detect_platform(url)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rand_id = uuid.uuid4().hex[:6]
    out_tmpl = os.path.join(dest_dir, f"social_{timestamp}_{platform.lower()}_{rand_id}_%(id)s.%(ext)s")

    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg:
        # Prefer <=1080p H.264/AVC video + m4a audio merged to mp4, never downgrade to audio-only mp4 (e.g. YouTube itag 233/234)
        format_spec = (
            "bestvideo[height<=1080][vcodec^=avc]+bestaudio[acodec!=none][ext=m4a]/"
            "bestvideo[height<=1080][vcodec!=none]+bestaudio[acodec!=none]/"
            "best[vcodec!=none][acodec!=none][height<=1080]/"
            "best[vcodec!=none][height<=1080]/"
            "best[vcodec!=none]"
        )
    else:
        # Without ffmpeg, avoid DASH merge failure: prefer combined progressive video, else <=1080p H.264/MP4 video stream
        format_spec = (
            "best[vcodec!=none][acodec!=none][ext=mp4]/"
            "best[vcodec!=none][acodec!=none]/"
            "best[vcodec!=none][height<=1080]/"
            "bestvideo[height<=1080][vcodec^=avc][ext=mp4]/"
            "bestvideo[height<=1080][vcodec!=none]/"
            "best[vcodec!=none]"
        )

    ydl_opts = {
        "outtmpl": out_tmpl,
        "format": format_spec,
        "format_sort": ["vcodec:h264", "res:1080", "ext:mp4:m4a"],
        "max_filesize": MAX_FILESIZE_BYTES,
        "socket_timeout": SOCKET_TIMEOUT_SECS,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "user_agent": USER_AGENT_DESKTOP,
        "live_from_start": False,  # If stream is live, capture current window immediately
    }
    if platform == "YouTube":
        ydl_opts["match_filter"] = _defer_youtube_live
    if ffmpeg:
        ydl_opts["merge_output_format"] = "mp4"
        ydl_opts["postprocessor_args"] = ["-t", "10"]

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            logger.info(f"Extracting media via yt-dlp from: {url}")
            info = ydl.extract_info(url, download=True)
            if not info:
                return {
                    "success": False,
                    "error": "Không thể trích xuất luồng media từ đường dẫn được cung cấp."
                }

            # If it's a playlist/multi-item, get first entry
            if "entries" in info and info["entries"]:
                info = info["entries"][0]

            is_live = platform == "YouTube" and _is_youtube_live(info)
            if is_live:
                actual_filepath = ydl.prepare_filename({**info, "ext": "mp4"})
                _capture_youtube_live(info, actual_filepath, ffmpeg)
            else:
                actual_filepath = ydl.prepare_filename(info)

            # Wait/locate merged file if extension changed (e.g. .webm/.mkv -> .mp4)
            if not os.path.exists(actual_filepath):
                base_part = f"social_{timestamp}_{platform.lower()}_{rand_id}"
                matches = [
                    f for f in os.listdir(dest_dir)
                    if f.startswith(base_part) and not f.endswith((".part", ".ytdl"))
                ]
                if matches:
                    # Prioritize video extensions over audio-only remnants
                    matches.sort(
                        key=lambda fn: (
                            0 if os.path.splitext(fn)[1].lower() in VIDEO_EXTS else 1,
                            -os.path.getsize(os.path.join(dest_dir, fn))
                        )
                    )
                    actual_filepath = os.path.join(dest_dir, matches[0])
                else:
                    return {
                        "success": False,
                        "error": "Tệp đã được tải nhưng không tìm thấy trên đĩa lưu trữ."
                    }

            if (is_live or info.get("is_live") or info.get("was_live") or
                    info.get("live_status") in {"is_live", "was_live", "post_live"}):
                # Carry the extractor's live/replay metadata through filepath-only API clients.
                name = os.path.basename(actual_filepath)
                marked = os.path.join(os.path.dirname(actual_filepath), "social_live_" + name.removeprefix("social_"))
                if marked != actual_filepath:
                    os.replace(actual_filepath, marked)
                    actual_filepath = marked

            filename = os.path.basename(actual_filepath)
            media_type = get_media_type_from_filename(filename)
            filesize = os.path.getsize(actual_filepath) if os.path.exists(actual_filepath) else 0

            return {
                "success": True,
                "filename": filename,
                "filepath": os.path.abspath(actual_filepath),
                "media_type": media_type,
                "source_url": url,
                "platform": platform,
                "title": info.get("title") or f"{platform} Video",
                "author": info.get("uploader") or info.get("channel") or info.get("creator") or platform,
                "duration": None if is_live else info.get("duration"),
                "thumbnail_url": info.get("thumbnail"),
                "filesize_bytes": filesize
            }

    except LiveCaptureError as e:
        logger.warning("YouTube livestream capture failed: %s", e)
        return {"success": False, "error": str(e)}
    except Exception as e:
        logger.warning(f"yt-dlp extraction failed for {url}: {e}")
        # Try fallback to direct streaming download if feasible
        fallback_res = download_direct_media(url, dest_dir)
        if fallback_res.get("success"):
            return fallback_res

        clean_err = str(e)
        if "Unsupported URL" in clean_err:
            clean_err = "Nền tảng hoặc định dạng liên kết chưa được hỗ trợ tự động bóc tách luồng."
        return {
            "success": False,
            "error": f"Lỗi bóc tách phương tiện: {clean_err}"
        }


def download_media_from_url(url: str, dest_dir: str) -> Dict[str, Any]:
    """
    Main entry point for unified URL ingestion.
    Supports TikTok, Instagram Reels, YouTube Shorts, Threads, FB, and direct URLs.
    """
    if not url or not isinstance(url, str):
        return {"success": False, "error": "URL không hợp lệ hoặc để trống."}

    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return {"success": False, "error": "URL phải bắt đầu bằng http:// hoặc https://"}

    # Route 1: If direct media file, download immediately via streaming
    if is_direct_media_url(url):
        logger.info(f"Handling direct media URL: {url}")
        res = download_direct_media(url, dest_dir)
        if res.get("success"):
            return res

    # Route 2: Social media / complex page via yt-dlp
    return download_with_ytdlp(url, dest_dir)

