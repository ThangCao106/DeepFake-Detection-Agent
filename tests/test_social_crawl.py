import asyncio
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image

from crawler import social_sources, wild_batch
from crawler.dedup_engine import PerceptualDeduplicationRegistry
from crawler.threads_browser_scraper import ThreadsBrowserScraper


class SocialCrawlTests(unittest.TestCase):
    def test_configured_posts_first_and_round_robin(self):
        config = {
            "CRAWL_FACEBOOK_URLS": "https://m.facebook.com/photo.php?fbid=123&utm_campaign=abc",
            "CRAWL_INSTAGRAM_URLS": "https://www.instagram.com/reel/clip/",
            "CRAWL_THREADS_URLS": "https://bad.example/, https://www.threads.net/@one/post/aaa",
        }
        with patch.dict(os.environ, config):
            targets = list(social_sources.page_targets(["one"], ["livestream"]))
        self.assertEqual(targets[:3], [
            ("facebook", "https://www.facebook.com/photo.php?fbid=123"),
            ("instagram", "https://www.instagram.com/reel/clip"),
            ("threads", "https://www.threads.com/@one/post/aaa")])
        self.assertTrue(all(social_sources.is_post(url) for _, url in targets[:3]))
        self.assertFalse(social_sources.media_url_allowed("https://fbcdn.net.attacker.example/image"))
        self.assertFalse(social_sources.page_url("https://www.instagram.com@other.example/p/abc", "instagram"))

    def test_discovered_reel_is_visited_without_starving_other_platforms(self):
        from collections import deque
        queues = {platform: deque() for platform in social_sources.DOMAINS}
        with patch.dict(os.environ, {}, clear=True):
            visits = social_sources.page_targets([], [], queues)
            self.assertEqual(next(visits)[0], "facebook")
            queues["facebook"].append("https://www.facebook.com/reel/123456")
            self.assertEqual(next(visits)[0], "instagram")
            self.assertEqual(next(visits)[0], "threads")
            self.assertEqual(next(visits), ("facebook", "https://www.facebook.com/reel/123456"))

    def test_audio_only_does_not_accept_a_videos_soundtrack(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg tools unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "fixture.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=240x240:rate=10",
                            "-f", "lavfi", "-i", "sine=frequency=440", "-t", "16", "-c:v", "mpeg4",
                            "-c:a", "aac", str(video)], check=True)
            self.assertIsNone(social_sources.normalize_clip(video.read_bytes(), "audio", root))
            clip, sha = social_sources.normalize_clip(video.read_bytes(), "video", root)
            import cv2
            cap = cv2.VideoCapture(str(clip))
            try:
                self.assertTrue(cap.isOpened())
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS), 15, delta=0.1)
            finally:
                cap.release()
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(clip), "-map", "0:a:0",
                            "-f", "null", "-"], check=True)
            self.assertIsNone(social_sources.normalize_clip(video.read_bytes(), "video", root, history={"video:"+sha}))

    def test_browser_collects_three_sources_and_reload_blocks_duplicate_images(self):
        from playwright.async_api import Page

        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg tools unavailable")

        pixel = np.random.default_rng(312).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        def photo(quality):
            data = io.BytesIO()
            Image.fromarray(pixel).save(data, format="JPEG", quality=quality)
            return data.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice, vid = root / "voice.wav", root / "fixture.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=370",
                            "-t", "1", str(voice)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=240x240:rate=12",
                            "-i", str(voice), "-t", "1", "-c:v", "mpeg4", "-c:a", "aac", str(vid)], check=True)
            base = "https://media.fbcdn.net/"
            urls = {"photo": base+"post_123456.jpg", "copy": base+"crosspost_678900.jpg",
                    "audio": base+"speech.wav", "video": base+"video.mp4"}
            media = {urls["photo"]: photo(93), urls["copy"]: photo(85),
                     urls["audio"]: voice.read_bytes(), urls["video"]: vid.read_bytes()}
            targets = [("facebook", "https://www.facebook.com/test/posts/a"),
                       ("instagram", "https://www.instagram.com/p/b"),
                       ("threads", "https://www.threads.com/@test/post/c")]
            html = {targets[0][1]: f'<img src="{urls["photo"]}">',
                    targets[1][1]: f'<img src="{urls["copy"]}"><audio src="{urls["audio"]}"></audio>',
                    targets[2][1]: f'<video src="{urls["video"]}"></video>'}
            downloaded = []
            async def respond(route):
                url = route.request.url
                if url in html:
                    await route.fulfill(content_type="text/html", body="<article>"+html[url]+"</article>")
                elif url.split("?")[0] in media:
                    path = url.split("?")[0]
                    mime = "image/jpeg" if path.endswith(".jpg") else "audio/wav" if path.endswith(".wav") else "video/mp4"
                    await route.fulfill(content_type=mime, body=media[path])
                else:
                    await route.abort()

            class FixtureScraper(ThreadsBrowserScraper):
                async def _setup_browser_context(self, p):
                    if not Path(p.chromium.executable_path).exists():
                        raise unittest.SkipTest("Chromium fixture unavailable")
                    browser, context = await super()._setup_browser_context(p)
                    await context.route("**/*", respond)
                    return browser, context

            def mock_http(request):
                url = str(request.url).split("?")[0]
                downloaded.append(url)
                return httpx.Response(200, content=media[url])

            client_type = httpx.AsyncClient
            async def short_wait(page, milliseconds):
                await asyncio.sleep(0.04)
            dest = root/"daily"/wild_batch.BUCKETS[0]
            state = root/"registry.json"
            scraper = FixtureScraper()
            with (
                patch.dict(os.environ, {"THREADS_VAULT_ONLY":"false", "THREADS_SESSION_COOKIES":"",
                            "INSTAGRAM_SESSION_COOKIES":"", "FACEBOOK_SESSION_COOKIES":""}),
                patch("crawler.threads_browser_scraper.PROJECT_ROOT", root),
                patch("crawler.threads_browser_scraper.TrendingKeywordEngine", return_value=SimpleNamespace(
                    queue=[], add_discovered_tags=lambda tags: None)),
                patch.object(social_sources, "page_targets", return_value=targets),
                patch.object(Page, "wait_for_timeout", short_wait),
                patch("httpx.AsyncClient", side_effect=lambda **kw: client_type(transport=httpx.MockTransport(mock_http), **kw)),
                patch("crawler.threads_browser_scraper.is_photographic_human_portrait", return_value=(True,"",{})),
                patch("crawler.vietnam_face_vault.load_vault_portraits", return_value=[]),
                patch("crawler.open_harvester.harvest_open_vietnamese_portraits", return_value=[]),
                patch("crawler.open_harvester.harvest_open_vietnamese_speech_audios", return_value=[]),
                patch("crawler.open_harvester.harvest_open_vietnamese_videos", return_value=[]),
            ):
                imgs, vids, auds = scraper.harvest_live_threads_media(2, 1, 1, dest, PerceptualDeduplicationRegistry(state))
                manifest, rows = wild_batch.write_batch(dest.parent, [*imgs,*vids,*auds], scraper.metadata,
                              date.today().isoformat(), {"images":2,"videos":1,"audios":1,"fakes":0})
                summary = json.loads((manifest.parent/"crawl_summary.json").read_text())
                self.assertEqual(summary["collected"], {"images":1,"videos":1,"audios":1,"fakes":0})
                self.assertEqual(summary["social_sources"]["facebook"]["images"], 1)
                self.assertEqual(summary["social_sources"]["instagram"]["audios"], 1)
                self.assertEqual(summary["social_sources"]["threads"]["videos"], 1)
                self.assertEqual({r["source_url"] for r in rows}, {url for _,url in targets})
                self.assertIn(urls["copy"], downloaded)
                html[targets[0][1]] = f'<img src="{urls["photo"]}?new-signature=123">'
                downloaded.clear()
                second = FixtureScraper()
                out = second.harvest_live_threads_media(2, 0, 0, root/"retry", PerceptualDeduplicationRegistry(state))
                self.assertEqual(out, ([],[],[]))
                self.assertNotIn(urls["photo"], downloaded)
                self.assertNotIn(urls["copy"], downloaded)

                downloaded.clear()
                voice_only = FixtureScraper()
                imgs, vids, auds = voice_only.harvest_live_threads_media(
                    0, 0, 1, root / "audio_only", PerceptualDeduplicationRegistry(state))
                self.assertFalse(imgs or vids)
                self.assertEqual(len(auds), 1)
                self.assertEqual(voice_only.metadata[auds[0].name]["collection_kind"], "source_audio")
                self.assertEqual(downloaded, [urls["audio"]])
