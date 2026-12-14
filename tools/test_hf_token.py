# -*- coding: utf-8 -*-
"""
15-Second Hugging Face Token & Repository Access Verifier.

Reads HF_TOKEN from the environment (or local `.env` when outside GitHub Actions),
verifies identity via `/api/whoami-v2`, and checks access to the DeepTrace
Hugging Face model/dataset repositories without ever printing secret values.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or "").strip()
    if tok:
        return tok
    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
        env_path = PROJECT_ROOT / ".env"
        if env_path.is_file():
            for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() in ("HF_TOKEN", "HUGGINGFACE_TOKEN"):
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    return ""


def _http_get_json(url: str, token: Optional[str]) -> Tuple[int, Dict]:
    headers = {"User-Agent": "DeepTrace-HF-Verify/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            return int(getattr(resp, "status", 200)), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), {"error": str(exc.reason)}
    except Exception as exc:
        return 0, {"error": str(exc)}


def main() -> int:
    token = _load_hf_token()
    print("=" * 72)
    print("DeepTrace Hugging Face Token & Repository Check")
    print("=" * 72)
    if not token:
        print("HF_TOKEN is NOT set. Configure secrets.HF_TOKEN in GitHub Repo Settings -> Actions.")
        return 1

    print(f"HF_TOKEN detected (length={len(token)}, prefix={token[:3]}***)")
    status, who = _http_get_json("https://huggingface.co/api/whoami-v2", token)
    if status != 200:
        print(f"ERROR: Hugging Face whoami-v2 failed (HTTP {status}: {who.get('error')}). Check/rotate HF_TOKEN.")
        return 1

    user_name = who.get("name") or "unknown"
    auth_info = who.get("auth") or {}
    tok_meta = auth_info.get("accessToken") or {}
    print(f"Authenticated HF user: {user_name} (type={auth_info.get('type')}, role={tok_meta.get('role')})")

    targets = (
        ("models", (os.environ.get("CUSTOM_VIT_HF_REPO") or "ThangCao/custom-deepfake-vit").strip(), True),
        ("models", (os.environ.get("HUMAN_VIT_HF_REPO") or "ThangCao/human-deepfake-vit").strip(), False),
        ("datasets", (os.environ.get("CORPUS_HF_DATASET_REPO") or "ThangCao/deeptrace-training-corpus").strip(), False),
        ("datasets", "ThangCao/Threads-DFBench-Vietnamese", False),
    )
    required_ok = True
    for kind, repo_id, required in targets:
        st, info = _http_get_json(f"https://huggingface.co/api/{kind}/{repo_id}", token)
        if st == 200:
            files = [s.get("rfilename") for s in (info.get("siblings") or [])]
            print(
                f"  [OK] {kind}/{repo_id} | private={info.get('private')} | "
                f"files={len(files)} | lastModified={info.get('lastModified')}"
            )
        else:
            tag = "REQUIRED-FAIL" if required else "OPTIONAL-MISSING"
            print(f"  [{tag}] {kind}/{repo_id} -> HTTP {st} ({info.get('error')})")
            if required:
                required_ok = False

    if not required_ok:
        print("ERROR: Required HF model repository is not accessible with current HF_TOKEN.")
        return 1
    print("PASS: HF_TOKEN identity & primary model repository access verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
