"""
OAuth2 Google Drive Authentication & Sync Engine.
Supports Google OAuth 2.0 Playground Refresh Tokens and User Credentials.
Enables uploading directly under the user's personal Google Drive quota (bypassing 0 MB Service Account quota limits).
"""

import os
from datetime import datetime, timedelta, timezone
import json
try:
    from dotenv import load_dotenv
    from pathlib import Path
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

import requests

def _oauth_credentials(refresh_token: str):
    """Exchange a grant and retain the client that can renew it during a job."""
    from google.oauth2.credentials import Credentials

    token_url = "https://oauth2.googleapis.com/token"
    token = refresh_token.strip().strip("\"'").strip()
    bundle = {}
    if token.startswith("{"):
        bundle = json.loads(token)
        token = bundle.get("refresh_token") or bundle.get("access_token") or ""
    if not token:
        raise ValueError("Missing Google Drive OAuth token.")

    access_only = token.startswith("ya29.") or (bundle.get("access_token") and not bundle.get("refresh_token"))
    if access_only:
        if os.getenv("GITHUB_ACTIONS") == "true":
            raise ValueError("GDRIVE_REFRESH_TOKEN contains a short-lived access token. "
                             "Authorize offline access with the target Google account, then save the "
                             "refresh_token and its matching GDRIVE_CLIENT_ID and GDRIVE_CLIENT_SECRET.")
        print("[OAuth Engine] Using a short-lived access token for this session.")
        return Credentials(token=token)

    DEFAULT_CLIENT_ID = "691972060412-4ohemhnfujg29c9gp78mrs4m49r7ejkn.apps.googleusercontent.com"
    DEFAULT_CLIENT_SECRET = os.environ.get("GDRIVE_CLIENT_SECRET", "")
    candidates = []
    if bundle.get("client_id") and bundle.get("client_secret"):
        candidates.append({"name": "OAuth credential bundle", "client_id": bundle["client_id"],
                           "client_secret": bundle["client_secret"]})
    if os.environ.get("GDRIVE_CLIENT_ID"):
        candidates.append({"name": "Custom Repo Client", "client_id": os.environ.get("GDRIVE_CLIENT_ID"), "client_secret": os.environ.get("GDRIVE_CLIENT_SECRET")})
    candidates.append({"name": "Default Project Client", "client_id": DEFAULT_CLIENT_ID, "client_secret": DEFAULT_CLIENT_SECRET})
    candidates.append({"name": "OAuth Playground Public Client", "client_id": "407408718192.apps.googleusercontent.com", "client_secret": os.environ.get("GDRIVE_CLIENT_SECRET", "")})

    error_logs = []
    for cfg in candidates:
        data = {
            "grant_type": "refresh_token",
            "refresh_token": token,
            "client_id": cfg["client_id"]
        }
        if cfg.get("client_secret"):
            data["client_secret"] = cfg["client_secret"]

        try:
            resp = requests.post(token_url, data=data, timeout=15)
            if resp.status_code == 200:
                body = resp.json()
                acc_token = body.get("access_token")
                if acc_token:
                    scopes = set((body.get("scope") or "").split())
                    if "https://www.googleapis.com/auth/drive" in scopes:
                        print("[OAuth] Drive grant: read/write on files accessible to the signed-in account.")
                    elif "https://www.googleapis.com/auth/drive.file" in scopes:
                        print("[OAuth] Drive grant: drive.file. Existing folders must also be authorized "
                              "for this app, for example through Google Picker.")
                    elif scopes:
                        print("[OAuth] No Drive scope for uploading to a dataset folder in this grant.")
                    else:
                        print("[OAuth] The refresh response did not report granted scopes.")
                    print(f"[OAuth Engine] [TOKEN SUCCESS] Successfully refreshed Google Drive Access Token via {cfg['name']} ({cfg['client_id']})!")
                    expiry = None
                    if body.get("expires_in") is not None:
                        expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=int(body["expires_in"]))
                    return Credentials(token=acc_token, expiry=expiry,
                                       refresh_token=body.get("refresh_token") or token,
                                       token_uri=token_url, client_id=cfg["client_id"],
                                       client_secret=cfg.get("client_secret") or "")
            else:
                try:
                    reason = resp.json().get("error", "")
                except ValueError:
                    reason = ""
                err_text = reason if reason in {"invalid_grant", "invalid_client", "unauthorized_client", "invalid_scope",
                                                "invalid_request", "access_denied"} else "token exchange failed"
                error_logs.append(f"{cfg['name']}: HTTP {resp.status_code} - {err_text}")
                print(f"[OAuth Engine] Candidate {cfg['name']} failed ({resp.status_code}): {err_text}")
        except requests.RequestException as exc:
            error_logs.append(f"{cfg['name']}: {type(exc).__name__}")

    summary_err = " | ".join(error_logs)
    if "unauthorized_client" in summary_err:
        raise RuntimeError(
            f"Google OAuth: Token và Client ID không khớp (HTTP 401: unauthorized_client). "
            f"Mã GDRIVE_REFRESH_TOKEN này được tạo từ một Client ID khác với Client ID mặc định. "
            f"Vui lòng tạo Google Cloud Service Account JSON (vào GDRIVE_CREDENTIALS_JSON) hoặc cấu hình đồng bộ GDRIVE_CLIENT_ID + GDRIVE_CLIENT_SECRET tương ứng. Chi tiết: {summary_err}"
        )
    raise RuntimeError(f"Failed to refresh Google Drive token from refresh_token. Last response: {summary_err}")


def exchange_refresh_token_for_access_token(refresh_token: str) -> str:
    """Return the current access token for callers that only need its value."""
    return _oauth_credentials(refresh_token).token


def get_oauth_drive_service(refresh_token: str):
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=_oauth_credentials(refresh_token))
