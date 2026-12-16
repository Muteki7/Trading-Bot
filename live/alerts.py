"""
live/alerts.py  –  Telegram alert dispatcher
=============================================
Uses only outbound HTTPS (port 443) — compatible with your
VPS firewall config (inbound closed, outbound open).

Setup:
    export TG_BOT_TOKEN="<bot-token-from-@BotFather>"
    export TG_CHAT_ID="<your-personal-chat-id>"

Every alert is also appended to alerts.log as a fallback so
you never lose a signal even if Telegram is unreachable.
"""

from __future__ import annotations
import logging
import os
from datetime import datetime
from pathlib import Path
import requests

_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "")
_CHAT_ID   = os.environ.get("TG_CHAT_ID",   "")
_LOG_PATH  = Path("alerts.log")
log = logging.getLogger(__name__)


def send_alert(text: str) -> None:
    _log_locally(text)
    if not _BOT_TOKEN or not _CHAT_ID:
        log.warning("TG credentials not set; skipping Telegram.")
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{_BOT_TOKEN}/sendMessage",
            data={"chat_id": _CHAT_ID, "text": text},
            timeout=5,
        )
        if not resp.ok:
            log.warning(f"Telegram {resp.status_code}: {resp.text[:120]}")
    except Exception as exc:
        log.warning(f"Telegram alert failed: {exc}")


def _log_locally(text: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _LOG_PATH.open("a") as f:
            f.write(f"[{ts}]\n{text}\n{'-'*55}\n")
    except Exception as exc:
        log.warning(f"Local log failed: {exc}")