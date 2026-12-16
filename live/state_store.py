"""
live/state_store.py  –  JSON virtual-trade persistence
=======================================================
The ShadowTracker's position state must survive a process restart
(VPS reboot, crash, systemd restart).  A plain JSON file is
intentional — zero dependencies, human-readable for debugging.

Atomic write via rename: if the process crashes mid-write, the
old .json is still intact (Linux rename is atomic).
"""

from __future__ import annotations
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        log.warning(f"State file unreadable, resetting: {exc}")
        return {}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    tmp.replace(path)   # atomic on Linux