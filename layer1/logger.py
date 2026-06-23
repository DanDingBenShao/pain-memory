#!/usr/bin/env python3
"""Shared activity logger for Pain Memory system.

Appends one JSON line per event to memory/activity.log.
Auto-rotates: keeps last 2000 lines, truncates to 1000 when exceeded.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parent.parent / "memory"
_LOG_FILE = _LOG_DIR / "activity.log"
_MAX_LINES = 2000
_KEEP_LINES = 1000


def _rotate() -> None:
    """Truncate log when it exceeds max lines."""
    if not _LOG_FILE.exists():
        return
    try:
        lines = _LOG_FILE.read_text(encoding="utf-8").splitlines()
        if len(lines) > _MAX_LINES:
            _LOG_FILE.write_text("\n".join(lines[-_KEEP_LINES:]) + "\n", encoding="utf-8")
    except Exception:
        pass


def log_activity(component: str, action: str, details: dict | None = None) -> None:
    """Append an activity event to the log.

    Args:
        component: e.g. "retriever", "writer", "grower", "miner"
        action:   e.g. "inject", "create_chain", "new_rule", "new_principle"
        details:  arbitrary key-value dict
    """
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "component": component,
        "action": action,
    }
    if details:
        entry["details"] = details

    try:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass

    _rotate()
