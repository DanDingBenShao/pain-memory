"""Rotating JSONL activity log.

One JSON object per line in ``activity.log``. Kept tiny and crash-proof:
activity logging must never break the hook that calls it.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

_MAX_LINES = 2000
_KEEP_LINES = 1000


class ActivityLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def log(self, component: str, action: str, details: dict | None = None) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "component": component,
            "action": action,
        }
        if details:
            entry["details"] = details
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass
        self._rotate()

    def tail(self, n: int = 30) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            out = []
            for line in lines[-n:]:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def _rotate(self) -> None:
        """Probabilistic rotation check (~1/20 writes) to keep hook I/O low."""
        try:
            if (datetime.now().microsecond % 20) != 0 or not self.path.exists():
                return
            lines = self.path.read_text(encoding="utf-8").splitlines()
            if len(lines) > _MAX_LINES:
                self.path.write_text(
                    "\n".join(lines[-_KEEP_LINES:]) + "\n", encoding="utf-8"
                )
        except Exception:
            pass
