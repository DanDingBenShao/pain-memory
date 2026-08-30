"""MemoryStore — JSON + npz persistence for one scope.

Layout inside ``store_dir``::

    chains.json           memory chains (verified pain points)
    index.npz             chain embeddings + ids
    principles.json       mined principles (Layer 3)
    principle_index.npz   principle embeddings + ids + weights
    rules.json            auto-grown pattern rules (Layer 2)
    activity.log          JSONL activity log

File formats are backward compatible with the original
``~/.claude/tools/pain-memory/memory`` directory: point ``home``/``scope``
at the old data and it reads it as-is.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .activity import ActivityLog

CHAINS_FILE = "chains.json"
INDEX_FILE = "index.npz"
PRINCIPLES_FILE = "principles.json"
PRINCIPLE_INDEX_FILE = "principle_index.npz"
RULES_FILE = "rules.json"


class MemoryStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.activity = ActivityLog(self.dir / "activity.log")

    # ------------------------------------------------------------------ #
    # Chains
    # ------------------------------------------------------------------ #

    def load_chains(self) -> dict[str, Any]:
        data = self._load_json(CHAINS_FILE, {"chains": {}, "next_id": 100})
        return data

    def save_chains(self, data: dict[str, Any]) -> None:
        self._save_json(CHAINS_FILE, data)

    def confirm_chain(self, chain_id: str) -> bool:
        """Promote a chain to confirmed and bump its recurrence (success capture).

        Sets ``confirmed`` on the chain and appends a ``verified`` recurrence
        event (copying the previous event's content) so readers that inspect
        the last event's ``result`` — rendering trust, stats — see a trusted
        memory. Single-process read-modify-write; not thread-safe by design.
        """
        data = self.load_chains()
        chain = data.get("chains", {}).get(chain_id)
        if not chain:
            return False
        events = chain.setdefault("events", [])
        last = events[-1] if events else {}
        now = datetime.now(timezone.utc).isoformat()
        events.append(
            {
                "timestamp": now,
                "summary": last.get("summary", ""),
                "workaround": last.get("workaround", ""),
                "result": "verified",
                "context_snapshot": last.get("context_snapshot", ""),
            }
        )
        chain["event_count"] = chain.get("event_count", 0) + 1
        chain["confirmed"] = True
        chain["last_seen"] = now
        data["chains"][chain_id] = chain
        self.save_chains(data)
        return True

    # ------------------------------------------------------------------ #
    # Chain index (embeddings)
    # ------------------------------------------------------------------ #

    def load_index(self) -> tuple[np.ndarray, list[str]]:
        return self._load_npz_index(INDEX_FILE, id_key="chain_ids")

    def save_index(self, embeddings: np.ndarray, chain_ids: list[str]) -> None:
        np.savez(
            self.dir / INDEX_FILE,
            embeddings=embeddings.astype(np.float32),
            chain_ids=np.array(chain_ids),
        )

    # ------------------------------------------------------------------ #
    # Principles
    # ------------------------------------------------------------------ #

    def load_principles(self) -> dict[str, Any]:
        return self._load_json(PRINCIPLES_FILE, {"principles": {}})

    def save_principles(self, data: dict[str, Any]) -> None:
        self._save_json(PRINCIPLES_FILE, data)

    def load_principle_index(
        self, default_weight: float = 2.0
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        path = self.dir / PRINCIPLE_INDEX_FILE
        if not path.exists():
            return (
                np.empty((0, 1), dtype=np.float32),
                [],
                np.empty(0, dtype=np.float32),
            )
        try:
            data = np.load(path, allow_pickle=True)
            emb = data.get("embeddings", np.empty((0, 1), dtype=np.float32))
            ids = self._npz_ids(data.get("principle_ids", []))
            weights = data.get(
                "weights", np.full(len(ids), default_weight, dtype=np.float32)
            )
            return emb, ids, np.asarray(weights, dtype=np.float32)
        except Exception:
            return (
                np.empty((0, 1), dtype=np.float32),
                [],
                np.empty(0, dtype=np.float32),
            )

    def save_principle_index(
        self, embeddings: np.ndarray, principle_ids: list[str], weights: np.ndarray
    ) -> None:
        np.savez_compressed(
            self.dir / PRINCIPLE_INDEX_FILE,
            embeddings=embeddings.astype(np.float32),
            principle_ids=np.array(principle_ids),
            weights=np.asarray(weights, dtype=np.float32),
        )

    # ------------------------------------------------------------------ #
    # Pattern rules (Layer 2 output)
    # ------------------------------------------------------------------ #

    def load_rules(self) -> list[dict[str, Any]]:
        return self._load_json(RULES_FILE, {"rules": []}).get("rules", [])

    def save_rules(self, rules: list[dict[str, Any]]) -> None:
        self._save_json(RULES_FILE, {"rules": rules})

    # ------------------------------------------------------------------ #
    # Stats / maintenance
    # ------------------------------------------------------------------ #

    def stats(self) -> dict[str, Any]:
        chains = self.load_chains().get("chains", {})
        principles = self.load_principles().get("principles", {})
        emb, ids = self.load_index()
        p_emb, p_ids, _ = self.load_principle_index()
        verified = sum(
            1
            for c in chains.values()
            if (c.get("events") or [{}])[-1].get("result") == "verified"
        )
        return {
            "store_dir": str(self.dir),
            "chains": len(chains),
            "verified_chains": verified,
            "chain_embeddings": len(ids),
            "principles": len(principles),
            "principle_embeddings": len(p_ids),
            "index_dim": int(emb.shape[1]) if emb.size else 0,
        }

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _load_json(self, name: str, default: Any) -> Any:
        path = self.dir / name
        if not path.exists():
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _save_json(self, name: str, data: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / name, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _npz_ids(raw: Any) -> list[str]:
        try:
            items = raw.tolist() if isinstance(raw, np.ndarray) else list(raw)
        except Exception:
            return []
        return [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in items]

    def _load_npz_index(self, name: str, id_key: str) -> tuple[np.ndarray, list[str]]:
        path = self.dir / name
        if not path.exists():
            return np.empty((0, 1), dtype=np.float32), []
        try:
            data = np.load(path, allow_pickle=True)
            emb = data.get("embeddings", np.empty((0, 1), dtype=np.float32))
            return emb, self._npz_ids(data.get(id_key, []))
        except Exception:
            return np.empty((0, 1), dtype=np.float32), []
