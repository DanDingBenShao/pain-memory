"""Layer 3 — Principle Miner: distill rules into reusable principles.

Closes the self-evolution loop: for every pattern rule not yet covered by a
principle, embed its warning text and either merge it into the most similar
existing principle (cosine > ``merge_threshold``) or create a new principle.
Existing principles also *expand coverage*: their statements are re-matched
against the memory index so newly added chains attach to the right
principle. Finally the principle index is rebuilt — principles feed back
into Layer 1 retrieval with weight ``principle_weight``.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .embedder import AutoEmbedder
from .store import MemoryStore

MERGE_THRESHOLD = 0.85
TOP_K = 5


def _cosine(query: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if targets.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    dots = targets @ query
    t_norms = np.linalg.norm(targets, axis=1)
    q_norm = np.linalg.norm(query)
    if q_norm < 1e-12:
        return np.zeros(targets.shape[0], dtype=np.float32)
    sims = np.where(t_norms > 1e-12, dots / (t_norms * q_norm), 0.0)
    return sims.astype(np.float32)


def _top_k(sims: np.ndarray, k: int) -> list[tuple[int, float]]:
    if sims.shape[0] == 0:
        return []
    k = min(k, sims.shape[0])
    top = np.argsort(sims)[-k:][::-1]
    return [(int(i), float(sims[i])) for i in top]


class PrincipleMiner:
    def __init__(self, store: MemoryStore, embedder: AutoEmbedder | None = None):
        self.store = store
        self.embedder = embedder or AutoEmbedder()

    def mine(self, merge_threshold: float = MERGE_THRESHOLD) -> dict[str, Any]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        principles: dict[str, Any] = self.store.load_principles().get("principles", {})
        rules = self.store.load_rules()
        chain_emb, chain_ids = self.store.load_index()

        summary: dict[str, Any] = {
            "principles_before": len(principles),
            "rules_total": len(rules),
            "chain_expansions": [],
            "merged_rules": [],
            "created_principles": [],
        }

        if not rules:
            summary["message"] = "No pattern rules to mine yet (run `pm grow` first)"
            summary["principles_after"] = len(principles)
            return summary

        if not principles:
            # Bootstrap: every rule becomes its own first-generation principle.
            for rule in rules:
                pid = self._next_principle_id(principles)
                principles[pid] = {
                    "id": pid,
                    "title": self._title_from_rule(rule),
                    "statement": self._statement_from_rule(rule),
                    "source_chains": list(rule.get("source_chains", [])),
                    "source_rules": [rule["id"]],
                    "created": today,
                    "updated": today,
                    "severity": rule.get("severity", "P2"),
                }
                summary["created_principles"].append(
                    {"principle_id": pid, "rule_id": rule["id"]}
                )

        # Step 1: expand existing principle coverage with new chains
        if principles and chain_emb.shape[0] > 0 and chain_ids:
            for pid, principle in principles.items():
                statement = principle.get("statement", "")
                if not statement:
                    continue
                vec = self.embedder.embed(statement)
                if vec.size != chain_emb.shape[1]:
                    continue
                sims = _cosine(vec, chain_emb)
                existing = set(principle.get("source_chains", []))
                added = [
                    chain_ids[i]
                    for i, _ in _top_k(sims, TOP_K)
                    if chain_ids[i] not in existing and i < len(chain_ids)
                ]
                if added:
                    principle.setdefault("source_chains", []).extend(added)
                    principle["updated"] = today
                    summary["chain_expansions"].append(
                        {"principle_id": pid, "new_chains": added}
                    )

        # Step 2: cover uncovered rules — merge or create
        covered = {
            rid
            for p in principles.values()
            for rid in p.get("source_rules", [])
        }
        uncovered = [r for r in rules if r.get("id") not in covered]
        if uncovered and principles:
            p_emb, p_ids = self._principle_matrix(principles)
            for rule in uncovered:
                warning = rule.get("warning", "")
                if not warning:
                    continue
                # Compare statement-to-statement so the match is not skewed
                # by the rule's rendering boilerplate.
                statement = self._statement_from_rule(rule)
                vec = self.embedder.embed(statement)
                best_sim, best_idx = 0.0, -1
                if p_emb.shape[0] and vec.size == p_emb.shape[1]:
                    sims = _cosine(vec, p_emb)
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])

                if best_sim > merge_threshold and 0 <= best_idx < len(p_ids):
                    target = principles[p_ids[best_idx]]
                    if rule["id"] not in target.get("source_rules", []):
                        target.setdefault("source_rules", []).append(rule["id"])
                        target["updated"] = today
                    summary["merged_rules"].append(
                        {
                            "principle_id": p_ids[best_idx],
                            "rule_id": rule["id"],
                            "similarity": round(best_sim, 4),
                        }
                    )
                else:
                    pid = self._next_principle_id(principles)
                    principles[pid] = {
                        "id": pid,
                        "title": self._title_from_rule(rule),
                        "statement": self._statement_from_rule(rule),
                        "source_chains": list(rule.get("source_chains", [])),
                        "source_rules": [rule["id"]],
                        "created": today,
                        "updated": today,
                        "severity": rule.get("severity", "P2"),
                    }
                    new_vec = self.embedder.embed(
                        principles[pid]["statement"]
                    ).reshape(1, -1)
                    if p_emb.shape[0] == 0 or p_emb.shape[1] != new_vec.shape[1]:
                        p_emb = np.empty((0, new_vec.shape[1]), dtype=np.float32)
                    p_emb = np.vstack([p_emb, new_vec]) if p_emb.size else new_vec
                    p_ids.append(pid)
                    summary["created_principles"].append(
                        {"principle_id": pid, "rule_id": rule["id"]}
                    )

        # Step 3: rebuild the principle index (principles feed back to Layer 1)
        if principles:
            self._rebuild_and_save(principles)
            self.store.activity.log(
                "miner",
                "update_principles",
                {
                    "principle_count": len(principles),
                    "created": [c["principle_id"] for c in summary["created_principles"]],
                    "merged": [m["principle_id"] for m in summary["merged_rules"]],
                },
            )
        summary["principles_after"] = len(principles)
        return summary

    # ------------------------------------------------------------------ #

    def _principle_matrix(
        self, principles: dict[str, Any]
    ) -> tuple[np.ndarray, list[str]]:
        pids = sorted(principles.keys())
        if not pids:
            return np.empty((0, 1), dtype=np.float32), []
        vecs = [self.embedder.embed(principles[p].get("statement", "") or p) for p in pids]
        emb = np.array(vecs, dtype=np.float32)
        return emb, pids

    def _rebuild_and_save(self, principles: dict[str, Any]) -> None:
        emb, pids = self._principle_matrix(principles)
        if emb.shape[0] == 0:
            return
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        self.store.save_principle_index(
            emb / norms, pids, np.full(len(pids), 2.0, dtype=np.float32)
        )
        self.store.save_principles({"principles": principles})

    @staticmethod
    def _next_principle_id(principles: dict[str, Any]) -> str:
        n = 1
        while f"principle_{n:03d}" in principles:
            n += 1
        return f"principle_{n:03d}"

    _HEADER_RE = re.compile(r"^⚠\s*Auto-detected pattern \[[^\]]*\][^\n]*\n?")

    @classmethod
    def _statement_from_rule(cls, rule: dict[str, Any]) -> str:
        """Condense a rule's warning into a generalizable principle statement."""
        text = rule.get("warning", "").strip()
        text = cls._HEADER_RE.sub("", text)
        # Drop the trailing boilerplate sentence about boundaries/verification
        text = re.sub(
            r"\n?\s*Before acting, confirm.*$", "", text, flags=re.DOTALL
        ).strip()
        return text or rule.get("principle", "pattern rule")

    @staticmethod
    def _title_from_rule(rule: dict[str, Any]) -> str:
        rid = rule.get("id", "")
        if "-" in rid and not rid.endswith("-AUTO"):
            return rid.split("-", 1)[1]
        principle = rule.get("principle", "")
        return principle or rid
