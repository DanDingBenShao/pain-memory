"""Layer 2 — Pattern Grower: cluster recurring pains into guard rules.

When enough semantically-similar memory chains accumulate (pairwise cosine
> ``cluster_threshold`` in a connected component of ≥ ``density_threshold``
members), the grower condenses them into a pattern rule — a generalized
warning with majority tags, dominant severity, and a confidence score
(average pairwise similarity). Each new rule is embedded and added to the
principle index with weight ``principle_weight`` so Layer 1 retrieval sees
it with priority.

Decoupled from the original: rules live in the store (``rules.json``), not
in a sibling tool directory. ``seed_initial_principles`` bootstraps the
first principles from hand-written seed rules when the principle library
is empty, mirroring the original P1–P6 flow.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

import numpy as np

from .embedder import AutoEmbedder
from .i18n import strings
from .store import MemoryStore

CLUSTER_THRESHOLD = 0.82
DENSITY_THRESHOLD = 3

# Generic engineering principle categories used to classify grown patterns.
# Keyword signatures match on pattern_type + tags.
PRINCIPLE_CATEGORIES: dict[str, list[str]] = {
    "Boundary contract": [
        "boundary", "contract", "interface", "api", "network", "http",
        "timeout", "connection", "refused", "blocked", "access", "auth",
        "cross-language", "serialization", "403", "429",
    ],
    "Silent failure": [
        "silent", "swallow", "empty", "no error", "pass", "continue",
        "blank", "no exception", "catch", "quiet",
    ],
    "Global mutable state": [
        "state", "global", "singleton", "config", "override", "pollution",
        "conflict", "environment", "env var", "cache",
    ],
    "Closed prediction loop": [
        "prediction", "estimate", "drift", "deviation", "feedback",
        "correction", "offset", "budget", "timing",
    ],
    "Generation vs integrity": [
        "integrity", "regex", "replace", "template", "sed", "string",
        "parser", "ast", "syntax", "generation", "format",
    ],
    "Unverified means broken": [
        "verify", "check", "assert", "test", "validation", "audit",
        "confirm", "probe",
    ],
}


def _category_for(pattern_type: str, tags: list[str]) -> str:
    texts = [pattern_type] + (tags or [])
    scores: dict[str, int] = {}
    for category, keywords in PRINCIPLE_CATEGORIES.items():
        score = 0
        for kw in keywords:
            for t in texts:
                if kw.lower() in t.lower():
                    score += 1
        if score > 0:
            scores[category] = score
    return max(scores, key=scores.get) if scores else "Boundary contract"


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    sim = (embeddings / norms) @ (embeddings / norms).T
    return np.nan_to_num(sim, nan=0.0)


def connected_components(adjacency: np.ndarray) -> list[list[int]]:
    n = adjacency.shape[0]
    visited = [False] * n
    components: list[list[int]] = []
    for i in range(n):
        if not visited[i]:
            component, stack = [], [i]
            while stack:
                node = stack.pop()
                if not visited[node]:
                    visited[node] = True
                    component.append(node)
                    for j in range(n):
                        if adjacency[node, j] and not visited[j]:
                            stack.append(j)
            components.append(component)
    return components


def drop_subset_clusters(clusters: list[list[int]]) -> list[list[int]]:
    """Remove clusters fully contained in a larger kept cluster."""
    indexed = sorted(enumerate(clusters), key=lambda x: (len(x[1]), x[0]), reverse=True)
    kept, kept_sets = [], []
    for _, cluster in indexed:
        cs = set(cluster)
        if not any(cs.issubset(s) for s in kept_sets):
            kept.append(cluster)
            kept_sets.append(cs)
    return kept


def overlaps_existing(chain_ids: list[str], existing_rules: list[dict]) -> bool:
    """A cluster sharing >50% of its chains with an existing rule is a dupe."""
    new_set = set(chain_ids)
    if not new_set:
        return False
    for rule in existing_rules:
        existing = set(rule.get("source_chains", []))
        if not existing:
            continue
        smaller = min(len(new_set), len(existing))
        if smaller and len(new_set & existing) / smaller > 0.5:
            return True
    return False


class PatternGrower:
    def __init__(self, store: MemoryStore, embedder: AutoEmbedder | None = None):
        self.store = store
        self.embedder = embedder or AutoEmbedder()
        self.t = strings("en")

    def grow(
        self,
        cluster_threshold: float = CLUSTER_THRESHOLD,
        density_threshold: int = DENSITY_THRESHOLD,
    ) -> dict:
        """Cluster chains and grow rules. Returns a JSON-serializable summary."""
        chains = self.store.load_chains().get("chains", {})
        if len(chains) < density_threshold:
            return self._summary(0, 0, f"Insufficient chains ({len(chains)} < {density_threshold})")

        emb, ids = self.store.load_index()
        aligned_ids: list[str] = []
        aligned_emb: list[np.ndarray] = []
        for i, cid in enumerate(ids):
            if cid in chains and i < emb.shape[0]:
                aligned_ids.append(cid)
                aligned_emb.append(emb[i])
        if len(aligned_ids) < density_threshold:
            return self._summary(0, 0, "No aligned chains found")

        matrix = cosine_similarity_matrix(np.array(aligned_emb, dtype=np.float32))
        adjacency = matrix > cluster_threshold
        dense = [
            c for c in connected_components(adjacency) if len(c) >= density_threshold
        ]
        dense = drop_subset_clusters(dense)
        if not dense:
            return self._summary(0, 0, f"No dense clusters (need >= {density_threshold} members)")

        existing_rules = self.store.load_rules()
        principles_data = self.store.load_principles()
        principles = principles_data.get("principles", {})

        new_rules: list[str] = []
        new_principles: list[str] = []
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        for cluster in dense:
            cluster_ids = [aligned_ids[i] for i in cluster]
            if overlaps_existing(cluster_ids, existing_rules):
                continue

            # Majority tags across the cluster
            tag_counter: Counter = Counter()
            for cid in cluster_ids:
                tag_counter.update(chains[cid].get("tags", []))
            majority = len(cluster_ids) / 2.0
            common_tags = [t for t, c in tag_counter.most_common() if c >= majority]

            pattern_type = Counter(
                chains[cid].get("pattern_type", "unknown") for cid in cluster_ids
            ).most_common(1)[0][0]

            severities = [chains[cid].get("severity", "P2") for cid in cluster_ids]
            rule_severity = "P1" if any(s in ("P0", "P1") for s in severities) else "P2"

            category = _category_for(pattern_type, common_tags)
            warning = self._warning_text(
                cluster_ids, chains, pattern_type, common_tags, category
            )

            pairwise = [
                float(matrix[cluster[i], cluster[j]])
                for i in range(len(cluster))
                for j in range(i + 1, len(cluster))
            ]
            confidence = round(sum(pairwise) / len(pairwise), 4) if pairwise else 0.0

            rule_id = self._next_rule_id(existing_rules, new_rules)
            rule = {
                "id": rule_id,
                "principle": category,
                "severity": rule_severity,
                "triggers": {"task_keywords": common_tags[:8], "require_all": False},
                "warning": warning,
                "source_chains": cluster_ids,
                "auto_generated": True,
                "confidence": confidence,
            }
            existing_rules.append(rule)
            new_rules.append(rule_id)

            principle_id = self._upsert_principle(
                principles, rule, warning, cluster_ids, rule_id, today
            )
            if principle_id:
                new_principles.append(principle_id)

        if new_rules:
            self.store.save_rules(existing_rules)
            principles_data["principles"] = principles
            self.store.save_principles(principles_data)
            self.store.activity.log(
                "grower",
                "new_rules",
                {"rule_ids": new_rules, "principle_ids": new_principles},
            )

        msg = (
            f"Grew {len(new_rules)} rule(s) and {len(new_principles)} principle(s) "
            f"from {len(dense)} cluster(s)"
            if new_rules
            else "No new patterns found"
        )
        return self._summary(
            len(dense), len(new_rules), msg, new_rules, new_principles
        )

    # ------------------------------------------------------------------ #

    def _warning_text(
        self,
        cluster_ids: list[str],
        chains: dict,
        pattern_type: str,
        tags: list[str],
        category: str,
    ) -> str:
        total_events = sum(chains[cid].get("event_count", 1) for cid in cluster_ids)
        workarounds = [
            e.get("workaround", "")
            for cid in cluster_ids
            for e in chains[cid].get("events", [])
            if e.get("workaround")
        ]
        parts = [
            f"⚠ Auto-detected pattern [{pattern_type}] mapped to principle: {category}.",
            f"Recurs across {len(cluster_ids)} memory chains "
            f"({total_events} events) characterized by: "
            f"{', '.join(tags[:5]) if tags else pattern_type}.",
        ]
        if workarounds:
            top = Counter(workarounds).most_common(1)[0][0]
            parts.append(f"  Common fix: {top}")
        parts.append(
            "  Before acting, confirm the boundary conditions hold; "
            "after acting, verify the result matches expectations."
        )
        return "\n".join(parts)

    def _next_rule_id(self, existing_rules: list[dict], batch: list[str]) -> str:
        nums = []
        for rid in [r.get("id", "") for r in existing_rules] + batch:
            if rid.startswith("P"):
                try:
                    nums.append(int(rid[1:].split("-")[0]))
                except ValueError:
                    pass
        return f"P{max(nums, default=0) + 1}-AUTO"

    def _upsert_principle(
        self,
        principles: dict,
        rule: dict,
        warning: str,
        cluster_ids: list[str],
        rule_id: str,
        today: str,
    ) -> str | None:
        try:
            vec = self.embedder.embed(warning).reshape(1, -1)
            next_n = len(principles) + 1
            pid = f"principle_{next_n:03d}"
            while pid in principles:
                next_n += 1
                pid = f"principle_{next_n:03d}"
            principles[pid] = {
                "id": pid,
                "title": f"Auto-grown pattern: {rule['triggers']['task_keywords'][:1] or rule['principle']}",
                "statement": warning,
                "source_chains": cluster_ids,
                "source_rules": [rule_id],
                "created": today,
                "updated": today,
                "severity": rule["severity"],
            }
            # Rebuild principle index with all principles
            pids = sorted(principles.keys())
            vecs = [
                self.embedder.embed(principles[p].get("statement", "") or p)
                for p in pids
            ]
            emb = np.array(vecs, dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            self.store.save_principle_index(
                emb / norms,
                pids,
                np.full(len(pids), 2.0, dtype=np.float32),
            )
            return pid
        except Exception:
            return None

    @staticmethod
    def _summary(
        clusters: int,
        rules: int,
        message: str,
        rule_ids: list[str] | None = None,
        principle_ids: list[str] | None = None,
    ) -> dict:
        return {
            "clusters_found": clusters,
            "rules_generated": rules,
            "new_rules": rule_ids or [],
            "new_principles": principle_ids or [],
            "message": message,
        }
