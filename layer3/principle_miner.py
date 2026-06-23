#!/usr/bin/env python3
"""
principle_miner.py — Layer 3 of Pain Memory self-evolution system.

Mines common root causes from Pattern Guard rules and memory chains,
extracts/updates principles, and feeds them back into the retrieval index.

Usage:
    python principle_miner.py

Output:
    JSON summary of new/updated/merged principles to stdout.
    Status messages to stderr.

Requirements: Python 3.10+, numpy (pure stdlib + numpy).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import datetime
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Paths — derived from file location
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_THIS_DIR)  # pain-memory root
MEMORY_DIR = os.path.join(BASE_DIR, "memory")
PATTERN_GUARD_DIR = os.path.join(os.path.dirname(BASE_DIR), "pattern-guard")

sys.path.insert(0, os.path.join(BASE_DIR, "layer1"))
from logger import log_activity  # noqa: E402

PRINCIPLES_FILE = os.path.join(MEMORY_DIR, "principles.json")
PRINCIPLE_INDEX_FILE = os.path.join(MEMORY_DIR, "principle_index.npz")
CHAINS_FILE = os.path.join(MEMORY_DIR, "chains.json")
INDEX_FILE = os.path.join(MEMORY_DIR, "index.npz")
RULES_FILE = os.path.join(PATTERN_GUARD_DIR, "rules.json")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MERGE_THRESHOLD = 0.85       # similarity threshold: merge rule into principle
TOP_K = 5                     # top-K memory chains to check per principle
PRINCIPLE_WEIGHT: float = 2.0  # retrieval weight for principles
_EMBED_DIM = 768              # set dynamically from embedder in main()

# Known engineering principle IDs → short Chinese titles
PRINCIPLE_TITLES: dict[str, str] = {
    "P1-BOUNDARY": "边界合约",
    "P2-SILENT": "沉默成功",
    "P3-STATE": "可变状态",
    "P4-FEEDBACK": "闭环反馈",
    "P5-INTEGRITY": "完整性",
    "P6-VERIFY": "验证必要性",
}

TODAY = datetime.date.today().isoformat()  # e.g. "2026-06-18"

# ---------------------------------------------------------------------------
# Embedder (with fallback)
# ---------------------------------------------------------------------------


class MockEmbedder:
    """Deterministic pseudo-embedder using SHA-256 when PainEmbedder is unavailable."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        repeats = self.dim // len(h) + 1
        vec = np.frombuffer(h * repeats, dtype=np.float32)[:self.dim].copy()
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            vec /= norm
        return vec


def _get_embedder():
    """Try importing PainEmbedder from layer1; fall back to MockEmbedder."""
    try:
        sys.path.insert(0, BASE_DIR)
        from layer1.embedder import PainEmbedder  # type: ignore[import-untyped]

        print("[principle_miner] Using PainEmbedder (sentence-transformers)", file=sys.stderr)
        return PainEmbedder()
    except (ImportError, Exception) as exc:
        print(
            f"[principle_miner] PainEmbedder unavailable ({exc}), using MockEmbedder",
            file=sys.stderr,
        )
        return MockEmbedder(dim=_EMBED_DIM)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def load_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------


def cosine_similarity_matrix(query: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return per-row cosine similarity between query (1-D) and each target row."""
    dots = np.dot(targets, query)
    t_norms = np.linalg.norm(targets, axis=1)
    q_norm = np.linalg.norm(query)
    if q_norm < 1e-12:
        return np.zeros(targets.shape[0], dtype=np.float32)
    sims = np.where(t_norms > 1e-12, dots / (t_norms * q_norm), 0.0)
    return sims.astype(np.float32)


def top_k_indices(sims: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return [(index, similarity)] for the top-k entries (descending)."""
    if sims.shape[0] == 0:
        return []
    k = min(k, sims.shape[0])
    top = np.argsort(sims)[-k:][::-1]
    return [(int(idx), float(sims[idx])) for idx in top]


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------


def load_principles() -> dict[str, Any]:
    """Load principles.json → {principle_id: principle, ...}."""
    data = load_json(PRINCIPLES_FILE, {"principles": {}})
    return data.get("principles", {})  # type: ignore[return-value]


def load_principle_index() -> tuple[np.ndarray, list[str], np.ndarray]:
    """
    Load principle_index.npz.

    Returns (embeddings, principle_ids, weights).
    Returns empty defaults if file does not exist.
    """
    if not os.path.exists(PRINCIPLE_INDEX_FILE):
        empty = np.empty((0, _EMBED_DIM), dtype=np.float32)
        return empty, [], np.empty((0,), dtype=np.float32)

    try:
        data = np.load(PRINCIPLE_INDEX_FILE, allow_pickle=True)
        emb: np.ndarray = data.get("embeddings", np.empty((0, _EMBED_DIM), dtype=np.float32))
        pids_raw = data.get("principle_ids", [])
        pids: list[str] = list(pids_raw) if isinstance(pids_raw, np.ndarray) else list(pids_raw)
        wgt: np.ndarray = data.get("weights", np.full(len(pids), PRINCIPLE_WEIGHT, dtype=np.float32))
        return emb, pids, wgt
    except Exception as exc:
        print(f"[principle_miner] Warning: failed to load {PRINCIPLE_INDEX_FILE} ({exc})", file=sys.stderr)
        return np.empty((0, _EMBED_DIM), dtype=np.float32), [], np.empty((0,), dtype=np.float32)


def load_chains() -> dict[str, Any]:
    """Load chains.json → {chain_id: chain, ...}."""
    data = load_json(CHAINS_FILE, {"chains": {}})
    return data.get("chains", {})  # type: ignore[return-value]


def load_index() -> tuple[np.ndarray, list[str]]:
    """Load index.npz → (embeddings, chain_ids)."""
    if not os.path.exists(INDEX_FILE):
        return np.empty((0, _EMBED_DIM), dtype=np.float32), []
    try:
        data = np.load(INDEX_FILE, allow_pickle=True)
        emb: np.ndarray = data.get("embeddings", np.empty((0, _EMBED_DIM), dtype=np.float32))
        cids_raw = data.get("chain_ids", [])
        cids: list[str] = list(cids_raw) if isinstance(cids_raw, np.ndarray) else list(cids_raw)
        return emb, cids
    except Exception as exc:
        print(f"[principle_miner] Warning: failed to load {INDEX_FILE} ({exc})", file=sys.stderr)
        return np.empty((0, _EMBED_DIM), dtype=np.float32), []


def load_rules() -> list[dict[str, Any]]:
    """Load rules.json → list of rule dicts."""
    data = load_json(RULES_FILE, {"rules": []})
    return data.get("rules", [])  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Principle ID generation
# ---------------------------------------------------------------------------


def _next_principle_id(principles: dict[str, Any]) -> str:
    """Return the next available principle_XXX id."""
    existing = set(principles.keys())
    n = 1
    while f"principle_{n:03d}" in existing:
        n += 1
    return f"principle_{n:03d}"


# ---------------------------------------------------------------------------
# Rule text extraction helpers
# ---------------------------------------------------------------------------

_RULE_TITLE_PATTERN = re.compile(r"原则\s*#\d+\s*\[.*?\]\s*适用\s*[：:]\s*")


def _extract_title_from_rule(rule: dict[str, Any]) -> str:
    """Extract a short Chinese title from a rule dict."""
    rid: str = rule.get("id", "")

    # 1. Known mapping
    if rid in PRINCIPLE_TITLES:
        return PRINCIPLE_TITLES[rid]

    # 2. Try the rule's "principle" field: "原则 #N [主题]: 描述"
    principle_field: str = rule.get("principle", "")
    if "]: " in principle_field:
        return principle_field.split("]: ", 1)[1]

    # 3. Fall back to the ID suffix
    if "-" in rid:
        return rid.split("-", 1)[1]
    return rid


def _extract_statement_from_rule(rule: dict[str, Any]) -> str:
    """
    Extract a concise, generalised principle statement from a rule.

    Strips emoji prefix, '原则 #N [TITLE] 适用:' header and '历史坑' footer.
    """
    warning: str = rule.get("warning", "")
    # Strip leading emoji/icon
    text = warning.strip()
    if text.startswith("⚠️ "):
        text = text[2:].strip()
    # Remove "原则 #X [TITLE] 适用:" header
    text = _RULE_TITLE_PATTERN.sub("", text)
    # Remove trailing "历史坑 ..."
    if "历史坑" in text:
        text = text.split("历史坑")[0].strip()
    # Remove trailing whitespace lines
    text = text.rstrip()
    return text


# ---------------------------------------------------------------------------
# Step 2 — expand existing principle chain coverage
# ---------------------------------------------------------------------------


def expand_principle_chains(
    principles: dict[str, Any],
    embedder: Any,
    index_embeddings: np.ndarray,
    chain_ids: list[str],
    chains: dict[str, Any],
) -> dict[str, list[str]]:
    """
    For each existing principle, embed its statement, search index.npz for
    top-K similar memory chains, and add any newly matched chain to the
    principle's source_chains.

    Returns {principle_id: [newly_added_chain_id, ...]}.
    """
    updates: dict[str, list[str]] = {}

    for pid, principle in principles.items():
        statement: str = principle.get("statement", "")
        if not statement:
            continue

        vec = embedder.embed(statement)
        sims = cosine_similarity_matrix(vec, index_embeddings)
        matches = top_k_indices(sims, TOP_K)

        existing_chains = set(principle.get("source_chains", []))
        added: list[str] = []

        for idx, _sim in matches:
            if idx < len(chain_ids):
                cid = chain_ids[idx]
                if cid not in existing_chains and cid in chains:
                    added.append(cid)

        if added:
            principle.setdefault("source_chains", []).extend(added)
            principle["updated"] = TODAY
            updates[pid] = added
            print(
                f"[principle_miner] {pid}: expanded coverage with {len(added)} chain(s): {added}",
                file=sys.stderr,
            )

    return updates


# ---------------------------------------------------------------------------
# Step 3 — find uncovered rules
# ---------------------------------------------------------------------------


def _covered_rule_ids(principles: dict[str, Any]) -> set[str]:
    """Return the set of all rule IDs referenced in any principle's source_rules."""
    covered: set[str] = set()
    for p in principles.values():
        for rid in p.get("source_rules", []):
            covered.add(rid)
    return covered


def find_uncovered_rules(
    rules: list[dict[str, Any]],
    principles: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return rules whose id does NOT appear in any existing principle's source_rules."""
    covered = _covered_rule_ids(principles)
    return [r for r in rules if r["id"] not in covered]


# ---------------------------------------------------------------------------
# Step 4 — merge or create principles for uncovered rules
# ---------------------------------------------------------------------------


def merge_or_create_principles(
    uncovered_rules: list[dict[str, Any]],
    principles: dict[str, Any],
    embedder: Any,
    principle_embeddings: np.ndarray,
    principle_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """
    For each uncovered rule:
      - embed its warning text
      - find the most similar existing principle
      - if sim > MERGE_THRESHOLD -> merge (add rule id to source_rules)
      - else -> create a new principle

    Returns {"merged": [...], "created": [...]} for the summary.
    """
    merged: list[dict[str, Any]] = []
    created: list[dict[str, Any]] = []

    # Local references we will extend as we go so subsequent rules see
    # newly created principles too.
    emb = principle_embeddings
    pids = principle_ids

    for rule in uncovered_rules:
        warning_text: str = rule.get("warning", "")
        if not warning_text:
            continue

        rule_vec = embedder.embed(warning_text)

        best_sim = 0.0
        best_idx = -1

        if emb.shape[0] > 0:
            sims = cosine_similarity_matrix(rule_vec, emb)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

        if best_sim > MERGE_THRESHOLD and 0 <= best_idx < len(pids):
            # Merge into the most similar existing principle
            target_pid = pids[best_idx]
            target = principles[target_pid]
            rule_id: str = rule["id"]

            if rule_id not in target.get("source_rules", []):
                target.setdefault("source_rules", []).append(rule_id)
                target["updated"] = TODAY

            merged.append({
                "principle_id": target_pid,
                "rule_id": rule_id,
                "similarity": round(best_sim, 4),
                "title": target.get("title", ""),
            })
            print(
                f"[principle_miner] Merged rule {rule_id} into {target_pid} "
                f"(sim={best_sim:.4f}, title='{target.get('title', '')}')",
                file=sys.stderr,
            )
        else:
            # Create a new principle
            new_id = _next_principle_id(principles)
            new_principle: dict[str, Any] = {
                "id": new_id,
                "title": _extract_title_from_rule(rule),
                "statement": _extract_statement_from_rule(rule),
                "source_chains": [],
                "source_rules": [rule["id"]],
                "embedding_idx": emb.shape[0],  # will be appended to index
                "created": TODAY,
                "updated": TODAY,
                "severity": rule.get("severity", "warn"),
            }
            principles[new_id] = new_principle

            created.append({
                "principle_id": new_id,
                "rule_id": rule["id"],
                "title": new_principle["title"],
                "severity": new_principle["severity"],
            })
            print(
                f"[principle_miner] Created {new_id} from rule {rule['id']} "
                f"(title='{new_principle['title']}')",
                file=sys.stderr,
            )

            # Extend local arrays so subsequent uncovered rules can merge
            # into this newly created principle.
            new_vec = embedder.embed(new_principle["statement"])
            emb = np.vstack([emb, new_vec.reshape(1, _EMBED_DIM)])
            pids.append(new_id)

    return {"merged": merged, "created": created}


# ---------------------------------------------------------------------------
# Step 1a — seed initial principles when principles.json is empty
# ---------------------------------------------------------------------------


def seed_initial_principles(
    rules: list[dict[str, Any]],
    embedder: Any,
) -> dict[str, Any]:
    """
    Seed the first-generation principles from the six known engineering
    principle rules (P1-P6) when principles.json is empty and rules exist.

    Returns {"principles": {pid: ...}, "created": [...]}.
    """
    principles: dict[str, Any] = {}
    created: list[dict[str, Any]] = []
    rule_map = {r["id"]: r for r in rules}

    for rid, title in PRINCIPLE_TITLES.items():
        rule = rule_map.get(rid)
        if rule is None:
            continue

        pid = _next_principle_id(principles)
        principles[pid] = {
            "id": pid,
            "title": title,
            "statement": _extract_statement_from_rule(rule),
            "source_chains": [],
            "source_rules": [rid],
            "embedding_idx": len(created),  # placeholder; rebuilt at final step
            "created": TODAY,
            "updated": TODAY,
            "severity": rule.get("severity", "error"),
        }
        created.append({
            "principle_id": pid,
            "rule_id": rid,
            "title": title,
            "severity": rule.get("severity", "error"),
        })
        print(
            f"[principle_miner] Seeded {pid} from {rid} (title='{title}')",
            file=sys.stderr,
        )

    return {"principles": principles, "created": created}


# ---------------------------------------------------------------------------
# Index rebuild
# ---------------------------------------------------------------------------


def rebuild_principle_index(
    principles: dict[str, Any],
    embedder: Any,
) -> tuple[np.ndarray, list[str]]:
    """
    Re-embed every principle's statement and build a fresh principle_index.

    Updates each principle's embedding_idx in-place.
    Returns (embeddings, sorted_pids).
    """
    if not principles:
        return np.empty((0, _EMBED_DIM), dtype=np.float32), []

    sorted_pids = sorted(principles.keys())
    texts = [principles[pid].get("statement", "") for pid in sorted_pids]

    vecs = [embedder.embed(t) for t in texts]
    embeddings = np.array(vecs, dtype=np.float32)

    # Normalise rows to unit length
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    embeddings = embeddings / norms

    for i, pid in enumerate(sorted_pids):
        principles[pid]["embedding_idx"] = i

    return embeddings, sorted_pids


def save_principle_index(
    embeddings: np.ndarray,
    sorted_pids: list[str],
) -> None:
    """Write principle_index.npz."""
    weights = np.full(len(sorted_pids), PRINCIPLE_WEIGHT, dtype=np.float32)
    _ensure_dir(MEMORY_DIR)
    np.savez_compressed(
        PRINCIPLE_INDEX_FILE,
        embeddings=embeddings,
        principle_ids=np.array(sorted_pids, dtype="U"),
        weights=weights,
    )


# ---------------------------------------------------------------------------
# Console printer
# ---------------------------------------------------------------------------


def _print_summary(summary: dict[str, Any]) -> None:
    """Dump summary dict as JSON to stdout."""
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    # Ensure stdout outputs UTF-8 (important on Windows for Chinese text)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    print("[principle_miner] Starting Layer 3 principle mining...", file=sys.stderr)
    _ensure_dir(MEMORY_DIR)

    # ---- Load all data files ------------------------------------------
    principles = load_principles()
    rules = load_rules()
    chain_index_embeddings, chain_ids = load_index()
    chains = load_chains()
    principle_embeddings, principle_ids, _principle_weights = load_principle_index()

    print(
        f"[principle_miner] Loaded {len(principles)} principles, "
        f"{len(rules)} rules, {len(chains)} chains, "
        f"{chain_index_embeddings.shape[0]} index vectors",
        file=sys.stderr,
    )

    embedder = _get_embedder()
    global _EMBED_DIM
    _EMBED_DIM = getattr(embedder, 'dim', _EMBED_DIM)

    # Summary accumulator
    summary: dict[str, Any] = {
        "timestamp": TODAY,
        "principles_before": len(principles),
        "rules_total": len(rules),
        "chains_total": len(chains),
        "chain_expansions": [],
        "merged_rules": [],
        "created_principles": [],
        "seeded": [],
    }

    # ---- Step 1a: Seed if empty but rules exist -----------------------
    if not principles and rules:
        print(
            "[principle_miner] principles.json is empty — seeding from P1-P6 rules",
            file=sys.stderr,
        )
        seed_result = seed_initial_principles(rules, embedder)
        principles = seed_result["principles"]
        summary["seeded"] = seed_result["created"]

        # Rebuild the in-memory principle index for subsequent steps
        principle_embeddings, principle_ids = rebuild_principle_index(principles, embedder)
        summary["principles_after_seed"] = len(principles)

    # ---- Step 2: Expand existing principle chain coverage -------------
    if principles and chain_index_embeddings.shape[0] > 0 and chain_ids:
        expansions = expand_principle_chains(
            principles,
            embedder,
            chain_index_embeddings,
            chain_ids,
            chains,
        )
        for pid, new_chains in expansions.items():
            summary["chain_expansions"].append({
                "principle_id": pid,
                "new_chains": new_chains,
            })

    # ---- Step 3 & 4: Find uncovered rules -> merge or create -----------
    if principles:
        # Ensure principle_embeddings is current (chain expansion does not
        # change statement text, so embeddings remain valid — unless we
        # just seeded).
        if principle_embeddings.shape[0] != len(principles):
            principle_embeddings, principle_ids = rebuild_principle_index(principles, embedder)

        uncovered = find_uncovered_rules(rules, principles)
        print(f"[principle_miner] Found {len(uncovered)} uncovered rule(s)", file=sys.stderr)

        if uncovered:
            mc_result = merge_or_create_principles(
                uncovered,
                principles,
                embedder,
                principle_embeddings,
                principle_ids,
            )
            summary["merged_rules"] = mc_result["merged"]
            summary["created_principles"] = mc_result["created"]
    else:
        print("[principle_miner] No principles to process (no rules to seed from)", file=sys.stderr)

    # ---- Step 5: Rebuild and save principle index ---------------------
    if principles:
        embeddings, sorted_pids = rebuild_principle_index(principles, embedder)
        save_principle_index(embeddings, sorted_pids)

        # Save principles.json
        save_json(PRINCIPLES_FILE, {"principles": principles})
        print(
            f"[principle_miner] Saved {len(principles)} principles to {PRINCIPLES_FILE}",
            file=sys.stderr,
        )
        log_activity("miner", "update_principles", {
            "principle_count": len(principles),
            "created": [c["principle_id"] for c in summary.get("created_principles", [])],
            "merged": [m["principle_id"] for m in summary.get("merged_rules", [])],
        })
    else:
        print("[principle_miner] No principles to save", file=sys.stderr)

    # ---- Output summary -----------------------------------------------
    _print_summary(summary)


if __name__ == "__main__":
    main()
