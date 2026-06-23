#!/usr/bin/env python3
"""Pain Memory Retriever — UserPromptSubmit hook.

Reads user prompt from stdin (JSON) -> embeds -> cosine retrieval against
memory chains + principles -> outputs formatted block if similarity > threshold.

Silent (no output) when nothing matches.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
from embedder import PainEmbedder, EMB_DIM
from logger import log_activity

TOOL_DIR = _THIS.parent
MEMORY_DIR = TOOL_DIR / "memory"
CHAINS_FILE = MEMORY_DIR / "chains.json"
INDEX_FILE = MEMORY_DIR / "index.npz"
PRINCIPLES_FILE = MEMORY_DIR / "principles.json"
PRINCIPLE_INDEX_FILE = MEMORY_DIR / "principle_index.npz"

RETRIEVAL_THRESHOLD = 0.70
PRINCIPLE_WEIGHT = 2.0
MAX_RESULTS = 3


def _is_project_context() -> bool:
    """Check if cwd is within a recognizable project directory."""
    cwd = os.path.abspath(os.getcwd())
    # Strong markers only — .git and ATLAS.md are definitive project signals.
    # package.json excluded: too common in home directories.
    markers = [".git", "ATLAS.md", "pyproject.toml", "Cargo.toml"]
    # Check cwd and up to 2 parent levels
    check_dirs = [cwd]
    parent = os.path.dirname(cwd)
    for _ in range(2):
        if parent and parent != cwd:
            check_dirs.append(parent)
            parent = os.path.dirname(parent)
    for d in check_dirs:
        for m in markers:
            if os.path.exists(os.path.join(d, m)):
                return True
    return False


def _load_chains() -> dict:
    if CHAINS_FILE.exists():
        with open(CHAINS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"chains": {}}


def _load_principles() -> dict:
    if PRINCIPLES_FILE.exists():
        with open(PRINCIPLES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"principles": {}}


def _load_mem_index() -> tuple[np.ndarray, list[str]]:
    if INDEX_FILE.exists():
        data = np.load(INDEX_FILE, allow_pickle=True)
        return data["embeddings"], list(data["chain_ids"])
    return np.empty((0, EMB_DIM), dtype=np.float32), []


def _load_principle_index() -> tuple[np.ndarray, list[str], np.ndarray]:
    if PRINCIPLE_INDEX_FILE.exists():
        data = np.load(PRINCIPLE_INDEX_FILE, allow_pickle=True)
        weights = data.get("weights", np.ones(len(data["principle_ids"])))
        return data["embeddings"], list(data["principle_ids"]), weights
    return np.empty((0, EMB_DIM), dtype=np.float32), [], np.array([], dtype=np.float32)


def _parse_hook_input() -> str:
    """Extract user prompt text from UserPromptSubmit stdin JSON."""
    try:
        raw = sys.stdin.read().strip()
    except Exception:
        raw = ""
    if not raw:
        return ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return str(data.get("prompt") or data.get("text") or data.get("message") or raw)


def _format_block(
    idx: int,
    sim: float,
    n_mem: int,
    mem_chain_ids: list[str],
    prin_ids: list[str],
    chains_data: dict,
    principles_data: dict,
) -> str:
    if idx < n_mem:
        cid = mem_chain_ids[idx]
        chain = chains_data.get("chains", {}).get(cid, {})
        events = chain.get("events", [])
        if not events:
            return ""
        first_ts = events[0].get("timestamp", "?")[:10]
        count = chain.get("event_count", len(events))
        workaround = events[-1].get("workaround", "") or ""
        result = events[-1].get("result", "") or ""
        context = events[-1].get("context_snapshot", "") or ""
        # Quarantine unverified one-off guesses: a speculative chain is not
        # injected as knowledge until it has recurred enough to be credible
        # (frequency substitutes for verification).
        if result == "speculative" and count < 3:
            return ""
        trust = "未验证猜测" if result == "speculative" else "已验证"
        tags = chain.get("tags", [])
        tag_str = " ".join(f"[{t}]" for t in tags[:3])
        lines = [
            f"  历史近似 #{idx+1} [sim={sim:.2f}·{trust}·{first_ts}起{count}次] — 供参考，先判断是否适用 {tag_str}",
        ]
        if context:
            lines.append(f"    情形: {context[:90]}")
        if workaround:
            lines.append(f"    解法: {workaround[:90]}")
        return "\n".join(lines)

    pidx = idx - n_mem
    if pidx < len(prin_ids):
        pid = prin_ids[pidx]
        principle = principles_data.get("principles", {}).get(pid, {})
        title = principle.get("title", pid)
        statement = principle.get("statement", "")
        severity = principle.get("severity", "P2")
        lines = [
            f"  原则 #{idx+1} (sim={sim:.2f}) [{severity}]: {title}",
        ]
        if statement:
            lines.append(f"    {statement[:120]}")
        return "\n".join(lines)
    return ""



def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    prompt = _parse_hook_input()
    if not prompt or len(prompt.strip()) < 10:
        return

    embedder = PainEmbedder()
    query_vec = embedder.embed(prompt)

    mem_emb, mem_ids = _load_mem_index()
    prin_emb, prin_ids, prin_w = _load_principle_index()

    n_mem = mem_emb.shape[0] if mem_emb.size > 0 else 0
    n_prin = prin_emb.shape[0] if prin_emb.size > 0 else 0

    if n_mem == 0 and n_prin == 0:
        return

    parts = []
    if n_mem > 0:
        parts.append(mem_emb)
    if n_prin > 0:
        parts.append(prin_emb)
    all_emb = np.vstack(parts) if len(parts) > 1 else parts[0]

    raw_sims = np.dot(all_emb, query_vec)

    # Apply principle weights only in project context (reduces cross-session noise)
    adjusted_sims = raw_sims.copy()
    if _is_project_context():
        for i in range(len(adjusted_sims)):
            if i >= n_mem:
                w_idx = i - n_mem
                if w_idx < len(prin_w):
                    adjusted_sims[i] *= float(prin_w[w_idx])

    above = np.where(adjusted_sims > RETRIEVAL_THRESHOLD)[0]
    if len(above) == 0:
        return

    # Rank by raw cosine similarity (fair competition between memories and principles)
    top = above[np.argsort(raw_sims[above])[::-1][:MAX_RESULTS]]
    chains_data = _load_chains()
    principles_data = _load_principles()

    items = []
    for idx in top:
        block = _format_block(
            idx, raw_sims[idx], n_mem, mem_ids, prin_ids,
            chains_data, principles_data,
        )
        if block:
            items.append(block)

    if not items:
        return

    # Log activity
    matched = []
    for idx in top:
        if idx < n_mem:
            matched.append({"type": "memory", "id": mem_ids[idx], "sim": round(float(raw_sims[idx]), 4)})
        else:
            pidx = idx - n_mem
            if pidx < len(prin_ids):
                matched.append({"type": "principle", "id": prin_ids[pidx], "sim": round(float(raw_sims[idx]), 4)})
    log_activity("retriever", "inject", {
        "query": prompt[:120],
        "matched": matched,
    })

    lines = [
        "",
        "=" * 62,
        "  Pain Memory: 检测到与历史阻塞相似的上下文",
        "=" * 62,
        "",
    ]
    lines.extend(items)
    lines.extend(["", "=" * 62, ""])
    sys.stdout.write("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
