#!/usr/bin/env python3
"""
pattern_grower.py — Layer 2: 自动生长 Pattern Guard 规则

Layer 2 of the Pain Memory self-evolution system.
Checks memory chain clusters and automatically grows Pattern Guard rules
when similar blockage patterns reach sufficient density.

Usage:
    python pattern_grower.py

Output: JSON to stdout with summary of what was created/updated.
All status messages go to stderr.
"""

import json
import os
import sys
from collections import Counter
from datetime import datetime

import numpy as np


# ── Constants ──────────────────────────────────────────────────────────
CLUSTER_THRESHOLD = 0.82
DENSITY_THRESHOLD = 3

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAIN_MEMORY_DIR = os.path.dirname(SCRIPT_DIR)  # parent of layer2/
TOOLS_DIR = os.path.dirname(PAIN_MEMORY_DIR)  # parent of pain-memory/
MEMORY_DIR = os.path.join(PAIN_MEMORY_DIR, "memory")

# Import shared logger from layer1
sys.path.insert(0, os.path.join(PAIN_MEMORY_DIR, "layer1"))
from logger import log_activity  # noqa: E402
CHAINS_PATH = os.path.join(MEMORY_DIR, "chains.json")
INDEX_PATH = os.path.join(MEMORY_DIR, "index.npz")
PRINCIPLES_PATH = os.path.join(MEMORY_DIR, "principles.json")
PRINCIPLE_INDEX_PATH = os.path.join(MEMORY_DIR, "principle_index.npz")
RULES_PATH = os.path.join(TOOLS_DIR, "pattern-guard", "rules.json")

# 6 general engineering principles with keyword signatures for matching
PRINCIPLE_KEYWORDS = {
    "原则 #1: 边界合约": [
        "边界", "合约", "接口", "API", "cross", "boundary", "网络", "network",
        "WebFetch", "403", "timeout", "连接", "拒绝", "blocked", "access",
        "跨语言", "序列化", "TypeScript", "json.dump",
    ],
    "原则 #2: 沉默成功": [
        "沉默", "静默", "silent", "无报错", "pass", "continue", "空白",
        "空", "无异常", "catch", "吞", "静默吞",
    ],
    "原则 #3: 全局可变状态": [
        "状态", "state", "全局", "global", "singleton", "配置", "config",
        "覆盖", "污染", "跨项目", "冲突", "单例",
    ],
    "原则 #4: 闭合预测->测量->修正循环": [
        "预测", "estimate", "闭环", "时长", "TTS", "漂移", "偏差", "估算",
        "修正", "feedback", "fallback", "offset",
    ],
    "原则 #5: 生成容易，完整性难": [
        "完整性", "integrity", "regex", "替换", "生成", "模板", "sed",
        "字符串", "parser", "AST", "语法",
    ],
    "原则 #6: 你不验证的东西一定会出错": [
        "验证", "verify", "检查", "确认", "测试", "test", "校验", "审核",
        "ffprobe", "bitrate", "断言",
    ],
}


# ── Helpers ────────────────────────────────────────────────────────────

def eprint(*args, **kwargs):
    """Print to stderr."""
    print(*args, file=sys.stderr, **kwargs)


def load_json(path):
    """Load JSON file, return None if not found."""
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    """Save JSON file, creating parent directory if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def cosine_similarity_matrix(embeddings):
    """Compute pairwise cosine similarity matrix for an N x D array.

    Returns an N x N float32 matrix where result[i][j] = cosine_sim(i, j).
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10  # avoid division by zero on zero vectors
    normalized = embeddings / norms
    similarity = normalized @ normalized.T
    # Guard against NaN from degenerate input
    return np.nan_to_num(similarity, nan=0.0)


def find_connected_components(adjacency):
    """Find connected components in an undirected graph from a boolean adjacency matrix.

    Returns a list of lists, each inner list being the indices of one component.
    """
    n = adjacency.shape[0]
    visited = [False] * n
    components = []

    for i in range(n):
        if not visited[i]:
            component = []
            stack = [i]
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


def filter_non_subset_clusters(clusters):
    """Remove clusters that are strict subsets of larger clusters.

    Clusters are sorted by size descending; any cluster fully contained
    in a previously kept cluster is removed.
    """
    if not clusters:
        return []

    # Sort by size descending
    indexed = sorted(enumerate(clusters), key=lambda x: (len(x[1]), x[0]), reverse=True)

    kept = []
    kept_sets = []
    for _, cluster in indexed:
        cluster_set = set(cluster)
        is_subset = any(cluster_set.issubset(existing) for existing in kept_sets)
        if not is_subset:
            kept.append(cluster)
            kept_sets.append(cluster_set)

    return kept


def match_principle(pattern_type, tags):
    """Determine the most relevant engineering principle based on pattern_type and tags.

    Returns the principle name string. Falls back to principle #1 if no match.
    """
    texts = [pattern_type] + (tags or [])

    scores = {}
    for principle, keywords in PRINCIPLE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            kw_lower = kw.lower()
            for t in texts:
                if kw_lower in t.lower():
                    score += 1
        if score > 0:
            scores[principle] = score

    if scores:
        return max(scores, key=scores.get)

    return "原则 #1: 边界合约"


def generate_warning(cluster_chain_ids, chains_dict, pattern_type, common_tags, principle):
    """Generate a Chinese warning text that summarizes the blockage pattern."""
    total_events = 0
    severities = []
    workarounds = []
    summaries = []

    for cid in cluster_chain_ids:
        chain = chains_dict.get(cid, {})
        severities.append(chain.get("severity", "P3"))
        total_events += chain.get("event_count", 1)
        for event in chain.get("events", []):
            summary = (event.get("summary") or "").strip()
            workaround = (event.get("workaround") or "").strip()
            if summary:
                summaries.append(summary)
            if workaround:
                workarounds.append(workaround)

    count = len(cluster_chain_ids)
    tag_str = ", ".join(common_tags[:5]) if common_tags else pattern_type

    warning_parts = [
        f"⚠️ 自动检测到的模式 [{pattern_type}]:",
        f"在 {count} 条记忆链（共 {total_events} 次事件）中反复出现",
        f"以 '{tag_str}' 为特征的阻塞模式。",
    ]

    if workarounds:
        wc = Counter(w for w in workarounds if w)
        if wc:
            top_workaround = wc.most_common(1)[0][0]
            warning_parts.append(f"  常见解决: {top_workaround}")

    warning_parts.append(
        "  建议在操作前触发本规则，"
        "确认边界条件是否满足，"
        "并在操作后验证结果是否符合预期。"
    )

    return "".join(warning_parts)


def get_next_rule_number(existing_rules):
    """Find the maximum existing P-number across all rules and increment."""
    max_num = 0
    for rule in existing_rules:
        rid = rule.get("id", "")
        if rid.startswith("P"):
            # Handle both "P1-BOUNDARY" and "P1-AUTO"
            num_str = rid[1:].split("-")[0]
            try:
                num = int(num_str)
                max_num = max(max_num, num)
            except ValueError:
                pass
    return max_num + 1


def get_next_principle_id(principles_dict):
    """Find the maximum principle number and increment."""
    max_num = 0
    for pid in principles_dict.get("principles", {}).keys():
        try:
            num = int(pid.replace("principle_", ""))
            max_num = max(max_num, num)
        except ValueError:
            pass
    return max_num + 1


def is_duplicate_rule(new_source_chains, existing_rules):
    """Check if source_chains overlap > 50% with any existing rule.

    Only checks rules that have a 'source_chains' field.
    """
    new_set = set(new_source_chains)
    if not new_set:
        return False

    for rule in existing_rules:
        existing_source = set(rule.get("source_chains", []))
        if not existing_source:
            continue  # old rules don't have source_chains; skip
        overlap = len(new_set & existing_source)
        smaller = min(len(new_set), len(existing_source))
        if smaller > 0 and overlap / smaller > 0.5:
            return True

    return False


# ── Main ───────────────────────────────────────────────────────────────

def main():
    # ── 1. Load chains ────────────────────────────────────────────────
    chains_data_obj = load_json(CHAINS_PATH)
    if chains_data_obj is None:
        eprint(f"[PatternGrower] No chains.json found at {CHAINS_PATH}")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": "No chains.json found",
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    chains_dict = chains_data_obj.get("chains", {})
    chain_count = len(chains_dict)
    eprint(f"[PatternGrower] Loaded {chain_count} chains from chains.json")

    if chain_count < DENSITY_THRESHOLD:
        msg = f"Insufficient chains ({chain_count} < {DENSITY_THRESHOLD})"
        eprint(f"[PatternGrower] {msg}")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": msg,
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    # ── 2. Load index.npz ────────────────────────────────────────────
    if not os.path.isfile(INDEX_PATH):
        eprint(f"[PatternGrower] No index.npz found at {INDEX_PATH}")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": "No index.npz found",
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    index_data = np.load(INDEX_PATH, allow_pickle=True)
    embeddings = index_data["embeddings"]
    raw_chain_ids = index_data["chain_ids"]

    # Convert chain_ids to list of strings (npz stores as bytes or object)
    chain_ids_list = raw_chain_ids.tolist()
    if chain_ids_list and isinstance(chain_ids_list[0], bytes):
        chain_ids_list = [s.decode("utf-8") for s in chain_ids_list]

    eprint(f"[PatternGrower] Loaded {embeddings.shape[0]} embeddings from index.npz")

    # ── 3. Align embeddings with chains.json ─────────────────────────
    aligned_chain_ids = []
    aligned_embeddings_list = []
    for i, cid in enumerate(chain_ids_list):
        if cid in chains_dict:
            aligned_chain_ids.append(cid)
            aligned_embeddings_list.append(embeddings[i])
        else:
            eprint(f"[PatternGrower]  Warning: chain '{cid}' in index but not in chains.json")

    if not aligned_embeddings_list:
        eprint("[PatternGrower] No aligned chains found")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": "No aligned chains found",
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    aligned_embeddings = np.array(aligned_embeddings_list, dtype=np.float32)
    n_aligned = len(aligned_chain_ids)

    if n_aligned < DENSITY_THRESHOLD:
        msg = f"Insufficient aligned chains ({n_aligned} < {DENSITY_THRESHOLD})"
        eprint(f"[PatternGrower] {msg}")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": msg,
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    # ── 4. Compute pairwise cosine similarity ─────────────────────────
    sim_matrix = cosine_similarity_matrix(aligned_embeddings)
    eprint(f"[PatternGrower] Computed {n_aligned}x{n_aligned} similarity matrix")

    # ── 5. Find dense clusters ────────────────────────────────────────
    adjacency = sim_matrix > CLUSTER_THRESHOLD
    raw_components = find_connected_components(adjacency)
    eprint(f"[PatternGrower] Found {len(raw_components)} connected components")

    dense_components = [c for c in raw_components if len(c) >= DENSITY_THRESHOLD]
    dense_components = filter_non_subset_clusters(dense_components)
    eprint(
        f"[PatternGrower] Found {len(dense_components)} dense unique clusters "
        f"(>= {DENSITY_THRESHOLD} members)"
    )

    if not dense_components:
        eprint(f"[PatternGrower] No dense clusters found (need >= {DENSITY_THRESHOLD} members)")
        summary = {
            "new_rules": [],
            "new_principles": [],
            "clusters_found": 0,
            "rules_generated": 0,
            "principles_generated": 0,
            "message": f"No dense clusters found (need >= {DENSITY_THRESHOLD} members)",
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    # ── 6. Load existing rules and principles ─────────────────────────
    rules_data = load_json(RULES_PATH)
    if rules_data is None:
        eprint("[PatternGrower] No existing rules.json found -- creating new")
        rules_data = {
            "_doc": "Auto-generated rules from Pain Memory Layer 2 (Pattern Grower)",
            "_version": "1.0",
            "_updated": datetime.now().strftime("%Y-%m-%d"),
            "rules": [],
        }

    existing_rules = rules_data.get("rules", [])

    principles_data = load_json(PRINCIPLES_PATH)
    if principles_data is None:
        principles_data = {"principles": {}}
        eprint("[PatternGrower] No existing principles.json found -- creating new")

    # ── 7. Initialize embedder ─────────────────────────────────────────
    embedder = None
    try:
        sys.path.insert(0, PAIN_MEMORY_DIR)
        from layer1.embedder import PainEmbedder  # noqa: E402
        embedder = PainEmbedder()
        eprint("[PatternGrower] Initialized PainEmbedder")
    except Exception as e:
        eprint(f"[PatternGrower]  Warning: Could not initialize PainEmbedder: {e}")
        eprint("[PatternGrower]  Will skip embedding new rules into principle index")

    # ── 8. Process each dense cluster ─────────────────────────────────
    new_rules = []
    new_principles = []
    now_str = datetime.now().strftime("%Y-%m-%d")

    for cluster_indices in dense_components:
        # Resolve chain IDs for this cluster
        cluster_chain_ids = [aligned_chain_ids[i] for i in cluster_indices]

        # a. Check for duplicates against existing rules
        if is_duplicate_rule(cluster_chain_ids, existing_rules):
            eprint(f"[PatternGrower]  Skipping duplicate cluster: {cluster_chain_ids}")
            continue

        # b. Extract common tags (tags appearing in > 50% of chains)
        tag_counter = Counter()
        for cid in cluster_chain_ids:
            tags = chains_dict.get(cid, {}).get("tags", [])
            tag_counter.update(tags)
        majority = len(cluster_chain_ids) / 2.0
        common_tags = [
            tag for tag, count in tag_counter.most_common()
            if count >= majority
        ]

        # c. Extract most frequent pattern_type
        pattern_types = [
            chains_dict.get(cid, {}).get("pattern_type", "unknown")
            for cid in cluster_chain_ids
        ]
        common_pattern_type = Counter(pattern_types).most_common(1)[0][0]

        # d. Determine severity
        severities = [
            chains_dict.get(cid, {}).get("severity", "P3")
            for cid in cluster_chain_ids
        ]
        has_high_severity = any(s in ("P0", "P1") for s in severities)
        rule_severity = "P1" if has_high_severity else "P2"

        # e. Match to engineering principle
        principle = match_principle(common_pattern_type, common_tags)

        # f. Extract source files (skip "N/A")
        source_files = []
        for cid in cluster_chain_ids:
            sf = chains_dict.get(cid, {}).get("source_file", "N/A")
            if sf and sf != "N/A":
                source_files.append(sf)
        source_file_counter = Counter(source_files)

        # g. Generate rule ID
        next_num = get_next_rule_number(existing_rules)
        # Also consider already-generated rules in this batch
        batch_nums = []
        for rid in new_rules:
            try:
                batch_nums.append(int(rid[1:].split("-")[0]))
            except (ValueError, IndexError):
                pass
        if batch_nums:
            next_num = max(next_num, max(batch_nums) + 1)

        rule_id = f"P{next_num}-AUTO"

        # h. Generate warning text
        warning_text = generate_warning(
            cluster_chain_ids,
            chains_dict,
            common_pattern_type,
            common_tags,
            principle,
        )

        # i. Compute confidence = average pairwise similarity in cluster
        pairwise_sims = []
        for i in range(len(cluster_indices)):
            for j in range(i + 1, len(cluster_indices)):
                pairwise_sims.append(
                    float(sim_matrix[cluster_indices[i], cluster_indices[j]])
                )
        confidence = (
            round(sum(pairwise_sims) / len(pairwise_sims), 4)
            if pairwise_sims
            else 0.0
        )

        # j. Build the new rule
        files_mentioned = [
            [f] for f, _ in source_file_counter.most_common(5)
        ]
        new_rule = {
            "id": rule_id,
            "principle": principle,
            "severity": rule_severity,
            "triggers": {
                "files_mentioned": files_mentioned,
                "task_keywords": common_tags[:8],
                "require_all": False,
            },
            "warning": warning_text,
            "source_chains": cluster_chain_ids,
            "auto_generated": True,
            "confidence": confidence,
        }
        existing_rules.append(new_rule)
        new_rules.append(rule_id)

        eprint(
            f"[PatternGrower]  Generated rule {rule_id} "
            f"from cluster: {cluster_chain_ids} "
            f"(confidence={confidence}, severity={rule_severity})"
        )

        # k. Embed warning text -> add to principle_index.npz + principles.json
        if embedder is not None:
            try:
                next_pid = get_next_principle_id(principles_data)
                principle_id = f"principle_{next_pid:03d}"

                principle_vector_raw = embedder.embed(warning_text)
                principle_vector = np.array(
                    principle_vector_raw, dtype=np.float32
                ).reshape(1, -1)

                # Load existing principle index or create empty
                if os.path.isfile(PRINCIPLE_INDEX_PATH):
                    pidx_data = np.load(PRINCIPLE_INDEX_PATH)
                    existing_p_embeddings = pidx_data["embeddings"]
                    existing_p_ids_raw = pidx_data["principle_ids"].tolist()
                    existing_p_weights = pidx_data["weights"].tolist()

                    if existing_p_ids_raw and isinstance(existing_p_ids_raw[0], bytes):
                        existing_p_ids = [s.decode("utf-8") for s in existing_p_ids_raw]
                    else:
                        existing_p_ids = list(existing_p_ids_raw)
                else:
                    existing_p_embeddings = np.empty((0, embedder.dim), dtype=np.float32)
                    existing_p_ids = []
                    existing_p_weights = []

                # Append new principle vector
                all_p_embeddings = np.vstack(
                    [existing_p_embeddings, principle_vector]
                )
                all_p_ids = existing_p_ids + [principle_id]
                all_p_weights = existing_p_weights + [2.0]

                np.savez(
                    PRINCIPLE_INDEX_PATH,
                    embeddings=all_p_embeddings,
                    principle_ids=np.array(all_p_ids, dtype=object),
                    weights=np.array(all_p_weights, dtype=np.float32),
                )

                embedding_idx = existing_p_embeddings.shape[0]

                # Add to principles.json
                principles_data["principles"][principle_id] = {
                    "id": principle_id,
                    "title": f"自生长规则: {common_pattern_type}",
                    "statement": warning_text,
                    "source_chains": cluster_chain_ids,
                    "source_rules": [rule_id],
                    "embedding_idx": embedding_idx,
                    "created": now_str,
                    "updated": now_str,
                    "severity": rule_severity,
                }
                new_principles.append(principle_id)
                eprint(
                    f"[PatternGrower]  Added principle {principle_id} "
                    f"to principle_index.npz + principles.json"
                )

            except Exception as e:
                eprint(
                    f"[PatternGrower]  Warning: Failed to embed rule {rule_id}: {e}"
                )
        else:
            eprint(
                f"[PatternGrower]  Skipping embedding for {rule_id} "
                f"(no embedder available)"
            )

    # ── 9. Save all modified files ────────────────────────────────────
    if new_rules:
        rules_data["rules"] = existing_rules
        rules_data["_updated"] = now_str
        save_json(RULES_PATH, rules_data)
        eprint(
            f"[PatternGrower] Saved {len(existing_rules)} rules "
            f"(added {len(new_rules)} new) to {RULES_PATH}"
        )

        log_activity("grower", "new_rules", {
            "rule_ids": new_rules,
            "principle_ids": new_principles,
            "cluster_count": len(dense_components),
        })

        if new_principles:
            save_json(PRINCIPLES_PATH, principles_data)
            eprint(
                f"[PatternGrower] Saved {len(principles_data['principles'])} principles "
                f"(added {len(new_principles)} new) to {PRINCIPLES_PATH}"
            )

    # ── 10. Output summary JSON to stdout ─────────────────────────────
    if new_rules:
        message = (
            f"Generated {len(new_rules)} new Pattern Guard rule(s), "
            f"{len(new_principles)} new principle(s) "
            f"from {len(dense_components)} cluster(s)"
        )
    else:
        message = "No new patterns found"

    summary = {
        "new_rules": new_rules,
        "new_principles": new_principles,
        "clusters_found": len(dense_components),
        "rules_generated": len(new_rules),
        "principles_generated": len(new_principles),
        "message": message,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
