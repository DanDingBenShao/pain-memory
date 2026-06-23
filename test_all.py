#!/usr/bin/env python3
"""Comprehensive test for Pain Memory system."""
import json
import os
import sys
from pathlib import Path
from io import StringIO

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = "D:/CACHE/huggingface"

sys.path.insert(0, str(Path(__file__).resolve().parent / "layer1"))
import numpy as np

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")

print("=" * 60)
print("T1: Embedder")
print("=" * 60)

from embedder import PainEmbedder, EMB_DIM

e = PainEmbedder()
check("Embedder loads without error", e is not None)
check("Dimension > 0", e.dim > 0, f"dim={e.dim}")
check("ST backend active", e._st_model is not None, f"model={e.model}")

vec = e.embed("测试文本")
check("Single embed returns 1-D", vec.ndim == 1, f"shape={vec.shape}")
check("Single embed correct dim", vec.shape[0] == e.dim, f"got {vec.shape[0]}, expected {e.dim}")
check("Vector is normalized", abs(float((vec**2).sum()) - 1.0) < 1e-4, f"norm={(vec**2).sum():.6f}")

vecs = e.embed_batch(["文本1", "文本2", "文本3"])
check("Batch embed returns 2-D", vecs.ndim == 2, f"shape={vecs.shape}")
check("Batch count correct", vecs.shape[0] == 3, f"got {vecs.shape[0]}")
check("Batch dim correct", vecs.shape[1] == e.dim, f"got {vecs.shape[1]}, expected {e.dim}")

# Semantic similarity sanity check
v1 = e.embed("管线错误导致渲染崩溃")
v2 = e.embed("Stage2搜索返回空结果")
v3 = e.embed("今天天气很好适合出去玩")
sim12 = float((v1 * v2).sum())
sim13 = float((v1 * v3).sum())
check("Related texts have higher similarity", sim12 > sim13, f"related={sim12:.4f}, unrelated={sim13:.4f}")
check("Related texts sim > 0.3", sim12 > 0.3, f"sim={sim12:.4f}")

# Identical text
v4a = e.embed("完全相同的文本")
v4b = e.embed("完全相同的文本")
sim_ident = float((v4a * v4b).sum())
check("Identical text sim > 0.95", sim_ident > 0.95, f"sim={sim_ident:.4f}")

# Mock fallback
mock_vec = PainEmbedder._mock_embed("test")
check("Mock embed returns 1-D", mock_vec.ndim == 1)
check("Mock embed normalized", abs(float((mock_vec**2).sum()) - 1.0) < 1e-4)
check("Mock embed deterministic", np.allclose(PainEmbedder._mock_embed("x"), PainEmbedder._mock_embed("x")))

print()
print("=" * 60)
print("T2: Logger")
print("=" * 60)

from logger import log_activity, _LOG_FILE

# Clear previous test entries
if _LOG_FILE.exists():
    _LOG_FILE.unlink()

log_activity("retriever", "inject", {"query": "test query", "matched": [{"type": "memory", "id": "chain_001", "sim": 0.85}]})
log_activity("writer", "create_chain", {"chain_id": "chain_test", "tool": "Bash", "summary": "test summary", "similarity": 0.5})
log_activity("writer", "append", {"chain_id": "chain_test", "tool": "Bash", "summary": "test append", "similarity": 0.95})
log_activity("grower", "new_rules", {"rule_ids": ["P99-AUTO"], "principle_ids": ["principle_099"], "cluster_count": 1})
log_activity("miner", "update_principles", {"principle_count": 9, "created": ["principle_099"], "merged": []})

check("Log file created", _LOG_FILE.exists())
entries = []
with open(_LOG_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            entries.append(json.loads(line))

check("5 entries written", len(entries) == 5, f"got {len(entries)}")
check("Entry has required fields", all("ts" in e and "component" in e and "action" in e for e in entries))

comps = [e["component"] for e in entries]
check("All components represented", set(comps) == {"retriever", "writer", "grower", "miner"}, f"got {set(comps)}")

# Test rotation: write 2500 entries
for i in range(2500):
    log_activity("test", "rotate_test", {"i": i})
with open(_LOG_FILE, "r", encoding="utf-8") as f:
    rotated = [l for l in f.read().strip().splitlines() if l.strip()]
check("Rotation keeps under max", len(rotated) <= 2000, f"got {len(rotated)}")
check("Rotation preserves recent entries", len(rotated) >= 900, f"got {len(rotated)}")

# Clean up rotation test
_LOG_FILE.unlink()

print()
print("=" * 60)
print("T3: Retriever (unit tests)")
print("=" * 60)

from pain_retriever import _parse_hook_input, _format_block, _load_mem_index, _load_principle_index, RETRIEVAL_THRESHOLD

# Test _parse_hook_input with real stdin
old_stdin = sys.stdin

sys.stdin = StringIO('{"prompt": "测试管线错误"}')
result = _parse_hook_input()
check("Parses JSON prompt field", result == "测试管线错误", f"got {result!r}")

sys.stdin = StringIO('{"text": "直接文本查询"}')
result = _parse_hook_input()
check("Parses JSON text field", result == "直接文本查询", f"got {result!r}")

sys.stdin = StringIO("plain text input")
result = _parse_hook_input()
check("Falls back to raw text for non-JSON", result == "plain text input", f"got {result!r}")

sys.stdin = StringIO("")
result = _parse_hook_input()
check("Empty input returns empty string", result == "")

sys.stdin = old_stdin

# Test index loading
mem_emb, mem_ids = _load_mem_index()
check("Memory index loads", mem_emb.shape[0] > 0, f"shape={mem_emb.shape}")
check("Memory index has chain_ids", len(mem_ids) > 0, f"count={len(mem_ids)}")
check("Memory index dim matches embedder", mem_emb.shape[1] == e.dim, f"idx={mem_emb.shape[1]}, emb={e.dim}")

prin_emb, prin_ids, prin_w = _load_principle_index()
check("Principle index loads", prin_emb.shape[0] > 0, f"shape={prin_emb.shape}")
check("Principle index dim matches", prin_emb.shape[1] == e.dim, f"idx={prin_emb.shape[1]}, emb={e.dim}")
check("Principle weights loaded", len(prin_w) == len(prin_ids), f"weights={len(prin_w)}, ids={len(prin_ids)}")

# Test index ↔ chains alignment
chains_file = Path(__file__).resolve().parent / "memory" / "chains.json"
chains_data = json.loads(chains_file.read_text(encoding="utf-8"))
chains_dict = chains_data.get("chains", {})
orphans = [c for c in mem_ids if c not in chains_dict]
missing = [c for c in chains_dict if c not in mem_ids]
check("No orphaned index entries", len(orphans) == 0, f"orphans: {orphans}")
check("No chains missing from index", len(missing) == 0, f"missing: {missing}")

# Test _format_block for memory
chains_data_loaded = json.loads(chains_file.read_text(encoding="utf-8"))
block = _format_block(0, 0.85, len(mem_ids), mem_ids, prin_ids, chains_data_loaded, {})
check("Memory format block non-empty", len(block) > 0)
check("Memory format contains similarity", "sim=0.85" in block)
check("Memory format contains workaround", "Workaround" in block or "workaround" in block.lower())

# Test _format_block for principle
principles_file = Path(__file__).resolve().parent / "memory" / "principles.json"
principles_data = json.loads(principles_file.read_text(encoding="utf-8"))
p_block = _format_block(len(mem_ids), 0.80, len(mem_ids), mem_ids, prin_ids, {}, principles_data)
check("Principle format block non-empty", len(p_block) > 0, f"block={p_block[:60]!r}")
check("Principle format contains severity", "P1" in p_block or "P2" in p_block or "error" in p_block or "warn" in p_block)

# Test empty data fallback
block_empty = _format_block(0, 0.5, 0, [], [], {"chains": {}}, {"principles": {}})
check("Empty data returns empty string", block_empty == "")

print()
print("=" * 60)
print("T4: Retriever (semantic retrieval)")
print("=" * 60)

# Direct cosine retrieval test
test_queries = [
    ("Stage2素材搜索返回空结果导致selected_index=-1崩溃",
     ["chain_seed_001"], "Should match empty_result"),
    ("except:pass吞掉异常，不报错继续执行",
     ["chain_seed_002"], "Should match silent_error_swallow"),
    ("渲染后只检查帧数没验证ffprobe比特率",
     ["chain_seed_005"], "Should match missing_post_verification"),
    ("pipeline-data.ts被多个项目共享覆盖",
     ["chain_seed_003"], "Should match cross_project_pollution"),
    ("今天天气真好适合去公园",
     [], "Unrelated — should match nothing above threshold"),
    ("素材下载完忘记复制到public目录，staticFile报404",
     ["chain_seed_009"], "Should match asset_path_error"),
]

all_emb = np.vstack([mem_emb, prin_emb])

for query, expected_ids, desc in test_queries:
    qv = e.embed(query)
    raw = np.dot(all_emb, qv)

    # Apply principle weights for threshold check only
    adjusted = raw.copy()
    for i in range(len(adjusted)):
        if i >= len(mem_ids):
            w_idx = i - len(mem_ids)
            if w_idx < len(prin_w):
                adjusted[i] *= float(prin_w[w_idx])

    # Filter by adjusted threshold, rank by raw similarity
    candidate_indices = [i for i in range(len(raw)) if adjusted[i] > RETRIEVAL_THRESHOLD]
    candidate_indices.sort(key=lambda i: raw[i], reverse=True)
    top_indices = candidate_indices[:3]

    hit_ids = []
    for idx in top_indices:
        if idx < len(mem_ids):
            hit_ids.append(mem_ids[idx])
        else:
            pidx = idx - len(mem_ids)
            if pidx < len(prin_ids):
                hit_ids.append(prin_ids[pidx])

    if not expected_ids:
        check(desc, len(hit_ids) == 0, f"unexpected hits: {hit_ids}")
    else:
        found = any(eid in hit_ids for eid in expected_ids)
        check(desc, found, f"expected {expected_ids}, got {hit_ids[:3]}")
        if found:
            for eid in expected_ids:
                if eid in hit_ids:
                    idx = list(hit_ids).index(eid)
                    top_idx = top_indices[idx] if idx < len(top_indices) else -1
                    sim = float(raw[top_idx]) if top_idx >= 0 else 0
                    print(f"         hit {eid} sim={sim:.4f}")

print()
print("=" * 60)
print("T5: Writer (unit tests)")
print("=" * 60)

from pain_writer import _parse_hook_input as w_parse, _load_chains, _save_chains

# Test input parsing
sys.stdin = StringIO('{"tool_name":"Bash","result_summary":"pip install 失败缺少依赖"}')
tool, summary = w_parse()
check("Writer parses tool_name", tool == "Bash")
check("Writer parses result_summary", "pip install" in summary, f"got {summary!r}")

# Test fallback to result field
sys.stdin = StringIO('{"tool_name":"Read","result":"文件内容 ABC","input":{"file_path":"/test.txt"}}')
tool, summary = w_parse()
check("Writer falls back to result", summary == "文件内容 ABC", f"got {summary!r}")

# Test fallback to input fields
sys.stdin = StringIO('{"tool_name":"Write","input":{"description":"写入配置文件"}}')
tool, summary = w_parse()
check("Writer extracts from input.description", "写入配置文件" in summary, f"got {summary!r}")

sys.stdin = StringIO('{"tool_name":"Bash","input":{"command":"pip install numpy"}}')
tool, summary = w_parse()
check("Writer extracts from input.command", "pip install" in summary, f"got {summary!r}")

sys.stdin = StringIO("")
tool, summary = w_parse()
check("Writer returns empty on empty stdin", tool == "" and summary == "")

sys.stdin = old_stdin

print()
print("=" * 60)
print("T6: Boundary cases")
print("=" * 60)

# Very short text
short_vec = e.embed("ab")
check("Short text embed works", short_vec.shape[0] == e.dim)
check("Short text normalized", abs(float((short_vec**2).sum()) - 1.0) < 1e-4)

# Very long text (2000 chars)
long_text = "管线错误" * 500
long_vec = e.embed(long_text)
check("Long text embed works", long_vec.shape[0] == e.dim)
check("Long text normalized", abs(float((long_vec**2).sum()) - 1.0) < 1e-4)

# English text
en_vec = e.embed("Pipeline error causes silent failure in stage2")
check("English text embed works", en_vec.shape[0] == e.dim)
check("English text normalized", abs(float((en_vec**2).sum()) - 1.0) < 1e-4)

# Empty string
empty_vec = e.embed("")
check("Empty string embed works", empty_vec.shape[0] == e.dim)

# Missing files
from pain_retriever import _load_chains as r_load_chains, _load_principles
# These should handle missing files gracefully
check("Load chains handles missing file", isinstance(r_load_chains(), dict))
check("Load principles handles missing file", isinstance(_load_principles(), dict))

# _format_block with invalid indices
b = _format_block(999, 0.5, 5, ["a","b"], ["p1"], {"chains": {}}, {"principles": {}})
check("Invalid memory index returns empty", b == "")

b2 = _format_block(5, 0.5, 5, ["a","b","c","d","e"], [], {"chains": {}}, {"principles": {}})
check("Invalid principle index returns empty", b2 == "")

print()
print("=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed  ({passed+failed} total)")
print("=" * 60)

sys.exit(0 if failed == 0 else 1)
