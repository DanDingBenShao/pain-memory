#!/usr/bin/env python3
"""Level-1 replay benchmark: replay the original pain-memory store's REAL
memories through the new engine and measure retrieval quality.

Method
------
- Memory pool: the 11 real chains from ~/.claude/tools/pain-memory
  (10 hand-verified seeds + 1 LLM-judge-written), loaded read-only.
- Positive queries: per chain, V1 = the original failure summary (upper
  bound: identical text), V2/V3 = hand-written paraphrases (semantic
  generalization: same failure, different wording).
- Negative queries: 20 items in three grades —
  hard negatives (same domain, different pain: ffprobe/TTS/Playwright/npm
  appear in the text but the actual pain differs), easy negatives
  (unrelated topics), and benign outputs containing error-ish words.
- Backends compared: BGE (bge-base-zh-v1.5, offline) vs zero-dep ngram.
- Sweep: report hit rate (top-1 == target AND sim >= threshold) and false
  positive rate per threshold.

Usage:  python benchmark/replay.py
Requires HF_HOME pointing at the local cache for BGE.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from painmemory.embedder import (  # noqa: E402
    NgramEmbedder,
    OllamaProvider,
    SentenceTransformerProvider,
)
from painmemory.store import MemoryStore  # noqa: E402

OLD_CHAINS = "C:/Users/16535/.claude/tools/pain-memory/memory/chains.json"

# --------------------------------------------------------------------------
# Hand-written paraphrase queries: {chain_id: [paraphrases...]}
# V1 (exact summary) is taken from the chain itself at runtime.
# --------------------------------------------------------------------------
PARAPHRASES: dict[str, list[str]] = {
    "chain_seed_001": [
        "搜索接口没有找到任何素材，程序没有抛错继续往下走，后面用索引访问直接崩了",
        "search API 返回空列表时缺少非空检查，-1 下标传到渲染阶段引发异常",
    ],
    "chain_seed_002": [
        "代码里到处是 try except pass，接口调用失败被静默吞掉，程序拿着 None 继续跑，最后在很远的地方炸了",
        "异常被静默吞噬导致错误状态扩散，debug 时找不到最初的出错点",
    ],
    "chain_seed_003": [
        "两个视频项目同时渲染，共享的 pipeline-data 文件互相覆盖，素材数量读错了",
        "并发任务写同一个状态文件导致数据互相污染，需要按项目隔离存储",
    ],
    "chain_seed_004": [
        "Python 的数字键经过 JSON 序列化变成字符串，TypeScript 那边用数字下标取值拿到 undefined",
        "跨语言 JSON 传输后对象 key 类型从 int 变 string，TS 代码静默取不到值",
    ],
    "chain_seed_005": [
        "渲染出来的 MP4 文件大小正常帧数也对，但比特率异常低画面糊成一团，缺少输出后的验证",
        "视频渲染完成没有用 ffprobe 检查比特率和编码，损坏的文件被当成成功交付",
    ],
    "chain_seed_006": [
        "配音音频实际 45 秒但画面只有 30 秒，结尾黑屏，时间戳和字幕对不上",
        "TTS 音频长度和画面节拍不一致，切换点提前或滞后，需要实测时长校准",
    ],
    "chain_seed_007": [
        "配置的素材源拼写错了没有任何报错，请求全部返回空，缺一个 fallback 兜底",
        "路由字段无效值被静默接受，没有枚举校验也没有降级逻辑，素材全部丢失",
    ],
    "chain_seed_008": [
        "WebFetch 抓取搜索引擎返回 403 Forbidden 被反爬挡了，得换浏览器 UA 或者换工具",
        "爬取 cn.bing.com 拒绝访问 403，非浏览器 User-Agent 被屏蔽，改用 headless 浏览器",
    ],
    "chain_seed_009": [
        "素材下载到了临时目录但没拷进 public，渲染时 staticFile 找不到文件报 404",
        "下载的图片不在 public 目录导致 Remotion 引用不到资源，渲染阶段报错",
    ],
    "chain_seed_010": [
        "35 个场景一起渲染，其中一个缺图导致全部重跑，没有失败隔离和断点续渲",
        "批处理一个失败全部重来代价太大，应该按场景隔离只重渲失败的部分",
    ],
    "chain_021": [
        "命令执行超时失败，shell 的工作目录被重置回 home，cd 到项目目录的路径无效",
        "cd 到 D 盘项目目录失败后 cwd 被重置，后续命令全在错误目录执行",
    ],
}

HARD_NEGATIVES = [
    "怎么用 ffprobe 查看视频的分辨率和帧率",                                # ffprobe, but inspecting not verifying
    "TTS 生成的语音很机械，声音质量不好怎么改进",                            # TTS, quality not timing
    "Playwright 怎么设置 headless 模式并截屏",                              # browser, but how-to not 403
    "npm install 太慢了，怎么换国内镜像源",                                 # npm, slow not cache corruption
    "Remotion 里怎么做镜头推拉的转场动画",                                  # Remotion, feature question
    "Python 字典怎么按 value 排序",                                        # dict, unrelated
    "JSON 序列化时怎么保留值为 None 的字段",                                # JSON, unrelated
    "TypeScript 的 Partial 和 Required 类型怎么用",                        # TS, unrelated
    "怎么在 Bash 里统计一个文件的行数并去重",                               # Bash, unrelated
]

EASY_NEGATIVES = [
    "今天天气不错适合跑步",
    "红烧肉怎么做才软烂入味",
    "帮我写一首关于秋天的短诗",
    "基金定投和买股票哪个更适合新手",
    "周杰伦演唱会门票在哪里买",
    "All tests passed, 42 passed in 3.2s",
    "The pod is running normally in Kubernetes, all health checks green",
    "会议纪要已经整理好发到群里了",
]

BENIGN_ERROR_WORDS = [
    "ffprobe -v error -show_streams output.mp4   # 正常执行, 输出了流信息",
    "grep -c ERROR audit.log  → 0",                                       # counting errors, found none
    "npm WARN deprecated request@2.88.2: request has been discontinued",  # warning, not failure
    "Build finished in 12.4s with 0 errors and 3 warnings",
]


def load_memory_pool() -> dict[str, dict]:
    data = json.loads(Path(OLD_CHAINS).read_text(encoding="utf-8"))
    return data["chains"]


def build_queries(pool: dict[str, dict]) -> list[tuple[str | None, str, str]]:
    """(target_id_or_None_for_negative, grade, query)."""
    queries: list[tuple[str | None, str, str]] = []
    for cid, chain in pool.items():
        summary = (chain["events"][-1].get("summary") or "").strip()
        if summary:
            queries.append((cid, "V1-exact", summary))
        for i, p in enumerate(PARAPHRASES.get(cid, []), start=1):
            queries.append((cid, f"V{i+1}-paraphrase", p))
    for q in HARD_NEGATIVES:
        queries.append((None, "N-hard", q))
    for q in EASY_NEGATIVES:
        queries.append((None, "N-easy", q))
    for q in BENIGN_ERROR_WORDS:
        queries.append((None, "N-benign", q))
    return queries


def embed_pool_texts(pool: dict[str, dict], embedder) -> tuple[dict[str, list[str]], dict[str, object]]:
    """chain_id -> embedding text (tags + summary + why + workaround), and vectors."""
    texts: dict[str, str] = {}
    for cid, chain in pool.items():
        ev = chain["events"][-1]
        texts[cid] = " ".join([
            " ".join(chain.get("tags", [])),
            ev.get("summary", ""),
            ev.get("context_snapshot", ""),
            ev.get("workaround", ""),
        ])[:1000]
    vecs = {cid: embedder.embed(t) for cid, t in texts.items()}
    return texts, vecs


def run_backend(name: str, embedder, pool, queries) -> dict:
    texts, pool_vecs = embed_pool_texts(pool, embedder)
    ids = list(pool.keys())
    mat = np_stack([pool_vecs[c] for c in ids])

    rows = []
    for target, grade, query in queries:
        qv = embedder.embed(query)
        sims = mat @ qv
        order = np_argsort(sims)[::-1]
        top1 = ids[int(order[0])]
        top1_sim = float(sims[order[0]])
        rank = None
        if target:
            r = int((order == ids.index(target)).nonzero()[0][0]) + 1 if ids.index(target) not in order[: len(ids)] else int(list(order).index(ids.index(target))) + 1
            rank = r
        rows.append({
            "target": target, "grade": grade, "query": query[:40],
            "top1": top1, "top1_sim": top1_sim, "target_rank": rank,
        })
    return {"backend": name, "rows": rows}


def np_stack(vs):
    import numpy as np

    return np.array(vs, dtype=np.float32)


def np_argsort(a):
    import numpy as np

    return np.argsort(a)


def sweep(rows, thresholds) -> list[dict]:
    pos = [r for r in rows if r["target"]]
    neg = [r for r in rows if not r["target"]]
    out = []
    for th in thresholds:
        hits_v1 = sum(1 for r in pos if r["grade"] == "V1-exact" and r["top1"] == r["target"] and r["top1_sim"] >= th)
        hits_v2 = sum(1 for r in pos if r["grade"] != "V1-exact" and r["top1"] == r["target"] and r["top1_sim"] >= th)
        n_v1 = sum(1 for r in pos if r["grade"] == "V1-exact")
        n_v2 = len(pos) - n_v1
        fp = sum(1 for r in neg if r["top1_sim"] >= th)
        out.append({
            "threshold": th,
            "hit_exact": f"{hits_v1}/{n_v1}",
            "hit_paraphrase": f"{hits_v2}/{n_v2}",
            "hit_total": f"{hits_v1 + hits_v2}/{len(pos)} ({(hits_v1 + hits_v2) / len(pos) * 100:.0f}%)",
            "false_positives": f"{fp}/{len(neg)}",
        })
    return out


def main() -> None:
    pool = load_memory_pool()
    queries = build_queries(pool)
    print(f"memory pool: {len(pool)} real chains | queries: "
          f"{sum(1 for t, _, _ in queries if t)} positive "
          f"({sum(1 for t, g, _ in queries if t and g == 'V1-exact')} exact + "
          f"{sum(1 for t, g, _ in queries if t and g != 'V1-exact')} paraphrase) + "
          f"{sum(1 for t, _, _ in queries if not t)} negatives\n")

    top1_acc_report = []
    results = {}

    backends = [
        ("BGE bge-base-zh-v1.5 (ST)", SentenceTransformerProvider("BAAI/bge-base-zh-v1.5"),
         [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]),
        ("ollama bge-m3:latest", OllamaProvider("http://localhost:11434", "bge-m3:latest"),
         [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]),
        ("ollama qwen3-embedding:0.6b", OllamaProvider("http://localhost:11434", "qwen3-embedding:0.6b"),
         [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]),
        ("ollama nomic-embed-text", OllamaProvider("http://localhost:11434", "nomic-embed-text:latest"),
         [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]),
        ("ngram (zero-dep)", NgramEmbedder(),
         [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]),
    ]

    for name, embedder, thresholds in backends:
        try:
            probe = embedder.embed("probe")
            if probe is None or probe.size == 0:
                raise RuntimeError("backend returned no vector")
        except Exception as e:
            print(f"=== {name}: UNAVAILABLE ({e}) — skipped ===\n")
            continue
        t0 = time.time()
        res = run_backend(name, embedder, pool, queries)
        elapsed = time.time() - t0
        pos = [r for r in res["rows"] if r["target"]]
        top1 = sum(1 for r in pos if r["top1"] == r["target"])
        top3 = sum(1 for r in pos if r["target_rank"] and r["target_rank"] <= 3)
        print(f"=== {name}  dim={embedder.dim}  (embed all+query in {elapsed:.1f}s) ===")
        print(f"  top-1 accuracy (no threshold): {top1}/{len(pos)} ({top1/len(pos)*100:.0f}%)   "
              f"top-3: {top3}/{len(pos)} ({top3/len(pos)*100:.0f}%)")
        table = sweep(res["rows"], thresholds)
        print("  threshold | hit(exact) | hit(paraphrase) | hit(total)        | false-positive")
        for row in table:
            print(f"   {row['threshold']:.2f}      | {row['hit_exact']:^10} | {row['hit_paraphrase']:^15} "
                  f"| {row['hit_total']:^17} | {row['false_positives']}")
        print()
        results[name] = {"top1": f"{top1}/{len(pos)}", "dim": embedder.dim, "table": table}

    # Save machine-readable results for the report
    out = Path(__file__).parent / "results_replay.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")

    _ = MemoryStore  # referenced to keep import meaningful for sandbox docs


if __name__ == "__main__":
    main()
