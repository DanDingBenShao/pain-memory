#!/usr/bin/env python3
"""End-to-end evaluation of the VectorHead gate on real traffic.

Trains the head on the trace corpus (pre-filter labels as bootstrap), then
replays the corpus through the production decision pipeline and reports:

- how many pre-filter triggers the head VETOES (LLM calls saved)
- how many calls land in the confident-problem band (silent-failure catch)
- projected LLM judge calls before vs after the cascade

Usage:  HF_HOME=D:/CACHE/huggingface python benchmark/head_eval.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from painmemory.embedder import SentenceTransformerProvider
from painmemory.head import VectorHead
from painmemory.prefilter import has_error_signal
from painmemory.types import Observation

CORPUS = Path(__file__).parent / "trace_corpus.jsonl"
OLD_CHAINS = Path.home() / ".claude/tools/pain-memory/memory/chains.json"


def main() -> None:
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    errs = [
        has_error_signal(Observation(tool=r["tool"], command=r["command"],
                                     output=r["output"], exit_code=r["exit_code"],
                                     stderr=r["stderr"]))
        for r in corpus
    ]
    print(f"corpus: {len(corpus)} calls, {sum(errs)} pre-filter triggers "
          f"({sum(errs)/len(corpus)*100:.1f}%)")

    emb = SentenceTransformerProvider("BAAI/bge-base-zh-v1.5")
    states = [
        f"Tool: {r['tool']}\nInput: {r['command'][:200]}\nResult: {r['output'][:500]}"
        + (f"\nStderr: {r['stderr'][:300]}" if r["stderr"] else "")
        for r in corpus
    ]
    print("embedding corpus with BGE (batch)...")
    vecs = np.array(emb.embed_batch(states), dtype=np.float32)
    vecs /= (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    labels = np.array([1 if e else 0 for e in errs])

    store_dir = Path(tempfile.mkdtemp(prefix="head_eval_"))
    # bootstrap labels (pre-filter derived) → veto-only mode, mirroring
    # `pm train-head` before 50 real judge verdicts have accumulated
    head, metrics = VectorHead.train(vecs, labels, store_dir, enable_high_band=False)
    h = metrics["holdout"]
    print(f"\nhead trained: dim={head.dim} band=[{head.low:.3f}, {head.high:.3f}] "
          f"n={metrics['n_train']}")
    print(f"holdout: TP{h['tp']} FP{h['fp']} TN{h['tn']} FN{h['fn']}")

    scores = vecs @ head.w + head.b

    veto = np.array(errs) & (scores < head.low)
    confident_problem = scores >= head.high
    print(f"\n=== cascade behavior on real traffic ===")
    print(f"vetoed (prefilter fired, head says confidently normal): "
          f"{int(veto.sum())} ({veto.sum()/max(1,sum(errs))*100:.0f}% of triggers)")
    print(f"confident-problem band (incl. no-prefilter silent cases): "
          f"{int(confident_problem.sum())} "
          f"({int((confident_problem & ~np.array(errs)).sum())} of them silent)")

    # projected judge calls: problem_signal AND no memory match
    pool = json.loads(OLD_CHAINS.read_text(encoding="utf-8"))["chains"]
    cids = list(pool.keys())
    ctexts = []
    for cid in cids:
        c = pool[cid]
        ev = c["events"][-1]
        ctexts.append(" ".join([" ".join(c.get("tags", [])), ev.get("summary", ""),
                                ev.get("context_snapshot", ""), ev.get("workaround", "")])[:1000])
    cmat = np.array(emb.embed_batch(ctexts), dtype=np.float32)
    top1 = (vecs @ cmat.T).max(axis=1)
    matched = top1 >= 0.70  # production memory threshold

    before = sum(1 for i in range(len(corpus)) if errs[i] and not matched[i])
    after = sum(
        1 for i in range(len(corpus))
        if ((errs[i] or confident_problem[i]) and not matched[i]
            and not (errs[i] and not confident_problem[i] and scores[i] < head.low))
    )
    print(f"\n=== projected LLM judge calls (memory threshold 0.70) ===")
    print(f"without head: {before} per {len(corpus)} calls ({before/len(corpus)*100:.1f}%)")
    print(f"with head   : {after} per {len(corpus)} calls ({after/len(corpus)*100:.1f}%)")
    print(f"@3.5s/judge : {before*3.5/60:.0f} min -> {after*3.5/60:.0f} min per corpus")

    # eyeball: what gets vetoed
    print(f"\n=== sample vetoed calls ===")
    shown = 0
    for i in range(len(corpus)):
        if veto[i] and shown < 6:
            r = corpus[i]
            print(f"  score={scores[i]:+.2f} exit={r['exit_code']} | {r['command'][:70]}")
            print(f"    output: {r['output'][:90]!r}")
            shown += 1


if __name__ == "__main__":
    main()
