#!/usr/bin/env python3
"""Trace replay matching: run the REAL tool-call corpus through the engine's
detection path against the REAL memory store.

This is the production-shape benchmark: queries are raw tool states
("Tool: X / Input: ... / Result: <real output>"), not authored text.

Measured:
- pre-filter behavior on real traffic (error-signal rate, overall and by
  tool; with and without the Claude skip-list)
- similarity distribution of real noise vs the 11 real memories
  (the threshold-calibration evidence)
- injection counts across thresholds; high-similarity hits dumped to
  trace_audit.md for human plausibility review
- unmatched-error rate -> how often the LLM judge would fire in production
  (latency/cost exposure of the hook path)

Usage:  python benchmark/trace_match.py
Requires HF_HOME pointing at the local BGE cache.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from painmemory.embedder import SentenceTransformerProvider  # noqa: E402
from painmemory.prefilter import has_error_signal  # noqa: E402
from painmemory.types import Observation  # noqa: E402
from painmemory.adapters.claude_code import SKIP_TOOLS  # noqa: E402

CORPUS = Path(__file__).parent / "trace_corpus.jsonl"
OLD_CHAINS = Path.home() / ".claude/tools/pain-memory/memory/chains.json"
AUDIT = Path(__file__).parent / "trace_audit.md"
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def main() -> None:
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"corpus: {len(corpus)} real tool calls")

    pool = json.loads(OLD_CHAINS.read_text(encoding="utf-8"))["chains"]
    chain_ids = list(pool.keys())
    chain_texts = []
    for cid in chain_ids:
        c = pool[cid]
        ev = c["events"][-1]
        chain_texts.append(" ".join([
            " ".join(c.get("tags", [])),
            ev.get("summary", ""),
            ev.get("context_snapshot", ""),
            ev.get("workaround", ""),
        ])[:1000])
    print(f"memory pool: {len(chain_ids)} real chains")

    emb = SentenceTransformerProvider("BAAI/bge-base-zh-v1.5")
    t0 = time.time()
    import numpy as np

    chain_mat = np.array(emb.embed_batch(chain_texts), dtype=np.float32)

    # production-shape state text, identical to engine.check()
    states = [
        f"Tool: {r['tool']}\nInput: {r['command'][:200]}\nResult: {r['output'][:500]}"
        + (f"\nStderr: {r['stderr'][:300]}" if r["stderr"] else "")
        for r in corpus
    ]
    t0 = time.time()
    vecs = emb.embed_batch(states)
    embed_s = time.time() - t0
    print(f"embedded {len(states)} states in {embed_s:.1f}s "
          f"({embed_s/len(states)*1000:.0f}ms/call amortized, batch)")

    vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    sims_all = vecs @ chain_mat.T  # N x K
    top1 = sims_all.max(axis=1)
    top1_idx = sims_all.argmax(axis=1)

    # ---- pre-filter behavior on real traffic ----
    err_strict, err_loose = [], []
    per_tool_err: dict[str, list[int]] = {}
    for r in corpus:
        obs = Observation(tool=r["tool"], command=r["command"], output=r["output"],
                          exit_code=r["exit_code"], stderr=r["stderr"])
        err_strict.append(has_error_signal(obs, skip_tools=SKIP_TOOLS))
        err_loose.append(has_error_signal(obs))
        per_tool_err.setdefault(r["tool"], []).append(has_error_signal(obs))
    n_strict = sum(err_strict)
    n_loose = sum(err_loose)

    print(f"\n=== pre-filter on real traffic ===")
    print(f"error-signal rate (production view, skip-list applied): "
          f"{n_strict}/{len(corpus)} ({n_strict/len(corpus)*100:.1f}%)")
    print(f"error-signal rate (no skip-list)                      : "
          f"{n_loose}/{len(corpus)} ({n_loose/len(corpus)*100:.1f}%)")
    skipped_err = sum(
        sum(v) for t, v in per_tool_err.items() if t in SKIP_TOOLS
    )
    print(f"error signals LOST to the skip-list                   : {skipped_err}")
    worst = sorted(
        ((t, sum(v) / len(v), len(v)) for t, v in per_tool_err.items() if len(v) >= 30),
        key=lambda x: -x[1])[:6]
    print("highest error-rate tools (n>=30):",
          ", ".join(f"{t}:{rate*100:.0f}%({n})" for t, rate, n in worst))

    # ---- similarity distribution of real noise ----
    qs = statistics.quantiles(top1, n=100)
    print(f"\n=== real-noise top-1 similarity vs memory pool ===")
    print(f"p50={qs[49]:.3f}  p75={qs[74]:.3f}  p90={qs[89]:.3f}  "
          f"p95={qs[94]:.3f}  p99={qs[98]:.3f}  max={max(top1):.3f}")

    # ---- injection counts across thresholds ----
    print(f"\n=== injections on real traffic ===")
    print("threshold | injected | of which error-signal | of which normal (FP)")
    inj_report = {}
    for th in THRESHOLDS:
        mask = top1 >= th
        inj = int(mask.sum())
        fp = sum(1 for i in range(len(corpus)) if mask[i] and not err_strict[i])
        inj_report[th] = {"injected": inj, "false_positives": fp}
        print(f"   {th:.2f}    |  {inj:5d}  |        {inj - fp:5d}        |        {fp:5d}")

    # ---- judge trigger load ----
    print(f"\n=== LLM judge exposure (production: fires on unmatched errors) ===")
    for th in [0.65, 0.70]:
        fires = sum(1 for i in range(len(corpus)) if err_strict[i] and top1[i] < th)
        print(f"  threshold {th:.2f}: {fires} judge calls per {len(corpus)} tool calls "
              f"({fires/len(corpus)*100:.1f}%) ~ {fires*4/60:.0f} min added agent latency @4s/judge")

    # ---- audit dump: highest-similarity hits for human review ----
    order = np.argsort(-top1)[:40]
    with open(AUDIT, "w", encoding="utf-8") as f:
        f.write("# Trace-replay audit sample (top 40 real hits)\n\n")
        f.write("Human review: does each injected rule plausibly apply to the call?\n\n")
        for i in order:
            i = int(i)
            cid = chain_ids[int(top1_idx[i])]
            r = corpus[i]
            f.write(f"## sim={top1[i]:.3f} -> {cid} | tool={r['tool']} | "
                    f"exit={r['exit_code']} | err={err_strict[i]}\n")
            f.write(f"- command: {r['command'][:120]}\n")
            f.write(f"- output : {r['output'][:180]}\n")
            f.write(f"- memory : {pool[cid]['events'][-1].get('summary','')[:120]}\n\n")

    results = {
        "corpus_size": len(corpus),
        "error_rate_strict": n_strict / len(corpus),
        "error_rate_loose": n_loose / len(corpus),
        "noise_sim_p90": qs[89], "noise_sim_p95": qs[94], "noise_sim_p99": qs[98],
        "injections": inj_report,
    }
    (Path(__file__).parent / "results_trace.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(f"\naudit sample -> {AUDIT.name} | results -> results_trace.json")


if __name__ == "__main__":
    main()
