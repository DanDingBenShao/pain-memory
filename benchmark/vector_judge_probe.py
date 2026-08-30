#!/usr/bin/env python3
"""Probe: can the EMBEDDING model judge "is this a blockage" without an LLM?

Two mechanisms, evaluated against (a) the 30 hand-labeled judge samples and
(b) 18.6k real trace calls with prefilter-derived labels:

1. Anchor classification  — similarity to "failure" vs "normal" anchor texts
   (zero-shot, no training, no LLM)
2. Linear head            — logistic regression on BGE embeddings, trained on
   the real corpus (noisy labels: prefilter error flag)

Also reports the decision MARGIN distribution — if margins are wide, a
confidence gate can route only ambiguous cases to the LLM judge.

Usage:  HF_HOME=D:/CACHE/huggingface python benchmark/vector_judge_probe.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from painmemory.embedder import SentenceTransformerProvider
from painmemory.prefilter import has_error_signal
from painmemory.types import Observation

from judge_bench import SAMPLES  # the 30 hand-labeled samples

CORPUS = Path(__file__).parent / "trace_corpus.jsonl"

POS_ANCHORS = [
    "命令执行失败，出现报错，程序崩溃或异常退出，需要修复",
    "构建或安装失败，依赖缺失或环境配置有问题",
    "操作被拒绝、超时或资源不可访问，任务无法继续",
]
NEG_ANCHORS = [
    "命令执行成功，输出符合预期，没有异常",
    "操作正常完成，一切工作正常",
]


def state_text(r: dict) -> str:
    return (
        f"Tool: {r['tool']}\nInput: {r['command'][:200]}\nResult: {r['output'][:500]}"
        + (f"\nStderr: {r['stderr'][:300]}" if r["stderr"] else "")
    )


def eval_labeled(name: str, scores_pos: np.ndarray, y: np.ndarray, margin: np.ndarray) -> None:
    """scores_pos: higher = more 'problem-like'. Sweep threshold, report best."""
    best = (0.0, 0.0, 0, 0, 0, 0)  # acc, f1, tp, fp, tn, fn at best threshold
    for th in np.quantile(scores_pos, np.linspace(0.05, 0.95, 37)):
        pred = scores_pos >= th
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        tn = int((~pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        acc = (tp + tn) / len(y)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        if f1 > best[1]:
            best = (acc, f1, tp, fp, tn, fn, float(th))
    acc, f1, tp, fp, tn, fn, th = best
    print(f"  {name:<18} acc={acc*100:.0f}%  P={tp/(tp+fp)*100 if tp+fp else 0:.0f}%  "
          f"R={tp/(tp+fn)*100 if tp+fn else 0:.0f}%  F1={f1*100:.0f}%  "
          f"(TP{tp}/FP{fp}/TN{tn}/FN{fn} @th={th:.3f})")


def main() -> None:
    random.seed(7)
    emb = SentenceTransformerProvider("BAAI/bge-base-zh-v1.5")

    # ---------- evaluation set A: 30 hand-labeled samples ----------
    y_a = np.array([1 if s[0] else 0 for s in SAMPLES])
    states_a = [state_text({"tool": t, "command": c, "output": o, "stderr": ""})
                for _, t, c, o in SAMPLES]
    vecs_a = np.array(emb.embed_batch(states_a), dtype=np.float32)
    vecs_a /= (np.linalg.norm(vecs_a, axis=1, keepdims=True) + 1e-9)

    # ---------- evaluation set B: real corpus with prefilter labels ----------
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    errs = []
    for r in corpus:
        obs = Observation(tool=r["tool"], command=r["command"], output=r["output"],
                          exit_code=r["exit_code"], stderr=r["stderr"])
        errs.append(has_error_signal(obs))
    pos_idx = [i for i, e in enumerate(errs) if e]
    neg_all = [i for i, e in enumerate(errs) if not e]
    neg_idx = random.sample(neg_all, min(2500, len(neg_all)))
    idx_b = pos_idx + neg_idx
    y_b = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    states_b = [state_text(corpus[i]) for i in idx_b]
    vecs_b = np.array(emb.embed_batch(states_b), dtype=np.float32)
    vecs_b /= (np.linalg.norm(vecs_b, axis=1, keepdims=True) + 1e-9)
    print(f"eval A: {len(y_a)} hand-labeled | eval B: {len(y_b)} real "
          f"({len(pos_idx)} error-signal / {len(neg_idx)} normal)\n")

    # ---------- mechanism 1: anchor classification ----------
    pos_v = np.array(emb.embed_batch(POS_ANCHORS), dtype=np.float32)
    neg_v = np.array(emb.embed_batch(NEG_ANCHORS), dtype=np.float32)
    for label, vecs, y in [("A labeled", vecs_a, y_a), ("B corpus", vecs_b, y_b)]:
        sp = (vecs @ pos_v.T).max(axis=1)
        sn = (vecs @ neg_v.T).max(axis=1)
        eval_labeled(f"anchor[{label}]", sp - sn, y, sp - sn)

    # ---------- mechanism 2: linear head trained on real corpus ----------
    # numpy-only logistic regression, class-weighted
    X, y = vecs_b, y_b
    w = np.zeros(X.shape[1], dtype=np.float32)
    b = 0.0
    pos_w = len(y) / (2 * max(1, (y == 1).sum()))
    neg_w = len(y) / (2 * max(1, (y == 0).sum()))
    sw = np.where(y == 1, pos_w, neg_w).astype(np.float32)
    lr, epochs = 0.5, 300
    for _ in range(epochs):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        g = ((p - y) * sw)[:, None] * X
        w -= lr * g.mean(axis=0) / sw.mean()
        b -= lr * float(((p - y) * sw).mean()) / sw.mean()
    for label, vecs, y_e in [("head[A labeled]", vecs_a, y_a), ("head[B corpus]", X, y)]:
        s = vecs @ w + b
        eval_labeled(label, s, y_e, s)

    # where do the hard cases land? (silent failures in set A)
    s_head_a = vecs_a @ w + b
    hard = [i for i, s in enumerate(SAMPLES) if s[0] and "bit_rate" in s[3] or s[0] and "audio_duration" in s[3]]
    print(f"\n  silent-failure samples head-score: "
          f"{[(int(i), round(float(s_head_a[i]), 2)) for i in hard]} "
          f"(head threshold ≈ {best[6]:.2f})")


if __name__ == "__main__":
    main()
