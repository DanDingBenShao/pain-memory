"""VectorHead — LLM-free first-stage blockage judgment.

A class-weighted logistic regression over the state-text embedding. It is
applied to the SAME vector the memory matcher already computed, so a
judgment costs microseconds — no extra embedding, no LLM call.

Decision bands (thresholds calibrated at train time from a holdout split):

    score < low   confidently normal   → the engine may VETO an LLM judge
                                         call that the pre-filter triggered
    low ≤ score ≤ high  ambiguous      → behave as before (judge on error)
    score > high  confidently problem  → counts as a problem signal even
                                         when the pre-filter found nothing

The head bootstraps from cheap labels (pre-filter error flags) and improves
via self-training: every LLM judge verdict is recorded as a labeled sample
(``head_training.jsonl`` in the store) and ``pm train-head`` retrains from
the accumulated labels — the judge trains its own replacement.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

HEAD_FILE = "head.json"
TRAINING_FILE = "head_training.jsonl"


class VectorHead:
    def __init__(
        self,
        w: np.ndarray,
        b: float,
        low: float,
        high: float,
        dim: int,
        n_samples: int = 0,
        trained_at: str = "",
    ):
        self.w = np.asarray(w, dtype=np.float32)
        self.b = float(b)
        self.low = float(low)
        self.high = float(high)
        self.dim = int(dim)
        self.n_samples = int(n_samples)
        self.trained_at = trained_at

    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, store_dir: Path) -> "VectorHead | None":
        path = Path(store_dir) / HEAD_FILE
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                w=np.array(data["w"], dtype=np.float32),
                b=data["b"],
                low=data["low"],
                high=data["high"],
                dim=data["dim"],
                n_samples=data.get("n_samples", 0),
                trained_at=data.get("trained_at", ""),
            )
        except Exception:
            return None

    def save(self, store_dir: Path) -> None:
        Path(store_dir).mkdir(parents=True, exist_ok=True)
        payload = {
            "w": [round(float(x), 5) for x in self.w],
            "b": round(self.b, 5),
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "dim": self.dim,
            "n_samples": self.n_samples,
            "trained_at": self.trained_at,
        }
        (Path(store_dir) / HEAD_FILE).write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def compatible(self, dim: int) -> bool:
        return self.dim == int(dim)

    def score(self, vec: np.ndarray) -> float:
        return float(self.w @ vec + self.b)

    # ------------------------------------------------------------------ #

    @classmethod
    def train(
        cls,
        vectors: np.ndarray,
        labels: np.ndarray,
        store_dir: Path,
        holdout_frac: float = 0.2,
        epochs: int = 300,
        lr: float = 0.5,
        enable_high_band: bool = True,
    ) -> tuple["VectorHead", dict[str, Any]]:
        """Train the head; calibrate thresholds on a stratified holdout."""
        rng = np.random.RandomState(13)
        idx = rng.permutation(len(labels))
        n_hold = max(2, int(len(labels) * holdout_frac))
        # keep both classes in the holdout when possible
        hold, train = idx[:n_hold], idx[n_hold:]
        if len(set(labels[hold].tolist())) < 2:  # degenerate split — train on all
            hold, train = idx[:2], idx[2:]

        X, y = vectors[train], labels[train].astype(np.float32)
        pos_w = len(y) / (2 * max(1, (y == 1).sum()))
        neg_w = len(y) / (2 * max(1, (y == 0).sum()))
        sw = np.where(y == 1, pos_w, neg_w).astype(np.float32)

        w = np.zeros(X.shape[1], dtype=np.float32)
        b = 0.0
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(X @ w + b)))
            w -= lr * (((p - y) * sw)[:, None] * X).mean(axis=0) / sw.mean()
            b -= lr * float(((p - y) * sw).mean()) / sw.mean()

        # threshold calibration on the holdout. Bands must be conservative
        # in the direction of their action:
        #   low  (veto an LLM call)  — below this, almost NO real problem
        #       ever scores → quantile of the *problem* class, not the normal
        #   high (skip to judge without pre-filter) — above this, almost no
        #       normal ever scores → far tail of the *normal* class.
        # At bootstrap the labels are pre-filter-derived, so the head cannot
        # see silent failures; the high band stays nearly closed until
        # self-training accumulates real judge verdicts.
        s_hold = vectors[hold] @ w + b
        neg_s = s_hold[labels[hold] == 0]
        pos_s = s_hold[labels[hold] == 1]
        if len(pos_s) >= 20:
            low = float(np.quantile(pos_s, 0.05))
        else:
            low = float("-inf")  # too few positives to veto safely
        if len(neg_s) >= 100 and enable_high_band:
            high = float(np.quantile(neg_s, 0.995))
        else:
            high = float("inf")  # bootstrap labels can't see silent failures —
                                 # the confident band opens only after real
                                 # judge verdicts accumulate (self-training)
        if high <= low:  # degenerate separation — disable the confident band
            high = low + 0.01

        head = cls(
            w=w, b=b, low=low, high=high, dim=int(vectors.shape[1]),
            n_samples=int(len(labels)),
            trained_at=time.strftime("%Y-%m-%d %H:%M"),
        )
        head.save(store_dir)

        # holdout metrics for the report
        pred = s_hold >= (low + high) / 2
        yt = labels[hold]
        tp = int((pred & (yt == 1)).sum()); fn = int((~pred & (yt == 1)).sum())
        fp = int((pred & (yt == 0)).sum()); tn = int((~pred & (yt == 0)).sum())
        metrics = {
            "n_train": int(len(train)), "n_holdout": int(len(hold)),
            "low": round(low, 4), "high": round(high, 4),
            "holdout": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }
        return head, metrics


def append_training_sample(store_dir: Path, text: str, label: int) -> None:
    """Record a labeled sample for the next `pm train-head` run."""
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    with open(store_dir / TRAINING_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"text": text[:1000], "label": int(label),
                            "source": "judge"}) + "\n")


def load_training_samples(store_dir: Path) -> tuple[list[str], list[int]]:
    path = Path(store_dir) / TRAINING_FILE
    texts, labels = [], []
    if not path.exists():
        return texts, labels
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            texts.append(r["text"])
            labels.append(int(r["label"]))
        except Exception:
            continue
    return texts, labels
