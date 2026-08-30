"""VectorHead: LLM-free judgment gating + self-training loop."""

import numpy as np
import pytest

from painmemory.engine import PainEngine
from painmemory.head import (
    VectorHead,
    append_training_sample,
    load_training_samples,
)
from painmemory.types import Judgment, Observation


def make_head(dim=2048, low=-0.5, high=0.5, b=0.0):
    # default dim matches the ngram embedder used by the engine fixture
    w = np.zeros(dim, dtype=np.float32)
    return VectorHead(w=w, b=b, low=low, high=high, dim=dim)


def test_train_save_load_roundtrip(tmp_path):
    rng = np.random.RandomState(0)
    # two well-separated clusters in 8-dim; holdout then has >=20 per class
    X_pos = rng.randn(300, 8) * 0.3 + 2.0
    X_neg = rng.randn(300, 8) * 0.3 - 2.0
    X = np.vstack([X_pos, X_neg]).astype(np.float32)
    y = np.array([1] * 300 + [0] * 300)
    head, metrics = VectorHead.train(X, y, tmp_path)
    assert metrics["n_train"] > 0
    # with only 120 samples the confident band stays closed (high=inf) —
    # veto band must still separate the classes cleanly
    assert head.low > 0  # problem cluster scores sit well above the veto line

    loaded = VectorHead.load(tmp_path)
    assert loaded is not None
    assert loaded.dim == 8
    probe_pos = np.full(8, 2.0, dtype=np.float32)
    probe_neg = np.full(8, -2.0, dtype=np.float32)
    assert loaded.score(probe_pos) > loaded.low
    assert loaded.score(probe_neg) < loaded.low

    # with enough data the confident band opens
    X_big = np.vstack([X, X]).astype(np.float32)
    y_big = np.concatenate([y, y])
    head2, _ = VectorHead.train(X_big, y_big, tmp_path)
    assert head2.high < float("inf")


def test_dim_mismatch_is_skipped(engine):
    head = make_head(dim=8)
    head.save(engine.store.dir)
    e = PainEngine(engine.store, engine.cfg)  # embedder is 2048-dim ngram
    assert e.head is not None and not e.head.compatible(2048)
    # must not crash, and judge path falls back to prefilter behavior
    e.judge = FakeJudge(Judgment(is_problem=True, summary="s", workaround="w"))
    e.cfg.threshold = 0.99
    e.cfg.cross_scope_threshold = 0.99
    inj = e.check(Observation(tool="Bash", command="boom", output="Error: x", exit_code=1))
    assert inj.new_chain_id  # judged despite incompatible head


class FakeJudge:
    def __init__(self, judgment=None):
        self.judgment = judgment
        self.available = True
        self.calls = 0

    def judge(self, *a, **k):
        self.calls += 1
        return self.judgment


def _install_head(engine, low=-0.5, high=0.5, b=0.0):
    head = make_head(low=low, high=high, b=b)
    head.save(engine.store.dir)
    engine.head = head
    return head


def test_veto_skips_llm_when_head_confidently_normal(engine):
    head = _install_head(engine, b=-2.0)  # always scores -2.0 < low
    engine.judge = FakeJudge(Judgment(is_problem=True, summary="s", workaround="w"))
    inj = engine.check(Observation(tool="Bash", command="grep -c ERROR audit.log",
                                   output="0", exit_code=1))
    assert engine.judge.calls == 0, "confidently-normal must veto the LLM judge"
    assert not inj
    actions = [e["action"] for e in engine.store.activity.tail(5)]
    assert "judge_veto" in actions


def test_confident_problem_triggers_judge_without_prefilter(engine):
    head = _install_head(engine, b=+2.0)  # always scores +2.0 > high
    engine.judge = FakeJudge(Judgment(is_problem=True, summary="s", workaround="w"))
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99
    inj = engine.check(Observation(tool="Bash", command="looks normal", output="ok", exit_code=0))
    assert engine.judge.calls == 1, "confident problem signal must reach the judge"
    assert inj.new_chain_id


def test_ambiguous_band_keeps_prefilter_behavior(engine):
    head = _install_head(engine, b=0.0)  # score 0.0 → ambiguous band
    engine.judge = FakeJudge(Judgment(is_problem=True, summary="s", workaround="w"))
    inj = engine.check(Observation(tool="Bash", command="boom", output="Error: x", exit_code=1))
    assert engine.judge.calls == 1  # prefilter error + ambiguous → judge as before


def test_judge_verdicts_flow_into_training_samples(engine):
    head = _install_head(engine, b=0.0)
    engine.judge = FakeJudge(Judgment(is_problem=True, summary="s", workaround="w"))
    engine.check(Observation(tool="Bash", command="boom", output="Error: x", exit_code=1))
    texts, labels = load_training_samples(engine.store.dir)
    assert len(texts) == 1 and labels == [1]
    assert "Tool: Bash" in texts[0]

    engine.judge = FakeJudge(Judgment(is_problem=False))
    engine.check(Observation(tool="Bash", command="meh", output="Error-ish but fine", exit_code=1))
    texts, labels = load_training_samples(engine.store.dir)
    assert labels == [1, 0]


def test_no_head_same_behavior(engine):
    engine.head = None
    engine.judge = FakeJudge(Judgment(is_problem=False))
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99
    inj = engine.check(Observation(tool="Bash", command="npm run build",
                                   output="npm ERR! missing script", exit_code=1))
    assert not inj and engine.judge.calls == 1
