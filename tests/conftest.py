"""Shared fixtures: isolated store + deterministic embedder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from painmemory.config import Config
from painmemory.embedder import NgramEmbedder
from painmemory.engine import PainEngine
from painmemory.store import MemoryStore


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("PAIN_MEMORY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PAIN_MEMORY_SCOPE", "testscope")
    # Tests must never reach a real LLM judge, even if the machine has one
    # configured (e.g. DEEPSEEK_API_KEY in the user environment).
    for var in ("DEEPSEEK_API_KEY", "PAIN_MEMORY_JUDGE_API_KEY", "PAIN_MEMORY_JUDGE_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    return Config.load()


@pytest.fixture()
def store(cfg):
    return MemoryStore(cfg.store_dir())


@pytest.fixture()
def engine(cfg, store):
    e = PainEngine(store, cfg)
    e.embedder = NgramEmbedder()  # deterministic, zero-dep, semantic-ish
    e.cfg.threshold = 0.25        # n-gram sims run lower than model sims
    e.cfg.cross_scope_threshold = 0.25
    return e
