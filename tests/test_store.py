"""MemoryStore persistence."""

import numpy as np

from painmemory.store import MemoryStore


def test_chains_roundtrip(store):
    data = {"chains": {"chain_001": {"id": "chain_001", "severity": "P1"}}, "next_id": 101}
    store.save_chains(data)
    assert store.load_chains() == data


def test_index_roundtrip(store):
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.save_index(emb, ["a", "b"])
    e2, ids = store.load_index()
    assert ids == ["a", "b"]
    assert np.allclose(e2, emb)


def test_bytes_ids_decoded(store):
    np.savez(store.dir / "index.npz", embeddings=np.zeros((1, 2), dtype=np.float32),
             chain_ids=np.array([b"chain_001"]))
    _, ids = store.load_index()
    assert ids == ["chain_001"]


def test_rules_and_principles_defaults(store):
    assert store.load_rules() == []
    assert store.load_principles() == {"principles": {}}


def test_stats_counts(store):
    store.save_chains({"chains": {"c1": {"events": [{"result": "verified"}], "event_count": 1}}, "next_id": 2})
    s = store.stats()
    assert s["chains"] == 1
    assert s["verified_chains"] == 1


def test_activity_log(store):
    store.activity.log("engine", "inject", {"x": 1})
    entries = store.activity.tail(5)
    assert entries[-1]["action"] == "inject"
