"""Layer 2 PatternGrower: clustering → rule growth."""

from painmemory.grower import PatternGrower

PAIN_SUMMARY = "rm -rf without guard deleted the wrong directory on windows git bash"
FIX = "never interpolate paths into rm; resolve and assert the prefix first"


def make_cluster(engine, n=3):
    for _ in range(n):
        engine.add_verified_chain(PAIN_SUMMARY, FIX, context="path interpolation",
                                  tags=["rm", "bash", "path"], severity="P1")


def test_grow_creates_rule_and_principle(engine):
    make_cluster(engine, 3)
    grower = PatternGrower(engine.store, engine.embedder)
    summary = grower.grow()
    assert summary["clusters_found"] >= 1
    assert len(summary["new_rules"]) == 1
    assert len(summary["new_principles"]) == 1

    rules = engine.store.load_rules()
    assert rules[0]["id"].startswith("P")
    assert rules[0]["source_chains"] and rules[0]["confidence"] > 0.9
    assert "Common fix" in rules[0]["warning"]

    principles = engine.store.load_principles()["principles"]
    assert len(principles) == 1
    # principle index rebuilt and weighted
    p_emb, p_ids, weights = engine.store.load_principle_index()
    assert p_ids and weights[0] == 2.0


def test_grow_skips_duplicate_clusters(engine):
    make_cluster(engine, 3)
    grower = PatternGrower(engine.store, engine.embedder)
    first = grower.grow()
    assert len(first["new_rules"]) == 1
    second = grower.grow()
    assert len(second["new_rules"]) == 0, "same cluster must not produce a second rule"


def test_grow_insufficient_density(engine):
    make_cluster(engine, 2)
    summary = PatternGrower(engine.store, engine.embedder).grow()
    assert summary["rules_generated"] == 0
