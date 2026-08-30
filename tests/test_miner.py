"""Layer 3 PrincipleMiner: rules → principles, merge, coverage expansion."""

from painmemory.miner import PrincipleMiner

WARNING = (
    "⚠ Auto-detected pattern [rm] mapped to principle: Boundary contract.\n"
    "Recurs across 3 memory chains (4 events) characterized by: rm, bash, path.\n"
    "  Common fix: assert the resolved path prefix before deleting.\n"
    "  Before acting, confirm the boundary conditions hold; after acting, "
    "verify the result matches expectations."
)


def make_rule(rid, warning=WARNING, chains=None):
    return {
        "id": rid,
        "principle": "Boundary contract",
        "severity": "P1",
        "triggers": {"task_keywords": ["rm", "bash"], "require_all": False},
        "warning": warning,
        "source_chains": chains or ["chain_100", "chain_101", "chain_102"],
        "auto_generated": True,
        "confidence": 0.91,
    }


def test_mine_bootstraps_principles_from_rules(engine):
    engine.store.save_rules([make_rule("P1-AUTO"), make_rule("P2-AUTO", warning=WARNING + " variant")])
    summary = PrincipleMiner(engine.store, engine.embedder).mine()
    assert len(summary["created_principles"]) == 2
    principles = engine.store.load_principles()["principles"]
    assert len(principles) == 2
    # statements are condensed (header and boilerplate stripped)
    statements = [p["statement"] for p in principles.values()]
    assert all("Auto-detected pattern" not in s for s in statements)
    assert all("Before acting" not in s for s in statements)
    # principle index saved with weights
    _, p_ids, w = engine.store.load_principle_index()
    assert len(p_ids) == 2 and w[0] == 2.0


def test_mine_merges_similar_rules(engine):
    miner = PrincipleMiner(engine.store, engine.embedder)
    engine.store.save_rules([make_rule("P1-AUTO")])
    miner.mine()

    # A second, near-identical rule → merged into the existing principle
    engine.store.save_rules(
        [make_rule("P1-AUTO"), make_rule("P3-AUTO", warning=WARNING + " (again)")]
    )
    summary = miner.mine()
    assert len(summary["merged_rules"]) == 1
    assert summary["merged_rules"][0]["similarity"] > 0.85
    principles = engine.store.load_principles()["principles"]
    assert len(principles) == 1
    assert principles[list(principles)[0]]["source_rules"] == ["P1-AUTO", "P3-AUTO"]


def test_mine_with_no_rules(engine):
    summary = PrincipleMiner(engine.store, engine.embedder).mine()
    assert "message" in summary and summary["principles_after"] == 0
