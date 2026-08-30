"""PainEngine: check / retrieve / write-back / dedup / quarantine."""

from painmemory.embedder import NgramEmbedder
from painmemory.engine import PainEngine
from painmemory.types import Judgment, Observation

# Strong lexical overlap between seed summary and failing state keeps the
# zero-dep n-gram embedder's similarity above the test threshold.
NPM_SEED = "npm run build fails: npm ERR! missing script build stale cache"
DEPLOY_SEED = "deploy step ignores failing health check exit code"


class FakeJudge:
    """Stands in for the independent LLM judge in tests."""

    def __init__(self, judgment):
        self.judgment = judgment
        self.available = True

    def judge(self, *args, **kwargs):
        return self.judgment


def seed_verified(engine, summary, workaround="clear cache and retry", tags=None):
    return engine.add_verified_chain(
        summary=summary, workaround=workaround, context="env state, not code",
        tags=tags or ["npm", "install"], severity="P1",
    )


def test_check_injects_matching_memory(engine):
    seed_verified(engine, NPM_SEED)
    inj = engine.check(Observation(tool="Bash", command="npm run build", output="", exit_code=1,
                                   stderr="npm ERR! missing script"))
    assert inj, "expected an injection for a failing npm command"
    assert "Past pain" in inj.text
    assert inj.matches and inj.matches[0].similarity >= 0.25


def test_check_silent_on_success(engine):
    seed_verified(engine, NPM_SEED)
    inj = engine.check(Observation(tool="Bash", command="run tests", output="all passed", exit_code=0))
    assert not inj


def test_check_empty_store_silent(engine):
    inj = engine.check(Observation(tool="Bash", command="x", output="y", exit_code=1))
    assert not inj


def test_unmatched_error_without_judge_is_logged(engine):
    seed_verified(engine, "completely unrelated: unicode encode error on windows console",
                  tags=["console", "encoding"])
    inj = engine.check(Observation(tool="Bash", command="npm run build", output="npm ERR! 404 not found"))
    assert not inj  # no judge configured → nothing written, nothing injected
    actions = [e["action"] for e in engine.store.activity.tail(10)]
    assert "unmatched_error" in actions


def test_judge_writes_new_rule_and_dedups(engine):
    judgment = Judgment(is_problem=True, severity="P1", summary="build fails: missing script",
                        root_cause="stale package cache", workaround="clear cache and retry")
    engine.judge = FakeJudge(judgment)
    # matching must not fire; only the judge path
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99

    inj1 = engine.check(Observation(tool="Bash", command="npm run build",
                                    output="npm ERR! missing script", exit_code=1))
    assert inj1.new_chain_id, "first judged failure should create a chain"

    # Same failure again → dedup appends a recurrence event, no duplicate chain
    inj2 = engine.check(Observation(tool="Bash", command="npm run build",
                                    output="npm ERR! missing script", exit_code=1))
    chains = engine.store.load_chains()["chains"]
    assert len(chains) == 1
    assert chains[inj1.new_chain_id]["event_count"] == 2


def test_judge_not_problem_writes_nothing(engine):
    engine.judge = FakeJudge(Judgment(is_problem=False))
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99
    inj = engine.check(Observation(tool="Bash", command="npm run build",
                                   output="npm ERR! missing script", exit_code=1))
    assert not inj
    assert engine.store.load_chains()["chains"] == {}


def test_speculative_quarantined_until_recurrence(engine):
    engine.judge = FakeJudge(Judgment(
        is_problem=True, severity="P1", summary=DEPLOY_SEED,
        root_cause="exit code not propagated", workaround="set -e and check status"))
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99
    engine.check(Observation(tool="Bash", command="deploy.sh", output="", exit_code=1,
                             stderr="health check failed"))

    # ...then restore retrieval thresholds for the task-entry lookups.
    engine.cfg.threshold = 0.25
    engine.cfg.cross_scope_threshold = 0.25

    # event_count == 1 → quarantined from task-entry retrieval
    inj = engine.retrieve("deploy step ignores failing health check exit code")
    assert not inj

    # Bump recurrences to threshold → injected
    data = engine.store.load_chains()
    for c in data["chains"].values():
        c["event_count"] = 3
    engine.store.save_chains(data)
    inj = engine.retrieve("deploy step ignores failing health check exit code")
    assert inj and inj.matches, "recurred speculative memory should be injected"
    assert "set -e and check status" in inj.text


def test_verified_chain_retrievable(engine):
    seed_verified(engine, "docker build fails on missing platform flag for arm64")
    inj = engine.retrieve("how do I build the docker image for arm64 machines")
    assert inj, "verified memory should surface at task entry"
    assert inj.matches[0].kind == "memory"


def test_retrieve_too_short_query(engine):
    assert not engine.retrieve("hi")


def test_locale_zh_rendering(cfg, store):
    cfg.locale = "zh"
    cfg.threshold = 0.25
    cfg.cross_scope_threshold = 0.25
    e = PainEngine(store, cfg)
    e.embedder = NgramEmbedder()
    e.add_verified_chain("npm run build 失败：npm ERR! missing script（缓存过期）", "清缓存重试")
    inj = e.check(Observation(tool="Bash", command="npm run build", output="", exit_code=1,
                              stderr="npm ERR! missing script"))
    assert inj and "历史近似痛点" in inj.text


def test_vague_speculative_quarantined_from_check_injection(engine):
    """The trace-replay FP pattern: a vague one-off speculative memory must
    not inject on the per-step path until it has recurred."""
    from painmemory.types import Judgment

    engine.judge = FakeJudge(Judgment(
        is_problem=True, severity="P1",
        summary="command timed out or failed with error, likely path issues",
        root_cause="environment mismatch", workaround="check the path"))
    engine.cfg.threshold = 0.25
    engine.cfg.cross_scope_threshold = 0.25
    engine.cfg.speculative_check_min = 2
    # occurrence 1: judged + written (count=1)
    engine.check(Observation(tool="Bash", command="deploy.sh", output="", exit_code=1,
                             stderr="health check failed"))

    # a DIFFERENT domain call in the same vague memory's neighborhood must
    # not inject the one-off speculative chain
    data = engine.store.load_chains()
    cid = next(iter(data["chains"]))
    assert data["chains"][cid]["event_count"] == 1

    # simulate the same vague memory being matched by an unrelated-but-
    # similar state: bump nothing, just check with a loosely similar call
    inj = engine.check(Observation(tool="Bash", command="deploy.sh --region eu",
                                   output="", exit_code=1, stderr="timeout after 120s"))
    # count is still 1 (no dedup append happened: different command text),
    # so the per-step path must stay silent
    assert not inj or all(
        m.chain.get("event_count", 1) >= 2 for m in inj.matches
    )
