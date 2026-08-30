"""report_success — success capture: speculative→confirmed, fresh confirm, dedup.

The success path is the mirror of the failure path: a validated fix (a context
that previously failed and now exits 0) must either promote the matching
speculative memory to confirmed, or be written as a new confirmed memory —
without duplicating an existing near-identical chain (cosine ≥ 0.88).
"""

import io
import json

from painmemory.types import Judgment, Observation

NPM_SEED = "npm run build fails: npm ERR! missing script build stale cache"


class FakeJudge:
    """Stands in for the independent LLM judge (mirrors test_engine)."""

    def __init__(self, judgment):
        self.judgment = judgment
        self.available = True

    def judge(self, *args, **kwargs):
        return self.judgment


def seed_speculative(engine):
    """Write one speculative chain via the judge path, restore test thresholds."""
    engine.judge = FakeJudge(Judgment(
        is_problem=True, severity="P1", summary=NPM_SEED,
        root_cause="stale package cache", workaround="clear cache and retry",
    ))
    engine.cfg.threshold = 0.99
    engine.cfg.cross_scope_threshold = 0.99
    engine.check(Observation(tool="Bash", command="npm run build",
                             output="npm ERR! missing script", exit_code=1))
    engine.cfg.threshold = 0.25
    engine.cfg.cross_scope_threshold = 0.25
    return next(iter(engine.store.load_chains()["chains"]))


# --------------------------------------------------------------------- #
# engine.report_success
# --------------------------------------------------------------------- #


def test_speculative_upgraded_to_confirmed(engine):
    cid = seed_speculative(engine)
    chains = engine.store.load_chains()["chains"]
    assert chains[cid]["event_count"] == 1
    assert not chains[cid].get("confirmed")

    engine.report_success(Observation(
        tool="Bash", command="npm run build", output="build ok", exit_code=0,
    ))

    chains = engine.store.load_chains()["chains"]
    assert len(chains) == 1, "upgrade must not create a new chain"
    assert chains[cid]["confirmed"] is True
    assert chains[cid]["event_count"] == 2, "recurrence must be bumped"
    assert chains[cid]["events"][-1]["result"] == "verified"


def test_no_match_writes_new_confirmed(engine):
    cid = engine.report_success(Observation(
        tool="Bash", command="docker build --platform linux/arm64 .",
        output="built ok", exit_code=0,
    ))

    chains = engine.store.load_chains()["chains"]
    assert cid in chains
    chain = chains[cid]
    assert chain["confirmed"] is True
    assert chain["severity"] == "P1"
    assert chain["event_count"] == 1
    assert chain["events"][-1]["result"] == "verified"


def test_dedup_no_duplicate_write(engine):
    obs = Observation(tool="Bash", command="npm run build", output="built", exit_code=0)
    first = engine.report_success(obs)
    second = engine.report_success(obs)

    chains = engine.store.load_chains()["chains"]
    assert len(chains) == 1, "write-side dedup must not spawn a duplicate chain"
    assert first == second
    assert chains[first]["confirmed"] is True
    assert chains[first]["event_count"] == 2


def test_self_trigger_guard_skips_painmemory_calls(engine):
    cid = engine.report_success(Observation(
        tool="Bash", command="python -m painmemory.adapters.claude_code posttooluse",
        output="ok", exit_code=0,
    ))
    assert cid is None
    assert engine.store.load_chains()["chains"] == {}


def test_confirmed_success_memory_retrievable(engine):
    engine.report_success(Observation(
        tool="Bash", command=NPM_SEED, output="built ok", exit_code=0,
    ))
    inj = engine.retrieve(NPM_SEED)
    assert inj, "a confirmed success memory must surface at task entry"
    assert inj.matches and inj.matches[0].similarity >= 0.25


# --------------------------------------------------------------------- #
# adapters.exec_runner — stdin JSON success protocol
# --------------------------------------------------------------------- #


def test_stdin_json_success_routes_to_report_success(engine, monkeypatch, capsys):
    from painmemory.adapters.exec_runner import check_stdin_json

    monkeypatch.setattr("painmemory.adapters.exec_runner.open_engine", lambda: engine)
    payload = json.dumps({
        "tool": "Bash", "command": "npm run build", "output": "ok",
        "exit_code": 0, "success": True,
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))

    assert check_stdin_json() == 0
    chains = engine.store.load_chains()["chains"]
    assert len(chains) == 1
    assert next(iter(chains.values()))["confirmed"] is True
    assert capsys.readouterr().out == "", "success capture prints no injection text"


def test_stdin_json_success_raw_output_null(engine, monkeypatch, capsys):
    from painmemory.adapters.exec_runner import check_stdin_json

    monkeypatch.setattr("painmemory.adapters.exec_runner.open_engine", lambda: engine)
    payload = json.dumps({
        "tool": "Bash", "command": "npm run build", "output": "ok",
        "exit_code": 0, "success_report": True,
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))

    assert check_stdin_json(raw_output=True) == 0
    assert json.loads(capsys.readouterr().out) == {"inject": None}
    assert len(engine.store.load_chains()["chains"]) == 1