"""``pm`` / ``pain-memory`` command line interface.

    pm init                    create a store, optionally load seed memories
    pm exec -- <cmd>           run any command with pain detection (universal)
    pm check < tool.json       check a tool result from stdin JSON
    pm retrieve "query"        task-entry retrieval
    pm report --tool git ...   record + judge an explicit failure
    pm add "summary" "fix"     add a verified memory manually
    pm list / stats / log      inspect memory
    pm forget <chain_id>       delete a memory
    pm grow                    Layer 2: cluster → pattern rules
    pm mine                    Layer 3: rules → principles
    pm mcp                     run the MCP server (stdio)
    pm install-hooks           print Claude Code hook/MCP setup
    pm config                  show resolved configuration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config, find_config_file
from .engine import open_engine
from .grower import PatternGrower
from .miner import PrincipleMiner

SEEDS_FILE = Path(__file__).resolve().parent.parent / "seeds" / "seed_chains.json"


def _emit(text: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.write(text + "\n")


def cmd_init(args: argparse.Namespace) -> int:
    engine = open_engine()
    stats = engine.store.stats()
    if args.with_seeds:
        if not SEEDS_FILE.exists():
            _emit(f"seeds file missing: {SEEDS_FILE}")
            return 1
        data = json.loads(SEEDS_FILE.read_text(encoding="utf-8"))
        seeds = data.get("chains", {})
        existing = engine.store.load_chains()
        added = 0
        for cid, chain in seeds.items():
            if cid not in existing.get("chains", {}):
                existing.setdefault("chains", {})[cid] = chain
                added += 1
        existing["next_id"] = max(
            existing.get("next_id", 100),
            max((int(cid.split("_")[-1]) + 1 for cid in existing["chains"] if cid.split("_")[-1].isdigit()), default=100),
        )
        engine.store.save_chains(existing)
        for cid, chain in existing["chains"].items():
            engine._upsert_embedding(cid, chain)
        _emit(f"Loaded {added} seed memories into {stats['store_dir']}")
    else:
        _emit(f"Store ready at {stats['store_dir']}")
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    from .adapters.exec_runner import run_command

    return run_command(args.command, auto_judge=not args.no_judge)


def cmd_check(args: argparse.Namespace) -> int:
    from .adapters.exec_runner import check_stdin_json

    return check_stdin_json()


def cmd_retrieve(args: argparse.Namespace) -> int:
    engine = open_engine()
    injection = engine.retrieve(args.query)
    if injection:
        _emit(injection.text)
    else:
        _emit("(no relevant memories)")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .types import Observation

    engine = open_engine()
    obs = Observation(
        tool=args.tool or "?",
        command=args.command or "",
        output=args.output or "",
        exit_code=args.exit_code or 1,
        stderr=args.stderr or "",
    )
    injection = engine.check(obs, auto_judge=True)
    if injection:
        _emit(injection.text)
        return 0
    _emit("(nothing recorded — no judge configured or judged not a problem)")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    engine = open_engine()
    chain_id = engine.add_verified_chain(
        summary=args.summary,
        workaround=args.workaround,
        context=args.context or "",
        tags=args.tags or [],
        severity=args.severity,
    )
    _emit(f"Added verified memory {chain_id}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    engine = open_engine()
    chains = engine.store.load_chains().get("chains", {})
    if not chains:
        _emit("(empty — run `pm init --with-seeds` or just use your agent)")
        return 0
    for cid, c in sorted(chains.items()):
        events = c.get("events", [])
        summary = (events[-1].get("summary", "") if events else "")[:70]
        result = (events[-1].get("result", "") if events else "")
        _emit(f"{cid}  [{c.get('severity', 'P2')}·{result}·x{c.get('event_count', 1)}]  {summary}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    engine = open_engine()
    _emit(json.dumps(engine.store.stats(), ensure_ascii=False, indent=2))
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    engine = open_engine()
    entries = engine.store.activity.tail(args.n)
    if not entries:
        _emit("(no activity yet)")
        return 0
    for e in entries:
        details = json.dumps(e.get("details", {}), ensure_ascii=False)[:120]
        _emit(f"{e.get('ts', '?')[:19]}  {e.get('component', '?'):8}  {e.get('action', '?'):18}  {details}")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    engine = open_engine()
    data = engine.store.load_chains()
    cid = args.chain_id
    if cid in data.get("chains", {}):
        del data["chains"][cid]
        engine.store.save_chains(data)
        _emit(f"Forgot {cid}")
        return 0
    _emit(f"Unknown chain id: {cid}")
    return 1


def cmd_grow(args: argparse.Namespace) -> int:
    engine = open_engine()
    summary = PatternGrower(engine.store, engine.embedder).grow()
    _emit(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_mine(args: argparse.Namespace) -> int:
    engine = open_engine()
    summary = PrincipleMiner(engine.store, engine.embedder).mine()
    _emit(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .adapters.mcp_server import PainMemoryServer

    PainMemoryServer().serve()
    return 0


def cmd_install_hooks(args: argparse.Namespace) -> int:
    """Write Claude Code integration: MCP registration is preferred; hooks
    (stdout injection) as fallback for hosts without MCP."""
    from .adapters.claude_code import HOOK_SETTINGS_SNIPPET

    if args.claude_dir:
        settings_path = Path(args.claude_dir).expanduser() / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings = {}
        if settings_path.exists():
            try:
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
            except Exception:
                settings = {}
        hooks = settings.get("hooks", {})
        hooks.setdefault("PostToolUse", [])
        hooks.setdefault("UserPromptSubmit", [])
        if not any(
            "painmemory" in json.dumps(h)
            for h in hooks.get("PostToolUse", [])
        ):
            hooks["PostToolUse"].extend(HOOK_SETTINGS_SNIPPET["hooks"]["PostToolUse"])
            hooks["UserPromptSubmit"].extend(
                HOOK_SETTINGS_SNIPPET["hooks"]["UserPromptSubmit"]
            )
        settings["hooks"] = hooks
        settings_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _emit(f"Wrote hooks to {settings_path}")
    else:
        _emit("Add to your MCP client (recommended):")
        _emit("  claude mcp add pain-memory -- pain-memory-mcp")
        _emit("")
        _emit("Or hooks-only, in .claude/settings.json:")
        _emit(json.dumps(HOOK_SETTINGS_SNIPPET, indent=2))
        _emit("")
        _emit("(re-run with --claude-dir ~/.claude to write it automatically)")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = Config.load()
    _emit(f"config file: {find_config_file() or '(none, using defaults)'}")
    _emit(cfg.to_json())
    _emit(f"store_dir: {cfg.store_dir()}")
    return 0


def cmd_train_head(args: argparse.Namespace) -> int:
    """Train the LLM-free vector head.

    Sources, combined: accumulated judge verdicts (head_training.jsonl in the
    store) + optional --bootstrap corpus jsonl (labels derived from the
    pre-filter). Requires an embedding backend that matches the head's dim.
    """
    import numpy as np

    from .head import VectorHead, load_training_samples
    from .prefilter import has_error_signal
    from .types import Observation

    engine = open_engine()
    texts, labels = load_training_samples(engine.store.dir)

    if args.bootstrap:
        path = Path(args.bootstrap)
        n0 = len(texts)
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "label" in r:
                texts.append(str(r.get("text", "")))
                labels.append(int(r["label"]))
                continue
            obs = Observation(
                tool=str(r.get("tool", "?")),
                command=str(r.get("command", "")),
                output=str(r.get("output", "")),
                exit_code=int(r.get("exit_code", 0) or 0),
                stderr=str(r.get("stderr", "")),
            )
            texts.append(obs.state_text())
            labels.append(1 if has_error_signal(obs) else 0)
        _emit(f"bootstrapped {len(texts) - n0} samples from {path.name}")

    if len(texts) < 20 or len(set(labels)) < 2:
        _emit(f"not enough labeled samples ({len(texts)}, need >=20 of both classes) — "
              f"use the agent normally; judge verdicts accumulate automatically")
        return 1

    # The confident-problem band needs REAL labels: bootstrap labels come
    # from the pre-filter, which by construction cannot see silent failures.
    # Open the band only after enough genuine judge verdicts accumulate.
    judge_verdicts = sum(
        1 for line in (engine.store.dir / "head_training.jsonl").read_text(
            encoding="utf-8").splitlines()
        if '"source": "judge"' in line or '"source":"judge"' in line
    ) if (engine.store.dir / "head_training.jsonl").exists() else 0
    enable_high = judge_verdicts >= 50

    vecs = engine.embedder.embed_batch(texts)
    labels_arr = np.array(labels)
    head, metrics = VectorHead.train(vecs, labels_arr, engine.store.dir,
                                     enable_high_band=enable_high)
    head.save(engine.store.dir)
    _emit(f"trained head on {metrics['n_train']} samples "
          f"(dim={head.dim}, band=[{head.low}, {head.high}])")
    _emit(f"judge-verdict samples: {judge_verdicts} "
          f"({'>=50: confident-problem band ENABLED' if enable_high else '<50: veto-only mode — band opens after 50 real verdicts'})")
    _emit(f"holdout: {metrics['holdout']}")
    _emit(f"saved {engine.store.dir / 'head.json'} — judge gating is now active")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pain-memory",
        description="Agents that remember their failures and stop repeating them.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create the memory store (optionally load seeds)")
    s.add_argument("--with-seeds", action="store_true", help="load built-in seed memories")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("exec", help="run any command with pain detection")
    s.add_argument("command", nargs="+")
    s.add_argument("--no-judge", action="store_true", help="disable LLM judging of new failures")
    s.set_defaults(fn=cmd_exec)

    sub.add_parser("check", help="check a tool result from stdin JSON").set_defaults(fn=cmd_check)

    s = sub.add_parser("retrieve", help="task-entry retrieval")
    s.add_argument("query")
    s.set_defaults(fn=cmd_retrieve)

    s = sub.add_parser("report", help="record + judge an explicit failure")
    s.add_argument("--tool", default="?")
    s.add_argument("--command", default="")
    s.add_argument("--output", default="")
    s.add_argument("--stderr", default="")
    s.add_argument("--exit-code", type=int, default=1)
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("add", help="add a verified memory manually")
    s.add_argument("summary", help="WHAT the problem is")
    s.add_argument("workaround", help="HOW it is solved")
    s.add_argument("--context", default="", help="WHY / root cause")
    s.add_argument("--tags", nargs="*", default=[])
    s.add_argument("--severity", default="P1", choices=["P0", "P1", "P2"])
    s.set_defaults(fn=cmd_add)

    sub.add_parser("list", help="list memory chains").set_defaults(fn=cmd_list)
    sub.add_parser("stats", help="store statistics").set_defaults(fn=cmd_stats)
    s = sub.add_parser("log", help="recent activity")
    s.add_argument("-n", type=int, default=30)
    s.set_defaults(fn=cmd_log)

    s = sub.add_parser("forget", help="delete a memory chain")
    s.add_argument("chain_id")
    s.set_defaults(fn=cmd_forget)

    sub.add_parser("grow", help="Layer 2: cluster chains into pattern rules").set_defaults(fn=cmd_grow)
    sub.add_parser("mine", help="Layer 3: distill rules into principles").set_defaults(fn=cmd_mine)

    s = sub.add_parser("train-head", help="train the LLM-free vector judgment head")
    s.add_argument("--bootstrap", default=None, metavar="JSONL",
                   help="bootstrap from a corpus jsonl (trace_parse output)")
    s.set_defaults(fn=cmd_train_head)

    sub.add_parser("mcp", help="run the MCP server on stdio").set_defaults(fn=cmd_mcp)

    s = sub.add_parser("install-hooks", help="Claude Code integration setup")
    s.add_argument("--claude-dir", default=None, help="e.g. ~/.claude to write settings.json")
    s.set_defaults(fn=cmd_install_hooks)

    sub.add_parser("config", help="show resolved configuration").set_defaults(fn=cmd_config)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
