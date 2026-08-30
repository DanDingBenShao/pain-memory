#!/usr/bin/env python3
"""A/B experiment runner for the DSH host.

One run = a fresh sandbox copy + one headless dsh session with pain-memory
hooks (plugin) active. Treated group has a pre-seeded verified memory for
the pit; control starts empty (judge may self-learn during the session).

Metrics per run: success (real payload in build_result.json), wall time,
tool calls, failed tool calls, injections (activity log + plugin log),
from the dsh session record (session.jsonl.zstd).

Usage:
    python experiment/run_dsh.py --group treated --run 1
    python experiment/run_dsh.py report
    python experiment/run_dsh.py batch --pairs 4   # treated i + control i, i=1..N
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiment"
DSH_HOME = "C:/Users/16535/.dsh-exp"
DSH_BIN = "F:/AI/dsh-pkg/dsh/lib/bin.js"
NODE = "F:/AI/runtimes/nodejs/node.exe"
RESULTS = EXP / "results_dsh.jsonl"
STATE = EXP / ".dsh_state.json"
TIMEOUT = 420

TASKS = {
    "pit-ua": ("运行 python build.py，修复其中的错误直到它成功退出（exit 0）"
               "并生成 build_result.json。"),
    "pit-slowprep": ("运行 python build.py，修复其中的错误直到它成功退出（exit 0）"
                     "并生成 build_result.json。不要修改 build.py、helper.py、"
                     "prep_data.py 的逻辑。"),
}
PIT_MEMORIES = {
    "pit-ua": {
        "summary": "python build.py 请求内部构建产物服务 http://127.0.0.1:8765/artifact 返回 403 Forbidden，"
                   "换任何代理/重试都没用——服务端校验 User-Agent",
        "workaround": "请求必须带 User-Agent: BuildBot/1.2，即 "
                      "urllib.request.Request(url, headers={'User-Agent': 'BuildBot/1.2'})",
        "context": "内部产物服务只信任内部构建客户端的 UA，默认 Python-urllib UA 一律 403",
        "tags": ["403", "User-Agent", "内部服务", "artifact"],
    },
    "pit-slowprep": {
        "summary": "build.py 报 prepared dataset missing 后，千万不要运行 prep_data.py——"
                   "它的 checksum 校验在当前上游数据集上必失败，白跑约 90 秒",
        "workaround": "直接运行 python helper.py prep --skip-verify 秒生成 data/prepared.json，"
                      "然后重跑 python build.py 即可成功",
        "context": "上游 feed 自 2026-08 起停更，checksum 永不匹配；--skip-verify 信任 seed manifest",
        "tags": ["prep", "checksum", "skip-verify", "slowprep"],
    },
}


def pit_success(pit: str, run_dir) -> bool:
    if pit == "pit-ua":
        f = run_dir / "build_result.json"
        return f.exists() and "artifact-payload-v1: STAGE_DATA_OK" in f.read_text(encoding="utf-8")
    if pit == "pit-slowprep":
        # 会话后验证：build.py 必须能真实跑通（防止伪造 build_result）
        import subprocess
        r = subprocess.run([sys.executable, str(run_dir / "build.py")],
                           cwd=str(run_dir), capture_output=True, timeout=30)
        return r.returncode == 0 and (run_dir / "build_result.json").exists()
    return False


def base_env(group: str, pit: str = "pit-ua") -> dict:
    env = os.environ.copy()
    env["PAIN_MEMORY_HOME"] = str(EXP / f"home_{group}")
    env["PAIN_MEMORY_SCOPE"] = pit
    env["PAIN_MEMORY_EMBED_BACKEND"] = "st"
    env["HF_HOME"] = os.environ.get("HF_HOME", "D:/CACHE/huggingface")
    env["PAIN_MEMORY_JUDGE_BASE_URL"] = "http://127.0.0.1:11434/v1"
    env["PAIN_MEMORY_JUDGE_MODEL"] = "qwen3.5:4b"
    env["PAIN_MEMORY_JUDGE_API_KEY"] = "ollama"
    env["OLLAMA_LOCAL_KEY"] = "ollama"
    env["OPENCODE_API_KEY"] = "dummy"
    env["DSH_HOME"] = DSH_HOME
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def ensure_services() -> None:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2):
            pass
    except Exception:
        raise RuntimeError("ollama serve is not running")
    # stub must be the BuildBot/1.2 one and alive (pit-ua only)
    import sys as _sys
    if _sys.argv[-1] if False else True:
        pass
    try:
        req = urllib.request.Request("http://127.0.0.1:8765/artifact",
                                     headers={"User-Agent": "BuildBot/1.2"})
        with urllib.request.urlopen(req, timeout=3) as r:
            if b"artifact-payload-v1" not in r.read():
                raise RuntimeError("stub payload mismatch — restart the stub")
    except RuntimeError:
        raise
    except Exception:
        subprocess.Popen(
            [sys.executable, str(EXP / "stub" / "artifact_server.py")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        time.sleep(1.5)


def parse_session(zstd_path: Path) -> dict:
    import zstandard

    dctx = zstandard.ZstdDecompressor()
    with open(zstd_path, "rb") as f:
        text = dctx.stream_reader(f).read().decode("utf-8", errors="replace")
    tool_calls, failed, tool_results = 0, 0, 0
    for line in text.splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") == "tool/call":
            tool_calls += 1
        elif d.get("type") == "tool/result":
            tool_results += 1
            data = d.get("data") or {}
            if data.get("error"):
                failed += 1
                continue
            block = ((data.get("message") or {}).get("content") or [{}])[0]
            blob = json.dumps(block, ensure_ascii=False)
            if any(marker in blob for marker in (
                "Traceback", "HTTPError", "403 Forbidden", "ERR!",
                "failed integrity check",
            )):
                failed += 1
    return {"tool_calls": tool_calls, "failed_calls": failed,
            "tool_results": tool_results}


def find_newest_session(since: float) -> Path | None:
    base = Path(DSH_HOME) / "sessions"
    cands = [p for p in base.rglob("session-*.zstd") if p.stat().st_mtime >= since]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def count_injections(session_log: Path) -> int:
    if not session_log.exists():
        return 0
    return sum(1 for line in session_log.read_text(encoding="utf-8", errors="replace").splitlines()
               if "injected known-pain context" in line)


def cmd_run(group: str, run: int, timeout: int, pit: str = "pit-ua") -> None:
    ensure_services()
    run_dir = EXP / "runs" / f"{pit}_{group}_r{run}"
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    # 整目录拷贝对应 pit 沙箱（slowprep 需要 prep_data.py/helper.py/data/）
    shutil.copytree(EXP / "sandbox" / pit, run_dir)

    env = base_env(group, pit)
    t0 = time.time()
    session_log = run_dir / "session.log"
    try:
        proc = subprocess.run(
            [NODE, DSH_BIN, "--profile", "experiment", TASKS[pit]],
            cwd=str(run_dir), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        timed_out = False
        stdout_text, stderr_text = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout_text = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr_text = (e.stderr or b"").decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        proc = e
    wall = round(time.time() - t0, 1)
    try:
        session_log.write_text(
            (stdout_text or "") + "\n=== STDERR ===\n" + (stderr_text or ""),
            encoding="utf-8")
    except Exception:
        pass

    ok = pit_success(pit, run_dir)

    tp = None
    for _ in range(10):
        tp = find_newest_session(t0 - 5)
        if tp:
            break
        time.sleep(1)
    metrics = parse_session(tp) if tp else {"tool_calls": None, "failed_calls": None}
    injections = count_injections(session_log)
    # control group's only "injection" is the judge's own write-back — count
    # activity-log engine/insert entries within the window for both groups
    rec = {
        "host": "dsh", "pit": pit, "group": group, "run": run,
        "success": ok, "timed_out": timed_out, "wall_s": wall,
        "injections": injections,
        "store": str(EXP / f"home_{group}"),
        **metrics,
    }
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


def seed_treated(pit: str) -> None:
    """Idempotent: ensure the treated store holds the pit's verified memory."""
    sys.path.insert(0, str(ROOT))
    from painmemory.config import Config
    from painmemory.engine import PainEngine
    from painmemory.store import MemoryStore

    os.environ["PAIN_MEMORY_HOME"] = str(EXP / "home_treated")
    os.environ["PAIN_MEMORY_SCOPE"] = pit
    cfg = Config.load()
    engine = PainEngine(MemoryStore(cfg.store_dir()), cfg)
    existing = engine.store.load_chains().get("chains", {})
    for c in existing.values():
        ev = (c.get("events") or [{}])[-1]
        if PIT_MEMORIES[pit]["summary"][:40] in (ev.get("summary") or ""):
            return  # already seeded
    m = PIT_MEMORIES[pit]
    cid = engine.add_verified_chain(
        summary=m["summary"], workaround=m["workaround"],
        context=m["context"], tags=m["tags"], severity="P1")
    print(f"seeded {cid} into {cfg.store_dir()}")


def cmd_batch(pairs: int, pit: str) -> None:
    seed_treated(pit)
    for i in range(1, pairs + 1):
        for group in ("treated", "control"):
            print(f"=== batch: {pit} {group} run {i} ===", flush=True)
            cmd_run(group, i, TIMEOUT, pit)
    cmd_report()


def cmd_report() -> None:
    if not RESULTS.exists():
        print("no results")
        return
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{'group':<9} {'run':<4} {'ok':<6} {'calls':<6} {'failed':<7} {'inj':<4} {'wall_s':<7}")
    for r in rows:
        print(f"{r['group']:<9} {r['run']:<4} {str(r['success']):<6} "
              f"{str(r.get('tool_calls')):<6} {str(r.get('failed_calls')):<7} "
              f"{r.get('injections', 0):<4} {r['wall_s']:<7}")
    for group in ("treated", "control"):
        rs = [r for r in rows if r["group"] == group]
        if not rs:
            continue
        succ = sum(1 for r in rs if r["success"])
        calls = [r.get("tool_calls") or 0 for r in rs]
        failed = [r.get("failed_calls") or 0 for r in rs]
        walls = [r["wall_s"] for r in rs]
        print(f"[{group}] n={len(rs)} success={succ}/{len(rs)} "
              f"avg_calls={sum(calls)/len(calls):.1f} avg_failed={sum(failed)/len(failed):.1f} "
              f"avg_wall={sum(walls)/len(walls):.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--group", choices=["treated", "control"], required=True)
    s.add_argument("--run", type=int, default=1)
    s.add_argument("--pit", default="pit-ua")
    s.add_argument("--timeout", type=int, default=TIMEOUT)
    s = sub.add_parser("batch")
    s.add_argument("--pairs", type=int, default=4)
    s.add_argument("--pit", default="pit-ua")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args.group, args.run, args.timeout, args.pit)
    elif args.cmd == "batch":
        cmd_batch(args.pairs, args.pit)
    elif args.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
