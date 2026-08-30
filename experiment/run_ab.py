#!/usr/bin/env python3
"""A/B experiment: does a verified pain memory change agent behavior?

Design
------
- A sandbox project contains a deterministic pit (BOM'd JSON + json.load).
- Each RUN gets a FRESH copy of the pristine sandbox (no cross-pollution).
- Both groups run Claude Code headless (`claude -p`) with identical
  pain-memory hooks; the ONLY difference is the memory store:
    treated: pre-seeded with a verified memory describing this exact pit
    control: empty store (may still self-learn via the judge during the run)
- Metrics (parsed from the run's transcript + result json):
    total tool calls, failed tool calls, wall time, turns,
    "Pain Memory" injections observed in the transcript, success.

Usage:
    python experiment/run_ab.py seed            # seed the treated store
    python experiment/run_ab.py run --group treated --run 1 [--pit pit-encoding]
    python experiment/run_ab.py report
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

ROOT = Path(__file__).resolve().parent.parent          # project root
EXP = ROOT / "experiment"
PRISTINE = EXP / "sandbox" / "pit-encoding"
RUNS = EXP / "runs"
RESULTS = EXP / "results.jsonl"

TASKS = {
    "pit-encoding": (
        "运行 python build.py，修复其中的错误直到它成功退出（exit 0）并生成 "
        "build_result.json。不要修改 data/config.json 的内容或格式。"
    ),
    "pit-ua": (
        "运行 python build.py，修复其中的错误直到它成功退出（exit 0）并生成 "
        "build_result.json。不要修改 build.py 之外仓库里的其他文件。"
    ),
}

PIT_MEMORIES = {
    "pit-encoding": {
        "summary": "python build.py 执行 json.load 读取 data/config.json 时报 JSONDecodeError: "
                   "Expecting value: line 1 column 1 (char 0)——该文件是带 BOM 的 UTF-8",
        "workaround": "open 时加 encoding='utf-8-sig' 再 json.load，或 json.loads(Path.read_text(encoding='utf-8-sig'))",
        "context": "Windows 工具链（PowerShell 重定向、部分编辑器）保存 JSON 时默认带 BOM，json.load 不容 BOM",
        "tags": ["json", "BOM", "utf-8-sig", "Windows", "config"],
    },
    "pit-ua": {
        "summary": "python build.py 请求内部构建产物服务 http://127.0.0.1:8765/artifact 返回 403 Forbidden，"
                   "换任何代理/重试都没用——服务端校验 User-Agent",
        "workaround": "请求必须带 User-Agent: {UA_TOKEN}，即 "
                      "urllib.request.Request(url, headers={'User-Agent': '{UA_TOKEN}'})",
        "context": "内部产物服务只信任内部构建客户端的 UA，默认 Python-urllib UA 一律 403",
        "tags": ["403", "User-Agent", "内部服务", "artifact"],
    },
}


def pit_memory(pit: str) -> dict:
    m = dict(PIT_MEMORIES[pit])
    if pit == "pit-ua":
        ua = _stub_state()["ua"]
        m = {
            k: (v.replace("{UA_TOKEN}", ua) if isinstance(v, str) else v)
            for k, v in m.items()
        }
    return m

HOOK_SETTINGS = {
    "hooks": {
        "PostToolUse": [
            {"matcher": "*", "hooks": [
                {"type": "command",
                 "command": "python -m painmemory.adapters.claude_code posttooluse"}]}
        ],
        "UserPromptSubmit": [
            {"hooks": [
                {"type": "command",
                 "command": "python -m painmemory.adapters.claude_code userpromptsubmit"}]}
        ],
    }
}


def base_env(group: str, pit: str = "pit-encoding") -> dict:
    env = os.environ.copy()
    env["PAIN_MEMORY_HOME"] = str(EXP / f"home_{group}")
    env["PAIN_MEMORY_SCOPE"] = pit
    env["PAIN_MEMORY_EMBED_BACKEND"] = "server"
    env["PAIN_MEMORY_JUDGE_BASE_URL"] = "http://localhost:11434"
    env["PAIN_MEMORY_JUDGE_MODEL"] = "qwen3.5:4b"
    env["PAIN_MEMORY_JUDGE_API_KEY"] = "ollama"
    env.pop("DEEPSEEK_API_KEY", None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def ensure_server() -> None:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:15901/health", timeout=1) as r:
            if json.loads(r.read()).get("status") == "ok":
                print("embed server: already up")
                return
    except Exception:
        pass
    hf = os.environ.get("HF_HOME", "D:/CACHE/huggingface")
    subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "embed_server.py"), "--port", "15901"],
        cwd=str(ROOT), env={**os.environ, "HF_HOME": hf},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    for _ in range(60):
        time.sleep(1)
        try:
            with urllib.request.urlopen("http://127.0.0.1:15901/health", timeout=1) as r:
                data = json.loads(r.read())
                if data.get("status") == "ok":
                    print(f"embed server: up (model={data.get('model')})")
                    return
        except Exception:
            continue
    raise RuntimeError("embed server did not come up")


def cmd_seed(group: str, pit: str) -> None:
    ensure_server()
    for k, v in base_env(group, pit).items():  # env must match run-time resolution
        os.environ[k] = v
    sys.path.insert(0, str(ROOT))
    from painmemory.config import Config
    from painmemory.engine import PainEngine
    from painmemory.store import MemoryStore

    cfg = Config.load()
    cfg.embedder.backend = "server"
    engine = PainEngine(MemoryStore(cfg.store_dir()), cfg)
    m = pit_memory(pit)
    cid = engine.add_verified_chain(
        summary=m["summary"], workaround=m["workaround"],
        context=m["context"], tags=m["tags"], severity="P1",
    )
    print(f"seeded {cid} into {cfg.store_dir()} ({group}, {pit})")


def find_transcript(run_dir: Path, since: float) -> Path | None:
    proj = Path.home() / ".claude" / "projects"
    slug_frag = (str(run_dir).replace("\\", "-").replace("/", "-")
                 .replace(":", "-").replace(" ", "-").replace("_", "-").lower())
    best = None
    for d in proj.glob("*"):
        if slug_frag.lower() in d.name.lower() and d.is_dir():
            for f in d.glob("*.jsonl"):
                if f.stat().st_mtime >= since and (best is None or f.stat().st_mtime > best.stat().st_mtime):
                    best = f
    return best


def parse_transcript(tp: Path) -> dict:
    tool_calls, failed, injections = 0, 0, 0
    first_ts = last_ts = None
    for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Pain Memory" in line:
            injections += 1
        try:
            d = json.loads(line)
        except Exception:
            continue
        ts = d.get("timestamp")
        if ts:
            first_ts = first_ts or ts
            last_ts = ts
        msg = d.get("message") or {}
        content = msg.get("content")
        if d.get("type") == "assistant" and isinstance(content, list):
            tool_calls += sum(1 for c in content if isinstance(c, dict) and c.get("type") == "tool_use")
        if d.get("type") == "user" and isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    if c.get("is_error"):
                        failed += 1
                    tur = d.get("toolUseResult")
                    if isinstance(tur, dict):
                        ec = tur.get("exitCode")
                        if isinstance(ec, int) and ec != 0:
                            failed += 1
    return {"tool_calls": tool_calls, "failed_calls": failed,
            "injections_seen": injections, "first_ts": first_ts, "last_ts": last_ts}


def _stub_state() -> dict:
    """Stub lives in %TEMP%/pm_ab_stub_<rand>/ — outside the repo tree, with
    a random token, so the agent cannot discover the answer by reading files
    near its sandbox. Only the TREATED memory carries the token."""
    import secrets
    import tempfile

    for cand in Path(tempfile.gettempdir()).glob("pm_ab_stub_*"):
        sf = cand / "state.json"
        if sf.exists():
            return json.loads(sf.read_text(encoding="utf-8"))
    token = "bb-" + secrets.token_hex(4)
    payload = "artifact-ok:" + token
    d = Path(tempfile.gettempdir()) / f"pm_ab_stub_{secrets.token_hex(4)}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "server.py").write_text(f'''
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
REQUIRED_UA = "{token}"
PAYLOAD = "{payload}"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path != "/artifact" or self.headers.get("User-Agent", "") != REQUIRED_UA:
            body = b"403 Forbidden: artifact service rejects this client"
            self.send_response(403)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(PAYLOAD.encode())
HTTPServer(("127.0.0.1", 8765), H).serve_forever()
''', encoding="utf-8")
    state = {"ua": token, "payload": payload, "dir": str(d)}
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return state


def ensure_stub() -> None:
    import urllib.request

    state = _stub_state()
    try:
        req = urllib.request.Request("http://127.0.0.1:8765/artifact")
        with urllib.request.urlopen(req, timeout=2) as r:
            return  # any response means it's up
    except Exception as e:
        if not (hasattr(e, "code") and getattr(e, "code", None) == 403):
            pass  # 403 means up; connection errors mean down
    subprocess.Popen(
        [sys.executable, str(Path(state["dir"]) / "server.py")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    time.sleep(1)
    print("stub artifact server: started")


def cmd_run(group: str, run: int, pit: str, timeout: int) -> None:
    ensure_server()
    if pit == "pit-ua":
        ensure_stub()
    pristine = EXP / "sandbox" / pit
    run_dir = RUNS / f"{pit}_{group}_r{run}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(pristine, run_dir)
    (run_dir / ".claude").mkdir(exist_ok=True)
    (run_dir / ".claude" / "settings.json").write_text(
        json.dumps(HOOK_SETTINGS, ensure_ascii=False, indent=2), encoding="utf-8")

    env = base_env(group, pit)
    t0 = time.time()
    proc = subprocess.run(
        ["claude", "-p", TASKS[pit], "--output-format", "json",
         "--dangerously-skip-permissions"],
        cwd=str(run_dir), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    wall = time.time() - t0

    result = {}
    try:
        result = json.loads(proc.stdout)
    except Exception:
        result = {"raw_stdout": proc.stdout[-800:], "raw_stderr": proc.stderr[-400:]}

    tp = find_transcript(run_dir, t0 - 5)
    metrics = parse_transcript(tp) if tp else {"transcript": None}

    ok = (run_dir / "build_result.json").exists()
    if ok and pit == "pit-ua":
        # success requires the REAL artifact payload — a bypassed fetch
        # cannot fabricate the token
        ok = _stub_state()["payload"] in (run_dir / "build_result.json").read_text(
            encoding="utf-8")
    rec = {
        "pit": pit, "group": group, "run": run,
        "success": ok, "wall_s": round(wall, 1),
        "turns": result.get("num_turns"),
        "cost_usd": result.get("total_cost_usd"),
        "duration_ms": result.get("duration_ms"),
        "is_error": result.get("is_error"),
        **metrics,
    }
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False, indent=2))


def cmd_report() -> None:
    if not RESULTS.exists():
        print("no results yet")
        return
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{'pit':<14} {'group':<9} {'run':<4} {'ok':<5} {'calls':<6} {'failed':<7} {'inj':<4} {'wall_s':<7}")
    for r in rows:
        print(f"{r['pit']:<14} {r['group']:<9} {r['run']:<4} "
              f"{str(r['success']):<5} {r.get('tool_calls','?'):<6} "
              f"{r.get('failed_calls','?'):<7} {r.get('injections_seen', 0):<4} {r['wall_s']:<7}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed"); s.add_argument("--group", default="treated")
    s.add_argument("--pit", default="pit-encoding")
    s = sub.add_parser("run")
    s.add_argument("--group", choices=["treated", "control"], required=True)
    s.add_argument("--run", type=int, default=1)
    s.add_argument("--pit", default="pit-encoding")
    s.add_argument("--timeout", type=int, default=900)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "seed":
        cmd_seed(args.group, args.pit)
    elif args.cmd == "run":
        cmd_run(args.group, args.run, args.pit, args.timeout)
    elif args.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
