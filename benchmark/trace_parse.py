#!/usr/bin/env python3
"""Extract a real tool-call corpus from local Claude Code session transcripts.

Reads ~/.claude/projects/**/*.jsonl, pairs tool_use blocks with their
tool_result lines, and writes compact observations to
benchmark/trace_corpus.jsonl:

    {"file": ..., "tool": "Bash", "command": "...", "output": "...",
     "exit_code": 0, "stderr": "..."}

Resumable: processed files (path + mtime) are tracked in
benchmark/.trace_state.json; re-runs skip them. Bounded by --max-files so a
full 600MB corpus can be ingested in several small runs.

The corpus contains personal paths/commands — it stays local and is
gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECTS = Path.home() / ".claude" / "projects"
CORPUS = Path(__file__).parent / "trace_corpus.jsonl"
STATE = Path(__file__).parent / ".trace_state.json"

MAX_CMD = 300
MAX_OUT = 1500
MAX_ERR = 500


def command_text(inp: dict) -> str:
    for key in ("command", "file_path", "pattern", "url", "query", "description", "prompt"):
        if inp.get(key):
            return str(inp[key])
    return json.dumps(inp, ensure_ascii=False)[:MAX_CMD]


def result_fields(content, tool_use_result: dict) -> tuple[str, int, str]:
    """(output, exit_code, stderr) from a tool_result payload."""
    output = ""
    if isinstance(content, str):
        output = content
    elif isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                parts.append(str(c.get("text", "")))
        output = "\n".join(parts)
    exit_code, stderr = 0, ""
    if isinstance(tool_use_result, dict):
        if "stdout" in tool_use_result or "stderr" in tool_use_result:
            stderr = str(tool_use_result.get("stderr", "") or "")
            output = str(tool_use_result.get("stdout", "") or "") or output
        ec = tool_use_result.get("exitCode")
        if isinstance(ec, int):
            exit_code = ec
        if tool_use_result.get("interrupted"):
            exit_code = exit_code or 130
        if tool_use_result.get("is_error") or tool_use_result.get("isError"):
            exit_code = exit_code or 1
    return output[:MAX_OUT], exit_code, stderr[:MAX_ERR]


def parse_file(path: Path) -> int:
    """Parse one transcript; return number of observations emitted."""
    pending: dict[str, tuple[str, str]] = {}  # tool_use_id -> (tool, command)
    out = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return 0
    with open(CORPUS, "a", encoding="utf-8") as f:
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            msg = d.get("message") or {}
            content = msg.get("content")
            if d.get("type") == "assistant" and isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "tool_use":
                        tid = c.get("id")
                        if tid:
                            inp = c.get("input") or {}
                            pending[tid] = (
                                str(c.get("name", "?")),
                                command_text(inp if isinstance(inp, dict) else {})[:MAX_CMD],
                            )
            elif d.get("type") == "user" and isinstance(content, list):
                tur = d.get("toolUseResult")
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "tool_result":
                        tid = c.get("tool_use_id")
                        if tid not in pending:
                            continue
                        tool, command = pending.pop(tid)
                        output, exit_code, stderr = result_fields(
                            c.get("content"), tur if isinstance(tur, dict) else {}
                        )
                        rec = {
                            "file": path.name,
                            "tool": tool,
                            "command": command,
                            "output": output,
                            "exit_code": exit_code,
                            "stderr": stderr,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=40, help="max new files this run")
    args = ap.parse_args()

    if not PROJECTS.exists():
        print(f"no transcripts at {PROJECTS}")
        return

    state: dict[str, float] = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    files = sorted(PROJECTS.rglob("*.jsonl"))
    todo = [p for p in files if state.get(str(p)) != p.stat().st_mtime][: args.max_files]

    total_new, total_calls, tools = 0, 0, {}
    for p in todo:
        n = parse_file(p)
        state[str(p)] = p.stat().st_mtime
        total_new += 1
        total_calls += n
        if total_calls and total_new % 10 == 0:
            print(f"  ... {total_new} files, {total_calls} calls so far")

    STATE.write_text(json.dumps(state), encoding="utf-8")

    # counts by tool over the whole corpus (cheap: read only the tool field)
    if CORPUS.exists():
        for line in CORPUS.read_text(encoding="utf-8").splitlines():
            try:
                tools[json.loads(line)["tool"]] = tools.get(json.loads(line)["tool"], 0) + 1
            except Exception:
                continue

    print(f"\nthis run : {total_new} new files, {total_calls} tool calls")
    print(f"corpus   : {sum(tools.values())} calls total -> {CORPUS.name}")
    top = sorted(tools.items(), key=lambda kv: -kv[1])[:10]
    print("top tools:", ", ".join(f"{k}:{v}" for k, v in top))


if __name__ == "__main__":
    main()
