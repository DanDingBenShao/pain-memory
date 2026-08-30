"""Universal adapter — wrap any command, in any shell, for any agent.

    pm exec -- npm run build
    pm exec -- python train.py --epochs 3

Runs the command, captures exit code / stderr, feeds the engine, prints any
injection to **stderr** (keeping stdout pipe-clean), and exits with the
command's own exit code. Works for humans in a terminal, for CI, and for
agents that can only run shell commands.

Related conveniences:

- ``pm check`` reads a tool result from stdin JSON (any host can do this)
- ``pm report`` records + judges a failure explicitly
"""

from __future__ import annotations

import json
import subprocess
import sys

from ..engine import open_engine
from ..types import Observation


def run_command(cmd: list[str], auto_judge: bool = True) -> int:
    """Run ``cmd``, check pain memory, propagate the exit code."""
    if not cmd:
        print("usage: pm exec -- <command> [args...]", file=sys.stderr)
        return 2

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except FileNotFoundError:
        print(f"pm: command not found: {cmd[0]}", file=sys.stderr)
        return 127

    # Echo captured output so the caller sees what the command produced
    if stdout:
        sys.stdout.write(stdout if stdout.endswith("\n") else stdout + "\n")
    if stderr:
        sys.stderr.write(stderr if stderr.endswith("\n") else stderr + "\n")

    obs = Observation(
        tool=cmd[0],
        command=" ".join(cmd)[:300],
        output=stdout[:1000],
        exit_code=code,
        stderr=stderr[:1000],
    )
    try:
        engine = open_engine()
        injection = engine.check(obs, auto_judge=auto_judge)
        if injection:
            sys.stderr.write(injection.text + "\n")
    except Exception:
        pass

    return code


def check_stdin_json(raw_output: bool = False) -> int:
    """``pm check`` — read a JSON tool result on stdin, print injection.

    Accepted fields: tool/command, output/result/stdout, exit_code/exitCode,
    stderr. Any harness able to emit one JSON line can integrate.
    With ``raw_output=True`` (machine interface used by the DSH plugin) the
    result is printed as ``{"inject": "<text>" | null}`` instead of the
    human-readable block.

    Success capture (backward-compatible extension): a payload carrying
    ``"success": true`` (alias ``"success_report": true``) routes to
    :meth:`~painmemory.engine.PainEngine.report_success` instead of ``check``
    — a previously-failing context that now exits 0 records its confirmed
    workaround. Success captures print no text (nothing to inject back).
    """
    try:
        raw = sys.stdin.read().strip()
        data = json.loads(raw) if raw else {}
    except Exception:
        data = {}
    obs = Observation(
        tool=str(data.get("tool") or data.get("tool_name") or data.get("command", "?"))[:100],
        command=str(data.get("command") or data.get("input", ""))[:300],
        output=str(data.get("output") or data.get("result") or data.get("stdout", ""))[:4000],
        exit_code=int(data.get("exit_code") or data.get("exitCode") or 0),
        stderr=str(data.get("stderr", ""))[:1000],
    )
    engine = open_engine()
    is_success = (
        str(data.get("success", "")).strip().lower() == "true"
        or str(data.get("success_report", "")).strip().lower() == "true"
    )
    if is_success:
        engine.report_success(obs, cwd=data.get("cwd"))
        if raw_output:
            sys.stdout.write(json.dumps({"inject": None}))
        return 0
    injection = engine.check(obs, cwd=data.get("cwd"))
    if raw_output:
        sys.stdout.write(json.dumps({"inject": injection.text if injection else None}))
        return 0
    if injection:
        sys.stdout.write(injection.text + "\n")
    return 0


if __name__ == "__main__":  # machine interface: payload JSON on stdin → {"inject": ...}
    check_stdin_json(raw_output=True)
