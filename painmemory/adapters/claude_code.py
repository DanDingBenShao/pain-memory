"""Claude Code adapter — PostToolUse / UserPromptSubmit hooks.

Claude Code fires hooks with a JSON document on stdin and injects hook
stdout into the conversation (PostToolUse → next-turn context,
UserPromptSubmit → pre-task context). This adapter parses that schema,
feeds the engine, and prints the injection block.

Setup (see ``pm install-hooks`` which prints/installs this for you):

    claude mcp add pain-memory -- pain-memory-mcp
    # or, hooks-only, no MCP:
    #   .claude/settings.json → hooks.PostToolUse / UserPromptSubmit
    #   command: python -m painmemory.adapters.claude_code posttooluse
"""

from __future__ import annotations

import json
import os
import re
import sys

from ..engine import open_engine
from ..types import Observation

# Tools that never carry meaningful pain signals (Claude Code specific).
SKIP_TOOLS = {
    "TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "TaskOutput",
    "CronCreate", "CronList", "CronDelete", "ScheduleWakeup",
    "EnterPlanMode", "ExitPlanMode", "EnterWorktree", "ExitWorktree",
    "Skill", "Glob", "Grep", "Write", "Edit", "Read", "NotebookEdit",
}

_STDERR_STRIP = [r"Shell cwd was reset to", r"returnCodeInterpretation"]


def _read_stdin_json() -> dict:
    try:
        raw = sys.stdin.read().strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def _clean(s: str) -> str:
    """Drop surrogates that crash stdout encoding on Windows."""
    if not s:
        return ""
    try:
        return s.encode("utf-8", errors="surrogateescape").decode(
            "utf-8", errors="replace"
        )
    except Exception:
        return s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def observation_from_hook(data: dict) -> Observation:
    """Translate a PostToolUse hook payload into an Observation."""
    tool = str(data.get("tool_name") or data.get("name") or "")[:100]
    tool_input = data.get("tool_input") or data.get("input") or {}
    if isinstance(tool_input, dict):
        command = (
            tool_input.get("command")
            or tool_input.get("description")
            or tool_input.get("file_path")
            or tool_input.get("pattern")
            or json.dumps(tool_input, ensure_ascii=False)[:300]
        )
    else:
        command = str(tool_input)[:300]

    result = data.get("tool_response") or data.get("result") or data.get("output") or ""
    exit_code, stderr, output = 0, "", ""
    if isinstance(result, dict):
        exit_code = int(result.get("exitCode", 0) or 0)
        stderr = str(result.get("stderr", ""))
        for pat in _STDERR_STRIP:
            stderr = re.sub(pat, "", stderr)
        output = str(result.get("stdout", "")) or json.dumps(result, ensure_ascii=False)[:500]
    else:
        output = str(result)

    return Observation(
        tool=tool,
        command=_clean(str(command)),
        output=_clean(output)[:1000],
        exit_code=exit_code,
        stderr=_clean(stderr)[:1000],
    )


def _emit_context(text: str, event: str) -> None:
    """Emit an injection in the Claude Code 2.x hook contract.

    Plain stdout is only shown in verbose transcript mode — it never reaches
    the model. Context injection requires the JSON envelope
    ``{"hookSpecificOutput": {"hookEventName": ..., "additionalContext": ...}}``.
    Set PAIN_MEMORY_HOOK_FORMAT=text for hosts/versions that want raw text.
    """
    if os.environ.get("PAIN_MEMORY_HOOK_FORMAT", "json") == "text":
        sys.stdout.write(text)
        return
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": event, "additionalContext": text},
    }, ensure_ascii=False))


def hook_posttooluse() -> None:
    """Entry: ``python -m painmemory.adapters.claude_code posttooluse``."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data = _read_stdin_json()
    obs = observation_from_hook(data)
    if not obs.tool or obs.tool in SKIP_TOOLS:
        return
    blob = f"{obs.command} {obs.output}".lower()
    if any(marker in blob for marker in (
        "pain_detector", "pain_memory", "pain-memory", "pain-memory-mcp",
    )):
        return  # never self-trigger (paths use the hyphenated name)

    try:
        engine = open_engine()
        injection = engine.check(obs, skip_tools=SKIP_TOOLS)
        if injection:
            _emit_context(injection.text, "PostToolUse")
    except Exception:
        pass  # hooks must never crash the session


def hook_userpromptsubmit() -> None:
    """Entry: ``python -m painmemory.adapters.claude_code userpromptsubmit``."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data = _read_stdin_json()
    prompt = str(data.get("prompt") or data.get("text") or data.get("message") or "")
    if len(prompt.strip()) < 10:
        return

    try:
        engine = open_engine()
        injection = engine.retrieve(_clean(prompt))
        if injection:
            _emit_context(injection.text, "UserPromptSubmit")
    except Exception:
        pass


HOOK_SETTINGS_SNIPPET = {
    "hooks": {
        "PostToolUse": [
            {
                "matcher": "*",
                "hooks": [
                    {
                        "type": "command",
                        "command": "python -m painmemory.adapters.claude_code posttooluse",
                    }
                ],
            }
        ],
        "UserPromptSubmit": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "python -m painmemory.adapters.claude_code userpromptsubmit",
                    }
                ]
            }
        ],
    }
}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "posttooluse":
        hook_posttooluse()
    elif mode == "userpromptsubmit":
        hook_userpromptsubmit()
    else:
        print("usage: python -m painmemory.adapters.claude_code [posttooluse|userpromptsubmit]")


if __name__ == "__main__":
    main()
