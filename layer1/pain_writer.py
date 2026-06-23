#!/usr/bin/env python3
"""Pain Memory Writer — PostToolUse hook.

Detects potentially significant tool call results and queues them for
sub-agent investigation. Does NOT write to memory directly — memory
reliability requires exploration + verification, not text analysis.

Flow:
  1. Parse PostToolUse hook input from stdin
  2. Quick heuristic: is this an error/blocker/warning worth investigating?
  3. If yes → write pending_investigation/<task_id>.json with full context
     + a pre-formatted sub-agent prompt for deep exploration
  4. If no → skip (routine success)
  5. The UserPromptSubmit retriever picks up pending tasks and surfaces them

Hook input (stdin JSON):
  {
    "tool_name": "Read",
    "tool_input": { ... },
    "tool_response": "..."
  }
"""

from __future__ import annotations

import json
import os
import sys
import re
from datetime import datetime, timezone
from pathlib import Path

_THIS = Path(__file__).resolve().parent
TOOL_DIR = _THIS.parent
MEMORY_DIR = TOOL_DIR / "memory"
PENDING_DIR = MEMORY_DIR / "pending_investigation"

# Tools that never produce meaningful signals — skip unconditionally
SKIP_TOOLS = {
    "TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "TaskOutput",
    "CronCreate", "CronList", "CronDelete", "ScheduleWakeup",
    "EnterPlanMode", "ExitPlanMode", "EnterWorktree", "ExitWorktree",
    "Skill",
}

# Keywords in tool_response that signal potential problems worth investigating
ERROR_SIGNALS = [
    r"error", r"Error", r"ERROR",
    r"failed", r"Failed", r"FAILED",
    r"exception", r"Exception",
    r"traceback", r"Traceback",
    r"cannot", r"Could not", r"could not",
    r"unable to", r"Unable to",
    r"permission denied", r"Permission denied",
    r"not found", r"Not found", r"NOT FOUND",
    r"timeout", r"Timeout", r"TIMEOUT",
    r"refused", r"Refused",
    r"denied", r"Denied",
    r"invalid", r"Invalid",
    r"missing", r"Missing",
    r"undefined", r"Undefined",
    r"is not defined", r"is not a function",
    r"cannot read property", r"Cannot read property",
    r"ERR_", r"err_",
    r"panic", r"Panic",
    r"fatal", r"Fatal",
    r"exit code: 1", r"exit code 1",
    r"SyntaxError", r"TypeError", r"ReferenceError",
    r"ModuleNotFoundError", r"ImportError",
    r"npm ERR!", r"npm error",
    r"ENOENT", r"EPERM", r"EACCES",
]

# Catch patterns that are important even without error keywords
# e.g., empty results that could be bugs, unexpected outputs
IMPORTANT_PATTERNS = [
    (r"returned 0 results", "empty_result"),
    (r"selected_index.*-1", "invalid_index"),
    (r"静默", "silent_error"),
    (r"silently", "silent_error"),
    (r"unexpected", "unexpected_behavior"),
]


def _parse_hook_input() -> tuple[str, str, str]:
    """Extract (tool_name, tool_input_summary, tool_response) from stdin."""
    try:
        raw = sys.stdin.read().strip()
    except Exception:
        raw = ""
    if not raw:
        return "", "", ""

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return "", "", ""

    tool_name = str(data.get("tool_name") or data.get("name") or "")[:100]

    tool_input = data.get("tool_input") or data.get("input") or {}
    if isinstance(tool_input, dict):
        tool_input = (
            tool_input.get("command")
            or tool_input.get("description")
            or tool_input.get("prompt")
            or tool_input.get("file_path")
            or json.dumps(tool_input, ensure_ascii=False)[:300]
        )
    tool_input_str = str(tool_input)[:300]

    result = data.get("tool_response") or data.get("result") or data.get("output") or ""
    if isinstance(result, dict):
        result = (
            result.get("stderr")
            or result.get("error")
            or result.get("summary")
            or result.get("result")
            or result.get("output")
            or result.get("message")
            or json.dumps(result, ensure_ascii=False)[:500]
        )
    result_str = str(result)[:1000]

    return tool_name, tool_input_str, result_str


def _detect_signal(tool_name: str, tool_input: str, tool_response: str) -> tuple[bool, str, str]:
    """Quick heuristic: is this worth investigating?

    Returns (is_significant, signal_type, context_summary).
    """
    if tool_name in SKIP_TOOLS:
        return False, "", ""

    combined = tool_response + " " + tool_input

    # Check error signals
    for pattern in ERROR_SIGNALS:
        if re.search(pattern, combined):
            # Extract a brief context summary (first 200 chars around the error)
            match = re.search(pattern, combined)
            if match:
                start = max(0, match.start() - 100)
                end = min(len(combined), match.end() + 150)
                snippet = combined[start:end].replace("\n", " ").strip()
                return True, "error", snippet[:300]
            return True, "error", combined[:300]

    # Check important patterns (non-error signals)
    for pattern, sig_type in IMPORTANT_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            return True, sig_type, combined[:300]

    return False, "", ""


def _build_investigation_prompt(tool_name: str, tool_input: str, tool_response: str, signal_type: str) -> str:
    """Build a prompt for the sub-agent to investigate this signal.

    The prompt instructs the agent to explore, verify, and only then write memory.
    """
    return f"""Investigate a potential issue detected in the Pain Memory system.

## What was observed

Tool: {tool_name}
Input: {tool_input[:500]}
Response: {tool_response[:800]}

Signal type: {signal_type}

## Your task

1. **Explore**: Read the relevant files, search for related patterns in the codebase
2. **Reproduce**: Try to verify the problem is real (check file contents, run diagnostic commands)
3. **Root cause**: Determine what actually caused this — not just the surface error
4. **Fix**: If a fix was applied, verify it works. If not, identify what the fix should be
5. **Write memory**: When you are confident (evidence collected, not speculation), write the verified memory to:

   `C:/Users/16535/.claude/tools/pain-memory/memory/chains.json`

   Use the format:
   ```json
   {{
     "id": "chain_<next_id>",
     "created": "<iso_timestamp>",
     "last_seen": "<iso_timestamp>",
     "type": "memory",
     "pattern_type": "<tool_name>",
     "severity": "P0|P1|P2",
     "tags": ["<tag1>", "<tag2>"],
     "events": [{{
       "timestamp": "<iso_timestamp>",
       "summary": "<WHAT happened — one sentence>",
       "workaround": "<HOW to fix or prevent it — one sentence>",
       "result": "verified|speculative|confirmed",
       "context_snapshot": "<WHY it happened — root cause, one sentence>"
     }}],
     "event_count": 1,
     "source_file": "<file:line if applicable>"
   }}
   ```

   The `summary` MUST contain the verified problem, not speculation.
   The `workaround` MUST be a tested fix, not a guess.
   Set `result` to "verified" only if you confirmed with evidence.

6. **Mark complete**: After writing the memory, create a file at:
   `C:/Users/16535/.claude/tools/pain-memory/memory/pending_investigation/<task_id>_completed.txt`
   containing just "done"

## CRITICAL RULES

- Do NOT write memory based on speculation. Verify first.
- If you can't verify, set result to "speculative" and note what you couldn't confirm.
- Keep memory entries concise — one sentence per field.
- Rebuild the index after writing: run `python -c "..."` to update index.npz (or just write to chains.json and the pattern_grower will fix the index later)."""


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tool_name, tool_input, tool_response = _parse_hook_input()
    if not tool_name:
        return

    # Skip self-triggers: writer's own output or other hook noise
    if "queued_investigation" in tool_response or "pain_writer" in tool_input.lower():
        return

    is_sig, sig_type, context = _detect_signal(tool_name, tool_input, tool_response)
    if not is_sig:
        return

    # --- Dedup: check existing pending tasks ---
    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    existing_tasks = list(PENDING_DIR.glob("*.json"))
    if len(existing_tasks) >= 5:
        return  # Queue full — avoid flooding

    # Simple dedup: skip if a very similar context already queued
    for f in existing_tasks:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            # Check if same tool + similar context
            existing_ctx = existing.get("context", "")
            if existing.get("tool_name") == tool_name and _text_overlap(context, existing_ctx) > 0.6:
                return  # Duplicate
        except Exception:
            pass

    # Expire old tasks (> 2 hours)
    now = datetime.now(timezone.utc)
    for f in existing_tasks:
        try:
            mtime = datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc)
            if (now - mtime).total_seconds() > 7200:
                f.unlink()
        except Exception:
            pass

    # Write pending investigation task
    task_id = f"inv_{now.strftime('%Y%m%d_%H%M%S')}_{tool_name.lower()}"

    prompt = _build_investigation_prompt(tool_name, tool_input, tool_response, sig_type)

    task = {
        "task_id": task_id,
        "created": now.isoformat(),
        "signal_type": sig_type,
        "tool_name": tool_name,
        "tool_input": tool_input[:500],
        "tool_response": tool_response[:1000],
        "context": context[:300],
        "agent_prompt": prompt,
        "status": "pending",
    }
    task_file = PENDING_DIR / f"{task_id}.json"
    with open(task_file, "w", encoding="utf-8") as f:
        json.dump(task, f, ensure_ascii=False, indent=2)

    sys.stdout.write(json.dumps({
        "action": "queued_investigation",
        "task_id": task_id,
        "signal_type": sig_type,
        "summary": context[:120],
    }))


def _text_overlap(a: str, b: str) -> float:
    """Jaccard-like word overlap between two strings."""
    if not a or not b:
        return 0.0
    wa = set(a.lower().split())
    wb = set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
