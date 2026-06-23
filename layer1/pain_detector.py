#!/usr/bin/env python3
"""Pain Memory Detector — PostToolUse hook.

每轮工具调用后检测当前状态是否命中已知痛点。
命中 → 注入紧凑行为规则到 stdout（下一轮 system-reminder）
显式异常 + 无匹配 → 可选独立 LLM API 判断 → 排队新规则

零主 session token 消耗：embed/cosine/LLM 全部走独立 API。
"""

from __future__ import annotations

import json
import os
import sys
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
from embedder import PainEmbedder, EMB_DIM
from logger import log_activity

TOOL_DIR = _THIS.parent
MEMORY_DIR = TOOL_DIR / "memory"
CHAINS_FILE = MEMORY_DIR / "chains.json"
INDEX_FILE = MEMORY_DIR / "index.npz"

RETRIEVAL_THRESHOLD = 0.70
CROSS_DIR_THRESHOLD = 0.78  # elevated threshold when tool touches paths outside cwd (was 0.85 — too high, killed dedup for D:/ work)
DEDUP_THRESHOLD = 0.88      # write-side: near-identical to an existing chain → append event, don't create a duplicate
MAX_RESULTS = 2


def _extract_file_paths(text: str) -> list[str]:
    """Extract potential file paths from tool input text."""
    import re as _re
    paths = []
    # Match Windows absolute paths (D:\...\file.py or C:/.../file.py)
    for m in _re.finditer(r'[A-Za-z]:[\\/][^\s"\'`*?|<>]+', text):
        paths.append(m.group(0))
    # Match Unix-style absolute paths
    for m in _re.finditer(r'/(?:home|Users|tmp|var|etc|opt|usr)/[^\s"\'`*?|<>]+', text):
        paths.append(m.group(0))
    return paths


def _any_path_under_cwd(paths: list[str]) -> bool:
    """Check if any extracted path is under the current working directory."""
    if not paths:
        return False
    cwd = os.path.abspath(os.getcwd())
    for p in paths:
        try:
            abs_path = os.path.abspath(p)
            common = os.path.commonpath([cwd, abs_path])
            if common == cwd:
                return True
        except (ValueError, OSError):
            pass
    return False

# —— LLM Judge config ——
LLM_JUDGE_URL = "https://api.deepseek.com/v1/chat/completions"
LLM_JUDGE_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
LLM_JUDGE_MODEL = "deepseek-chat"

# Tools that never carry meaningful signals
SKIP_TOOLS = {
    "TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "TaskOutput",
    "CronCreate", "CronList", "CronDelete", "ScheduleWakeup",
    "EnterPlanMode", "ExitPlanMode", "EnterWorktree", "ExitWorktree",
    "Skill", "Glob", "Grep", "Write", "Edit", "Read", "NotebookEdit",
}

# —— Pre-filter: explicit error signals ——
# Patterns that strongly indicate a real error (not content keyword match)
HARD_ERROR_PATTERNS = [
    r"Traceback \(most recent call last\)",
    r"Error: (?!.*-v error)",  # exclude "ffprobe -v error"
    r"Exception:",
    r"exit code: [1-9]",
    r"ModuleNotFoundError",
    r"ImportError",
    r"SyntaxError",
    r"TypeError",
    r"NameError",
    r"FileNotFoundError",
    r"PermissionError",
    r"npm ERR!",
    r"fatal:",
    r"PANIC",
    r"cannot find module",
    r"command not found",
    r"ENOENT",
    r"EPERM",
    r"EACCES",
]

STDERR_STRIP_PATTERNS = [
    r"Shell cwd was reset to",
    r"returnCodeInterpretation",
]


def _safe_str(s: str) -> str:
    """Sanitize string: remove surrogates, limit length."""
    if not s:
        return ""
    try:
        s = s.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="replace")
    except Exception:
        s = s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return s[:1000]


def _parse_hook_input() -> tuple[str, str, str, dict]:
    """Extract (tool_name, tool_input_str, tool_response_str, raw_data) from stdin."""
    try:
        raw = sys.stdin.read().strip()
    except Exception:
        raw = ""
    raw = _safe_str(raw)
    if not raw:
        return "", "", "", {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return "", "", "", {}

    tool_name = str(data.get("tool_name") or data.get("name") or "")[:100]

    tool_input = data.get("tool_input") or data.get("input") or {}
    if isinstance(tool_input, dict):
        tool_input_str = (
            tool_input.get("command")
            or tool_input.get("description")
            or tool_input.get("file_path")
            or tool_input.get("pattern")
            or json.dumps(tool_input, ensure_ascii=False)[:300]
        )
    else:
        tool_input_str = str(tool_input)[:300]

    result = data.get("tool_response") or data.get("result") or data.get("output") or ""
    if isinstance(result, dict):
        # Extract structured fields
        exit_code = result.get("exitCode", 0)
        stderr = str(result.get("stderr", ""))
        stdout = str(result.get("stdout", ""))
        # Build a clean response summary
        parts = []
        if stdout:
            # For Bash tools, stdout is the primary signal
            pass
        if stderr:
            # Clean stderr of known noise
            for pat in STDERR_STRIP_PATTERNS:
                stderr = re.sub(pat, "", stderr)
            stderr = stderr.strip()
        result_str = _summarize_response(result)[:500]
    else:
        result_str = str(result)[:500]
        exit_code = 0
        stderr = ""
        stdout = str(result)[:500]

    return tool_name, tool_input_str, result_str, {
        "exit_code": exit_code if isinstance(result, dict) else 0,
        "stderr": _safe_str(stderr) if isinstance(result, dict) else "",
        "stdout": _safe_str(stdout) if isinstance(result, dict) else _safe_str(str(result)[:500]),
    }


def _summarize_response(result: dict) -> str:
    """Create a compact summary of a tool response dict."""
    parts = []

    exit_code = result.get("exitCode", 0)
    if exit_code and exit_code != 0:
        parts.append(f"exit={exit_code}")

    stderr = str(result.get("stderr", ""))
    if stderr.strip():
        parts.append(f"stderr:{stderr[:200]}")

    stdout = str(result.get("stdout", ""))
    if stdout.strip():
        parts.append(stdout[:300])

    # For Read results
    if "type" in result and result["type"] == "text":
        file_info = result.get("file", {})
        if file_info:
            fp = file_info.get("filePath", "")
            content = str(file_info.get("content", ""))[:200]
            parts.append(f"Read({fp}):{content}")

    # For error field
    error = result.get("error", "")
    if error:
        parts.append(f"error:{str(error)[:200]}")

    return " | ".join(parts) if parts else json.dumps(result, ensure_ascii=False)[:300]


def _has_error_signal(tool_name: str, tool_response: str, extra: dict) -> bool:
    """Check if tool response contains explicit error signals."""
    if tool_name in SKIP_TOOLS:
        return False

    # Check exit code
    if extra.get("exit_code", 0) != 0:
        return True

    # Check stderr after stripping noise
    stderr = extra.get("stderr", "")
    if stderr.strip():
        return True

    # Check for hard error patterns in response text
    combined = tool_response
    for pat in HARD_ERROR_PATTERNS:
        if re.search(pat, combined):
            return True

    return False


def _build_state_text(tool_name: str, tool_input: str, tool_response: str) -> str:
    """Build text representation of current state for embedding."""
    # Use tool_name as primary signal + key context from response
    response_short = tool_response[:500]
    input_short = tool_input[:200]
    return f"Tool: {tool_name}\nInput: {input_short}\nResult: {response_short}"


def _load_index() -> tuple[np.ndarray, list[str]]:
    if INDEX_FILE.exists():
        data = np.load(INDEX_FILE, allow_pickle=True)
        return data["embeddings"], list(data["chain_ids"])
    return np.empty((0, EMB_DIM), dtype=np.float32), []


def _load_chains() -> dict:
    if CHAINS_FILE.exists():
        with open(CHAINS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"chains": {}}


def _format_rule(chain: dict, sim: float) -> str:
    """Format a memory chain as a compact behavior rule (≤2 lines)."""
    events = chain.get("events", [])
    if not events:
        return ""

    last = events[-1]
    summary = last.get("summary", "")
    workaround = last.get("workaround", "")
    context = last.get("context_snapshot", "")
    result = last.get("result", "") or ""
    severity = chain.get("severity", "P2")
    count = chain.get("event_count", len(events))
    tags = chain.get("tags", [])
    tag_str = " ".join(f"[{t}]" for t in tags[:2])

    trust = "未验证猜测" if result == "speculative" else "已验证"
    recur = f"·复发{count}次" if isinstance(count, int) and count > 1 else ""

    lines = [
        f"⚠️ 历史近似痛点 [{severity}·匹配{sim:.2f}·{trust}{recur}] — 供参考，先判断是否适用 {tag_str}",
    ]
    if context:
        lines.append(f"  情形: {context[:100]}")
    if summary:
        lines.append(f"  问题: {summary[:120]}")
    if workaround:
        lines.append(f"  解法: {workaround[:120]}")
    return "\n".join(lines)


def _call_llm_judge(tool_name: str, tool_input: str, tool_response: str) -> dict | None:
    """Call independent LLM API to judge if this is a real problem.

    Returns None on failure, or a dict with judgment.
    Uses cheap flash model to minimize cost.
    """
    prompt = f"""Classify this tool call result as a real problem or not.

Tool: {tool_name}
Input: {tool_input[:300]}
Response: {tool_response[:500]}

Rules:
- Real problem: error that will recur, silent failure, wrong result, broken pattern
- NOT a problem: normal output, expected behavior, content that happens to contain error-related words
- If real problem: provide severity (P0=blocker, P1=recurring pain, P2=minor), one-line summary of WHAT happened, root cause (WHY), and workaround (HOW to fix)
- If NOT a problem: just say "not a problem"

Respond in JSON only:
{{"is_problem": true/false, "severity": "P0|P1|P2", "summary": "...", "root_cause": "...", "workaround": "..."}}"""

    payload = json.dumps({
        "model": LLM_JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": "You are a software problem classifier. Respond in JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 300,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            LLM_JUDGE_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {LLM_JUDGE_KEY}",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read())
        content = result["choices"][0]["message"]["content"]
        # Extract JSON from response
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
    except Exception as e:
        log_activity("detector", "llm_judge_error", {"error": str(e)[:100]})

    return None


def _append_event_if_duplicate(judgment: dict, tool_name: str) -> str | None:
    """If a near-identical chain already exists, append an event to it and
    return its id instead of creating a duplicate. Returns None if no
    near-duplicate is found. Fixes the '5 separate npx chains' bug."""
    try:
        mem_emb, mem_ids = _load_index()
        if mem_emb.size == 0:
            return None
        text = (
            f"{tool_name} {judgment.get('summary', '')} "
            f"{judgment.get('root_cause', '')} {judgment.get('workaround', '')}"
        )[:1000]
        vec = PainEmbedder().embed(text)
        if vec.shape[0] != mem_emb.shape[1]:
            return None
        sims = np.dot(mem_emb, vec)
        best = int(np.argmax(sims))
        if float(sims[best]) < DEDUP_THRESHOLD:
            return None
        cid = mem_ids[best]
        chains_data = _load_chains()
        chains = chains_data.get("chains", {})
        chain = chains.get(cid)
        if not chain:
            return None
        now = datetime.now(timezone.utc).isoformat()
        chain.setdefault("events", []).append({
            "timestamp": now,
            "summary": judgment.get("summary", ""),
            "workaround": judgment.get("workaround", ""),
            "result": "speculative",
            "context_snapshot": judgment.get("root_cause", ""),
        })
        chain["event_count"] = chain.get("event_count", 0) + 1
        chain["last_seen"] = now
        chains[cid] = chain
        chains_data["chains"] = chains
        with open(CHAINS_FILE, "w", encoding="utf-8") as f:
            json.dump(chains_data, f, ensure_ascii=False, indent=2)
        log_activity("detector", "dedup_append", {
            "chain_id": cid, "sim": round(float(sims[best]), 4),
        })
        return cid
    except Exception:
        return None


def _write_new_rule(judgment: dict, tool_name: str) -> str | None:
    """Write a new memory chain from LLM judgment. Returns chain_id or None."""
    # Dedup first: a near-repeat appends an event to the existing chain
    # rather than spawning a duplicate.
    dup_id = _append_event_if_duplicate(judgment, tool_name)
    if dup_id:
        return dup_id

    chains_data = _load_chains()
    chains = chains_data.get("chains", {})
    next_id = chains_data.get("next_id", 200)

    chain_id = f"chain_{next_id:03d}"
    now = datetime.now(timezone.utc).isoformat()

    chain = {
        "id": chain_id,
        "created": now,
        "last_seen": now,
        "type": "memory",
        "pattern_type": tool_name.lower(),
        "severity": judgment.get("severity", "P2"),
        "tags": [tool_name, "auto-detected"],
        "events": [{
            "timestamp": now,
            "summary": judgment.get("summary", ""),
            "workaround": judgment.get("workaround", ""),
            "result": "speculative",
            "context_snapshot": judgment.get("root_cause", ""),
        }],
        "event_count": 1,
        "source_file": "pain_detector_llm",
    }

    chains[chain_id] = chain
    chains_data["next_id"] = next_id + 1
    chains_data["chains"] = chains

    try:
        with open(CHAINS_FILE, "w", encoding="utf-8") as f:
            json.dump(chains_data, f, ensure_ascii=False, indent=2)
    except Exception:
        return None

    # Rebuild index with new chain included
    try:
        _rebuild_index(chain_id, chain)
    except Exception:
        pass

    log_activity("detector", "create_rule", {
        "chain_id": chain_id,
        "tool": tool_name,
        "severity": judgment.get("severity"),
        "summary": judgment.get("summary", "")[:80],
    })
    return chain_id


def _rebuild_index(chain_id: str, chain: dict) -> None:
    """Append a single new chain embedding to the existing index."""
    # Build text for embedding
    events = chain.get("events", [])
    if not events:
        return
    summary = events[-1].get("summary", "")
    workaround = events[-1].get("workaround", "")
    context = events[-1].get("context_snapshot", "")
    tags = " ".join(chain.get("tags", []))
    text = f"{tags} {summary} {context} {workaround}"[:1000]

    embedder = PainEmbedder()
    new_vec = embedder.embed(text).reshape(1, -1)

    if INDEX_FILE.exists():
        data = np.load(INDEX_FILE, allow_pickle=True)
        old_emb = data["embeddings"]
        old_ids = list(data["chain_ids"])
    else:
        old_emb = np.empty((0, EMB_DIM), dtype=np.float32)
        old_ids = []

    # Avoid duplicates
    if chain_id in old_ids:
        idx = old_ids.index(chain_id)
        old_emb[idx] = new_vec
    else:
        old_emb = np.vstack([old_emb, new_vec]) if old_emb.size > 0 else new_vec
        old_ids.append(chain_id)

    np.savez(INDEX_FILE, embeddings=old_emb.astype(np.float32),
             chain_ids=np.array(old_ids))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tool_name, tool_input, tool_response, extra = _parse_hook_input()
    if not tool_name:
        log_activity("detector", "skip", {"reason": "no_tool_name"})
        return

    if tool_name in SKIP_TOOLS:
        return

    # Prevent self-triggering
    if "pain_detector" in tool_input.lower() or "pain_memory" in tool_response.lower():
        return

    has_error = _has_error_signal(tool_name, tool_response, extra)

    # —— State embedding + cosine matching ——
    embedder = PainEmbedder()
    state_text = _build_state_text(tool_name, tool_input, tool_response)
    query_vec = embedder.embed(state_text)

    mem_emb, mem_ids = _load_index()
    if mem_emb.size == 0:
        if has_error:
            log_activity("detector", "no_index_error", {
                "tool": tool_name,
                "has_error": True,
            })
        return

    raw_sims = np.dot(mem_emb, query_vec)
    top_indices = np.argsort(raw_sims)[::-1][:MAX_RESULTS]

    # Context gate: when tool operates on files outside cwd, raise threshold
    file_paths = _extract_file_paths(tool_input)
    effective_threshold = RETRIEVAL_THRESHOLD if _any_path_under_cwd(file_paths) else CROSS_DIR_THRESHOLD

    chains_data = _load_chains()
    chains = chains_data.get("chains", {})

    # —— Output matching rules ——
    injected = []
    for idx in top_indices:
        sim = float(raw_sims[idx])
        if sim < effective_threshold:
            break
        cid = mem_ids[idx]
        chain = chains.get(cid, {})
        if not chain:
            continue
        rule_text = _format_rule(chain, sim)
        if rule_text:
            injected.append({"id": cid, "sim": round(sim, 4), "severity": chain.get("severity", "?")})

    if injected:
        lines = [
            "",
            "=" * 60,
            "  Pain Memory: 检测到已知痛点",
            "=" * 60,
            "",
        ]
        for idx, inj in enumerate(injected):
            cid = inj["id"]
            chain = chains.get(cid, {})
            lines.append(_format_rule(chain, inj["sim"]))
            lines.append("")
        lines.append("=" * 60)
        lines.append("")
        sys.stdout.write("\n".join(lines))

        log_activity("detector", "inject", {
            "tool": tool_name,
            "has_error": has_error,
            "matched": injected,
        })

    # —— LLM Judge for unmatched errors ——
    if has_error and not injected:
        log_activity("detector", "llm_judge_trigger", {
            "tool": tool_name,
            "state": state_text[:120],
        })

        judgment = _call_llm_judge(tool_name, tool_input, tool_response)
        if judgment and judgment.get("is_problem"):
            chain_id = _write_new_rule(judgment, tool_name)
            if chain_id:
                # Inject the new rule immediately
                lines = [
                    "",
                    "=" * 60,
                    "  Pain Memory: 检测到新痛点（已自动记录）",
                    "=" * 60,
                    "",
                    f"  问题: {judgment.get('summary', '?')[:120]}",
                    f"  解法: {judgment.get('workaround', '?')[:120]}",
                    f"  根因: {judgment.get('root_cause', '?')[:120]}",
                    "",
                    "  记忆已写入，下次自动匹配。",
                    "  (未验证，建议空闲时用 Agent 深度验证)",
                    "=" * 60,
                    "",
                ]
                sys.stdout.write("\n".join(lines))
        elif judgment:
            log_activity("detector", "llm_not_problem", {
                "tool": tool_name,
                "state": state_text[:120],
            })

    # —— Health signal ——
    if not has_error and not injected:
        # Everything normal, silent
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Don't crash the hook — but also don't risk encoding errors in log
        try:
            log_activity("detector", "crash", {"error": "encoding-safe"})
        except Exception:
            pass
