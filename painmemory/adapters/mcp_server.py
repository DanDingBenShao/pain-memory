"""MCP server — Pain Memory for any MCP-capable agent.

Claude Code, Cursor, Codex CLI, Windsurf, Zed, ... all speak MCP, so one
config line gives any of them a pain memory::

    claude mcp add pain-memory -- pain-memory-mcp

Tools exposed (all scoped to the caller's ``cwd`` argument, defaulting to
the server process cwd):

- ``pain_check``      — post-step detection: match known pain, inject rules
- ``pain_retrieve``   — task-entry retrieval over memories + principles
- ``pain_report``     — report a failure; LLM-judged, written back if real
- ``pain_add``        — add a verified memory manually
- ``pain_forget``     — delete a chain by id
- ``pain_stats``      — store statistics
- ``pain_list``       — list chains with id / severity / recurrence
- ``pain_grow``       — Layer 2: cluster chains → pattern rules
- ``pain_mine``       — Layer 3: rules → principles

The server is stdlib-only (newline-delimited JSON-RPC 2.0 per the MCP stdio
transport) — no MCP SDK dependency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..config import Config
from ..engine import PainEngine
from ..grower import PatternGrower
from ..miner import PrincipleMiner
from ..store import MemoryStore
from ..types import Observation, Judgment

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "pain_check",
        "description": (
            "Call after a tool/command finishes. Matches the result against "
            "known pain points and returns behavior rules to avoid repeats. "
            "Silent (empty) when nothing matches."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "tool or command name"},
                "command": {"type": "string", "description": "input the tool was given"},
                "output": {"type": "string", "description": "tool result / stdout"},
                "exit_code": {"type": "integer", "description": "exit code if any"},
                "stderr": {"type": "string", "description": "stderr if any"},
                "cwd": {"type": "string", "description": "project directory for memory scoping"},
            },
            "required": ["tool", "output"],
        },
    },
    {
        "name": "pain_retrieve",
        "description": (
            "Call at task start with a description of the task. Returns "
            "verified memories and mined principles relevant to the task."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "task description / user prompt"},
                "cwd": {"type": "string", "description": "project directory for memory scoping"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "pain_report",
        "description": (
            "Report an explicit failure. An independent LLM judge decides if "
            "it is a real recurring problem; if so it is written to memory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "command": {"type": "string"},
                "output": {"type": "string"},
                "exit_code": {"type": "integer"},
                "stderr": {"type": "string"},
                "cwd": {"type": "string"},
            },
            "required": ["tool", "output"],
        },
    },
    {
        "name": "pain_add",
        "description": "Add a verified memory (behavior rule) manually.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "WHAT the problem is"},
                "workaround": {"type": "string", "description": "HOW it is solved"},
                "context": {"type": "string", "description": "WHY / root cause"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
                "cwd": {"type": "string"},
            },
            "required": ["summary", "workaround"],
        },
    },
    {
        "name": "pain_forget",
        "description": "Delete a memory chain by id (see pain_list).",
        "inputSchema": {
            "type": "object",
            "properties": {"chain_id": {"type": "string"}, "cwd": {"type": "string"}},
            "required": ["chain_id"],
        },
    },
    {
        "name": "pain_stats",
        "description": "Memory store statistics.",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
    {
        "name": "pain_list",
        "description": "List memory chains (id, severity, recurrence, summary).",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
    {
        "name": "pain_grow",
        "description": "Layer 2: cluster similar memories into pattern rules.",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
    {
        "name": "pain_mine",
        "description": "Layer 3: distill pattern rules into principles.",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
]


class PainMemoryServer:
    def __init__(self):
        self._engines: dict[str, PainEngine] = {}

    # -- engine per cwd (scope isolation) ------------------------------ #

    def engine_for(self, cwd: str | None) -> PainEngine:
        key = str(Path(cwd).resolve()) if cwd else ""
        if key not in self._engines:
            cfg = Config.load()
            engine = PainEngine(MemoryStore(cfg.store_dir(Path(cwd) if cwd else None)), cfg)
            self._engines[key] = engine
        return self._engines[key]

    # -- tool implementations ------------------------------------------ #

    def _obs(self, args: dict) -> Observation:
        return Observation(
            tool=str(args.get("tool", "unknown"))[:100],
            command=str(args.get("command", ""))[:300],
            output=str(args.get("output", ""))[:1000],
            exit_code=int(args.get("exit_code", 0) or 0),
            stderr=str(args.get("stderr", ""))[:1000],
        )

    def call_tool(self, name: str, args: dict) -> str:
        cwd = args.get("cwd")
        engine = self.engine_for(cwd)

        if name == "pain_check":
            injection = engine.check(self._obs(args), auto_judge=False)
            return injection.text or "(no matching pain memories)"

        if name == "pain_retrieve":
            injection = engine.retrieve(str(args.get("query", "")))
            return injection.text or "(no relevant memories)"

        if name == "pain_report":
            obs = self._obs(args)
            injection = engine.check(obs, auto_judge=True)
            if injection.new_chain_id:
                return f"Recorded new memory {injection.new_chain_id}.\n{injection.text}"
            if injection.text:
                return injection.text
            return "(no matching memories; nothing recorded — no judge configured or not judged a real problem)"

        if name == "pain_add":
            chain_id = engine.add_verified_chain(
                summary=str(args.get("summary", "")),
                workaround=str(args.get("workaround", "")),
                context=str(args.get("context", "")),
                tags=[str(t) for t in args.get("tags", [])][:8],
                severity=str(args.get("severity", "P1")),
            )
            return f"Added verified memory {chain_id}."

        if name == "pain_forget":
            data = engine.store.load_chains()
            cid = str(args.get("chain_id", ""))
            if cid in data.get("chains", {}):
                del data["chains"][cid]
                engine.store.save_chains(data)
                return f"Forgot {cid}."
            return f"Unknown chain id: {cid}"

        if name == "pain_stats":
            return json.dumps(engine.store.stats(), ensure_ascii=False, indent=2)

        if name == "pain_list":
            chains = engine.store.load_chains().get("chains", {})
            if not chains:
                return "(empty)"
            lines = []
            for cid, c in sorted(chains.items()):
                events = c.get("events", [])
                summary = (events[-1].get("summary", "") if events else "")[:70]
                result = (events[-1].get("result", "") if events else "")
                lines.append(
                    f"{cid}  [{c.get('severity', 'P2')}·{result}·x{c.get('event_count', 1)}]  {summary}"
                )
            return "\n".join(lines)

        if name == "pain_grow":
            grower = PatternGrower(engine.store, engine.embedder)
            return json.dumps(grower.grow(), ensure_ascii=False, indent=2)

        if name == "pain_mine":
            miner = PrincipleMiner(engine.store, engine.embedder)
            return json.dumps(miner.mine(), ensure_ascii=False, indent=2)

        return f"Unknown tool: {name}"

    # -- JSON-RPC / MCP plumbing --------------------------------------- #

    def handle(self, msg: dict) -> dict | None:
        method = msg.get("method", "")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "pain-memory",
                        "version": "0.1.0",
                        "description": "Self-evolving pain memory for AI agents",
                    },
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOLS},
            }
        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                text = self.call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"content": [{"type": "text", "text": text}]},
                }
            except Exception as e:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"error: {e}"}],
                        "isError": True,
                    },
                }
        if msg_id is None:
            return None  # notification (initialized, cancelled, ...) — no reply
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            reply = self.handle(msg)
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    PainMemoryServer().serve()


if __name__ == "__main__":
    main()
