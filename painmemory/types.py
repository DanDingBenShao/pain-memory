"""Core data types for Pain Memory.

The engine is framework-agnostic: adapters translate their host's native
events (Claude Code hooks, shell commands, MCP tool calls) into an
:class:`Observation`, and render the returned :class:`Injection` however
their host expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    """One thing an agent did and what came back.

    Attributes:
        tool: Name of the tool/command that ran (e.g. "Bash", "npm install").
        command: Primary input the tool was given (truncated by adapters).
        output: Compact text rendering of the tool result.
        exit_code: Process exit code when applicable (0 if unknown).
        stderr: Non-empty stderr when captured separately.
    """

    tool: str
    command: str = ""
    output: str = ""
    exit_code: int = 0
    stderr: str = ""

    def state_text(self) -> str:
        """Text representation used for embedding and judging."""
        text = (
            f"Tool: {self.tool}\n"
            f"Input: {self.command[:200]}\n"
            f"Result: {self.output[:500]}"
        )
        if self.stderr:
            text += f"\nStderr: {self.stderr[:300]}"
        return text


@dataclass
class Judgment:
    """Result of an independent LLM judging a failed observation."""

    is_problem: bool
    severity: str = "P2"  # P0 blocker | P1 recurring pain | P2 minor
    summary: str = ""     # WHAT happened
    root_cause: str = ""  # WHY it happened
    workaround: str = ""  # HOW to fix / avoid

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Judgment":
        return cls(
            is_problem=bool(data.get("is_problem", False)),
            severity=str(data.get("severity", "P2"))[:2] or "P2",
            summary=str(data.get("summary", "")),
            root_cause=str(data.get("root_cause", "")),
            workaround=str(data.get("workaround", "")),
        )


@dataclass
class Match:
    """A memory chain (or principle) that cosine-matched the current state."""

    id: str
    similarity: float
    kind: str = "memory"  # "memory" | "principle"
    chain: dict[str, Any] = field(default_factory=dict)
    principle: dict[str, Any] = field(default_factory=dict)


@dataclass
class Injection:
    """What Pain Memory wants injected into the agent's context."""

    text: str = ""
    matches: list[Match] = field(default_factory=list)
    new_chain_id: str | None = None  # set when a fresh rule was written

    def __bool__(self) -> bool:
        return bool(self.text)
