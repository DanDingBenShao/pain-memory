"""Pain Memory — agents that remember their failures and stop repeating them.

Public API::

    from painmemory import open_engine, Observation

    engine = open_engine()
    injection = engine.check(Observation(
        tool="Bash",
        command="npm run build",
        output="",
        exit_code=1,
        stderr="npm ERR! missing script",
    ))
    if injection:
        print(injection.text)

Design: one framework-agnostic engine, many adapters (Claude Code hooks,
MCP server, CLI wrapper, plain Python).
"""

from .config import Config
from .embedder import AutoEmbedder, HashEmbedder, make_embedder
from .engine import PainEngine, open_engine
from .store import MemoryStore
from .types import Injection, Judgment, Match, Observation

__version__ = "0.1.0"

__all__ = [
    "Config",
    "MemoryStore",
    "PainEngine",
    "open_engine",
    "AutoEmbedder",
    "HashEmbedder",
    "make_embedder",
    "Observation",
    "Injection",
    "Judgment",
    "Match",
    "__version__",
]
