"""Configuration: defaults < painmemory.toml < environment < explicit args.

Config file lookup order (first found wins): ``$PAIN_MEMORY_CONFIG``,
``./painmemory.toml``, ``.painmemory.toml``, ``~/.painmemory/config.toml``.

Environment variables use the ``PAIN_MEMORY_`` prefix, e.g.::

    PAIN_MEMORY_LOCALE=zh
    PAIN_MEMORY_JUDGE_BASE_URL=https://api.deepseek.com/v1
    PAIN_MEMORY_JUDGE_MODEL=deepseek-chat
    PAIN_MEMORY_JUDGE_API_KEY=sk-...
    PAIN_MEMORY_HOME=D:/memory          # where stores live
    PAIN_MEMORY_SCOPE=my-project        # store namespace (default: auto)
    PAIN_MEMORY_THRESHOLD=0.70          # memory injection gate
    PAIN_MEMORY_CROSS_SCOPE_THRESHOLD=0.78
    PAIN_MEMORY_EMBED_BACKEND=hash      # force a backend (auto|server|openai|ollama|st|ngram|hash)
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # Python 3.11+, stdlib
    import tomllib  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - 3.10 fallback
    tomllib = None  # type: ignore[assignment]

CONFIG_NAMES = ("painmemory.toml", ".painmemory.toml")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"PAIN_MEMORY_{name}", default)


@dataclass
class JudgeConfig:
    base_url: str = ""            # OpenAI-compatible, e.g. https://api.deepseek.com/v1
    model: str = ""
    api_key: str = ""
    timeout: float = 15.0
    max_tokens: int = 300
    temperature: float = 0.1
    mode: str = "auto"            # auto | openai | ollama_native


@dataclass
class EmbedderConfig:
    backend: str = "auto"          # auto|server|ollama|openai|st|hash
    model: str = "BAAI/bge-base-zh-v1.5"
    server_url: str = "http://127.0.0.1:15901"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "bge-m3:latest"
    # OpenAI-compatible embedding endpoint
    openai_base_url: str = ""
    openai_model: str = ""
    openai_api_key: str = ""


@dataclass
class Config:
    locale: str = "en"
    home: Path = field(default_factory=lambda: Path.home() / ".painmemory")
    scope: str = ""                # empty → auto scope from cwd
    threshold: float = 0.70        # memory injection threshold
    cross_scope_threshold: float = 0.78
    dedup_threshold: float = 0.88
    max_results_detector: int = 2
    max_results_retriever: int = 3
    principle_weight: float = 2.0
    speculative_min_recurrence: int = 3  # quarantine until recurred N times (task entry)
    speculative_check_min: int = 2       # per-step injection gate for unverified chains
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)

    # ------------------------------------------------------------------ #
    # Store resolution
    # ------------------------------------------------------------------ #

    def store_dir(self, cwd: Path | None = None) -> Path:
        """Directory holding this scope's memory files.

        ``PAIN_MEMORY_SCOPE`` pins the scope; otherwise the scope is a short
        hash of the nearest project root (git/pyproject/Cargo marker) or of
        the cwd itself, so different projects never pollute each other.
        """
        scope = self.scope or _auto_scope(cwd or Path.cwd())
        return self.home / "stores" / scope

    # ------------------------------------------------------------------ #
    # Loaders
    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, overrides: dict[str, Any] | None = None) -> "Config":
        """Build config from defaults < TOML < env < explicit overrides."""
        cfg = cls()
        path = find_config_file()
        if path is not None:
            cfg._apply_toml(path)
        cfg._apply_env()
        if overrides:
            cfg._apply_dict(overrides)
        return cfg

    def _apply_toml(self, path: Path) -> None:
        if tomllib is None:
            return
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        self._apply_dict(data)

    def _apply_env(self) -> None:
        if v := _env("LOCALE"):
            self.locale = v
        if v := _env("HOME"):
            self.home = Path(v)
        if v := _env("SCOPE"):
            self.scope = v
        if v := _env("THRESHOLD"):
            self.threshold = float(v)
        if v := _env("CROSS_SCOPE_THRESHOLD"):
            self.cross_scope_threshold = float(v)
        if v := _env("JUDGE_BASE_URL"):
            self.judge.base_url = v
        if v := _env("JUDGE_MODEL"):
            self.judge.model = v
        if v := _env("JUDGE_API_KEY"):
            self.judge.api_key = v
        e = self.embedder
        if v := _env("EMBED_BACKEND"):
            e.backend = v
        if v := _env("EMBED_MODEL"):
            e.model = v
        if v := _env("EMBED_SERVER_URL"):
            e.server_url = v
        if v := _env("EMBED_OLLAMA_URL"):
            e.ollama_url = v
        if v := _env("EMBED_OPENAI_BASE_URL"):
            e.openai_base_url = v
        if v := _env("EMBED_OPENAI_MODEL"):
            e.openai_model = v
        if v := _env("EMBED_OPENAI_API_KEY"):
            e.openai_api_key = v
        # DeepSeek shortcut kept from the original project
        if not self.judge.base_url and os.environ.get("DEEPSEEK_API_KEY"):
            self.judge.base_url = "https://api.deepseek.com/v1"
            self.judge.model = self.judge.model or "deepseek-chat"
            self.judge.api_key = os.environ["DEEPSEEK_API_KEY"]

    def _apply_dict(self, data: dict[str, Any]) -> None:
        top = {k: v for k, v in data.items() if not isinstance(v, dict)}
        if "locale" in top:
            self.locale = str(top["locale"])
        if "home" in top:
            self.home = Path(str(top["home"])).expanduser()
        if "scope" in top:
            self.scope = str(top["scope"])
        if "threshold" in top:
            self.threshold = float(top["threshold"])
        if "cross_scope_threshold" in top:
            self.cross_scope_threshold = float(top["cross_scope_threshold"])
        if "dedup_threshold" in top:
            self.dedup_threshold = float(top["dedup_threshold"])
        if "max_results_detector" in top:
            self.max_results_detector = int(top["max_results_detector"])
        if "max_results_retriever" in top:
            self.max_results_retriever = int(top["max_results_retriever"])
        if "principle_weight" in top:
            self.principle_weight = float(top["principle_weight"])
        if "speculative_min_recurrence" in top:
            self.speculative_min_recurrence = int(top["speculative_min_recurrence"])

        if isinstance(data.get("judge"), dict):
            for k, v in data["judge"].items():
                if hasattr(self.judge, k):
                    setattr(self.judge, k, type(getattr(self.judge, k))(v))
        if isinstance(data.get("embedder"), dict):
            for k, v in data["embedder"].items():
                if hasattr(self.embedder, k):
                    setattr(self.embedder, k, str(v))

    def to_json(self) -> str:
        return json.dumps(
            {
                "locale": self.locale,
                "home": str(self.home),
                "scope": self.scope,
                "threshold": self.threshold,
                "judge": {k: v for k, v in self.judge.__dict__.items() if v},
                "embedder": {k: v for k, v in self.embedder.__dict__.items() if v},
            },
            ensure_ascii=False,
            indent=2,
        )


def find_config_file() -> Path | None:
    candidates: list[Path] = []
    if env := os.environ.get("PAIN_MEMORY_CONFIG"):
        candidates.append(Path(env))
    candidates += [Path.cwd() / n for n in CONFIG_NAMES]
    candidates.append(Path.home() / ".painmemory" / "config.toml")
    for c in candidates:
        if c.is_file():
            return c
    return None


def _auto_scope(cwd: Path) -> str:
    """Stable short scope id: project-root based when possible, else cwd."""
    root = cwd.resolve()
    for parent in [root, *root.parents[:3]]:
        if any(
            (parent / marker).exists()
            for marker in (".git", "pyproject.toml", "Cargo.toml", "package.json", "go.mod")
        ):
            root = parent
            break
    return hashlib.sha1(str(root).lower().encode()).hexdigest()[:10]
