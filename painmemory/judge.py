"""Independent LLM judge — decides whether a failed observation is a real problem.

Any OpenAI-compatible chat endpoint works (DeepSeek, OpenAI, GLM, Ollama
with an OpenAI shim, vLLM...). Configure via::

    PAIN_MEMORY_JUDGE_BASE_URL / PAIN_MEMORY_JUDGE_MODEL / PAIN_MEMORY_JUDGE_API_KEY
    # or the DeepSeek shortcut: DEEPSEEK_API_KEY
    # or painmemory.toml: [judge] base_url / model / api_key

No judge configured → judgment returns None and the engine stays in
match-only mode (memory injection still works; nothing new is written).
"""

from __future__ import annotations

import json
import re
import urllib.request

from .config import Config
from .types import Judgment

# JSON schema handed to Ollama's native endpoint — grammar-constrained
# output so thinking models cannot bury the verdict in reasoning tokens.
JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_problem": {"type": "boolean"},
        "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
        "summary": {"type": "string"},
        "root_cause": {"type": "string"},
        "workaround": {"type": "string"},
    },
    "required": ["is_problem", "severity", "summary", "root_cause", "workaround"],
}

PROMPT = """Classify this tool call result as a real problem or not.

Tool: {tool}
Input: {command}
Response: {output}

Rules:
- Real problem: error that will recur, silent failure, wrong result, broken pattern
- NOT a problem: normal output, expected behavior, content that happens to contain error-related words
- If real problem: provide severity (P0=blocker, P1=recurring pain, P2=minor), one-line summary of WHAT happened, root cause (WHY), and workaround (HOW to fix)
- If NOT a problem: just say "not a problem"

Respond in JSON only:
{{"is_problem": true/false, "severity": "P0|P1|P2", "summary": "...", "root_cause": "...", "workaround": "..."}}"""


class LLMJudge:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()

    @property
    def available(self) -> bool:
        j = self.cfg.judge
        return bool(j.base_url and j.model and j.api_key)

    def _native_mode(self) -> bool:
        """Ollama's native endpoint disables thinking + enforces the JSON
        schema — required for thinking models (qwen3.x, deepseek-r1...),
        whose OpenAI-compat path hides the verdict in a reasoning field."""
        mode = self.cfg.judge.mode
        if mode == "ollama_native":
            return True
        if mode == "openai":
            return False
        url = self.cfg.judge.base_url.lower()
        return ":11434" in url or "ollama" in url

    def judge(self, tool: str, command: str, output: str) -> Judgment | None:
        if not self.available:
            return None
        if self._native_mode():
            return self._judge_ollama_native(tool, command, output)
        return self._judge_openai(tool, command, output)

    def _judge_ollama_native(self, tool: str, command: str, output: str) -> Judgment | None:
        payload = json.dumps(
            {
                "model": self.cfg.judge.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a software problem classifier. Fill the JSON schema.",
                    },
                    {
                        "role": "user",
                        "content": PROMPT.format(
                            tool=tool[:100],
                            command=command[:300],
                            output=output[:500],
                        ),
                    },
                ],
                "think": False,
                "stream": False,
                "format": JUDGMENT_SCHEMA,
                "options": {"temperature": self.cfg.judge.temperature},
            }
        ).encode("utf-8")
        try:
            base = self.cfg.judge.base_url.rstrip("/")
            if base.endswith("/v1"):
                base = base[: -len("/v1")]
            req = urllib.request.Request(
                f"{base}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.cfg.judge.timeout) as resp:
                result = json.loads(resp.read())
            content = (result.get("message") or {}).get("content") or ""
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if not m:
                return None
            return Judgment.from_json(json.loads(m.group(0)))
        except Exception:
            return None

    def _judge_openai(self, tool: str, command: str, output: str) -> Judgment | None:
        payload = json.dumps(
            {
                "model": self.cfg.judge.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a software problem classifier. Respond in JSON only.",
                    },
                    {
                        "role": "user",
                        "content": PROMPT.format(
                            tool=tool[:100],
                            command=command[:300],
                            output=output[:500],
                        ),
                    },
                ],
                "temperature": self.cfg.judge.temperature,
                "max_tokens": self.cfg.judge.max_tokens,
            }
        ).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.cfg.judge.base_url.rstrip('/')}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.cfg.judge.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=self.cfg.judge.timeout) as resp:
                result = json.loads(resp.read())
            message = result["choices"][0].get("message", {})
            content = message.get("content") or ""
            if not content.strip():
                # Thinking models (qwen3.x, deepseek-r1...) may put the whole
                # answer in the reasoning field and leave content empty.
                content = message.get("reasoning") or ""
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if not m:
                return None
            return Judgment.from_json(json.loads(m.group(0)))
        except Exception:
            return None
