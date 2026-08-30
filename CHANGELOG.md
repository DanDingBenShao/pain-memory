# Changelog

## 0.1.0 — 2026-08-29

First generalized release. The system was previously a Claude Code–specific
hook pair (`~/.claude/tools/pain-memory`, v1–v3).

**Generalization**

- Framework-agnostic `PainEngine`: `Observation → prefilter → embed → match → judge → write-back → Injection`
- Three host adapters: stdio **MCP server** (stdlib-only JSON-RPC), **Claude Code hooks** (v3 parity), universal **`pm exec`** shell wrapper
- Python SDK (`open_engine()`)
- LLM judge decoupled from DeepSeek — any OpenAI-compatible endpoint via `painmemory.toml` / `PAIN_MEMORY_JUDGE_*`
- Embedding provider ladder: local server → OpenAI-compatible → Ollama → sentence-transformers → **char n-gram hashing** (new, zero-dep lexical semantics) → hash mock
- Per-project memory scoping (stable scope hash); v3's cross-directory threshold hack retired
- Layer 2 rules stored inside the store (no sibling `pattern-guard` dependency)
- Bilingual injections (`locale = "en" | "zh"`), English-first docs + Chinese readme
- Backward-compatible memory file formats with v3

**Internals**

- `pytest` suite (45 tests) runs fully offline with a deterministic embedder
- Crash-proof adapters: a failing hook never breaks the host session
