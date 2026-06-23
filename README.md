# Pain Memory — Self-Evolving Pain Memory for AI Agents

AI agents are amnesic. Every new session starts from zero. Yesterday's hard-won lessons? Gone.

**Pain Memory** gives agents the ability to remember their own mistakes — automatically detecting failures after every tool call, matching them against past pain, and injecting behavioral rules to avoid repeats.

## Architecture

```
Tool Call → PostToolUse Hook → Pre-filter (exit≠0? stderr?)
    → Embed (BGE-base-zh-v1.5)
    → Cosine Match (local index.npz)
    → Hit (sim > 0.70): Inject behavioral rule
    → Miss + Error: LLM Judge (DeepSeek) → Write speculative chain
```

**3-Layer Self-Evolution:**

| Layer | What it does |
|-------|--------------|
| **Layer 1** | Detect errors → embed → cosine match → inject rules |
| **Layer 2** | Cluster similar chains → auto-grow Pattern Guard rules |
| **Layer 3** | Extract root causes from rules → principles → feed back to Layer 1 |

## Key Principles

1. **Pain is behavior, not information.** Injected content is executable rules (problem → solution), not reminder text.
2. **Detection on every loop.** PostToolUse fires after every tool call.
3. **Independent API, zero main-session token cost.** Embedding, cosine matching, and LLM judging all run on separate API calls.
4. **Memories must be verified.** Seed memories are manually verified; new rules are judged by an independent LLM before writing.
5. **Pre-filter first.** Exit code + stderr quick filter reduces noise before embedding.

## Trust Model

Memories carry confidence labels:
- **Severity** — how bad was the failure
- **Recurrence count** — how many times it's happened
- **Similarity** — how close the match

New memories start as `speculative` (unverified). They only upgrade to `trusted` after ≥3 recurrences.

**The hard problem isn't remembering — it's knowing whether to trust what you remember.**

## Usage

```bash
/pain-memory              # View status
/pain-memory stats        # Memory stats
/pain-memory log          # Activity log
/pain-memory grow         # Trigger Layer 2 pattern growth
/pain-memory mine         # Trigger Layer 3 principle mining
```

## Setup

Requires `DEEPSEEK_API_KEY` environment variable for the LLM judge.

The embedder uses a 3-layer fallback:
1. BGE-base-zh-v1.5 (local, offline)
2. Ollama BGE-M3
3. SHA256 deterministic mock (always available)

## Full Design

See [DESIGN.md](DESIGN.md) for the complete architecture document.

## License

MIT
