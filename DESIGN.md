# Pain Memory — Architecture (v4, agent-agnostic)

The system was born as a Claude Code hook pair (v1–v3, see project history).
v4 generalizes it into a framework-agnostic engine with host adapters. The
invariants below are unchanged since v3; the coupling is gone.

## One-sentence spec

After every tool call: embed the current state → cosine-match verified pain
→ hit: inject a behavioral rule into the next turn; miss + explicit error:
an independent LLM judges the failure → confirmed problems are written back
and participate in matching immediately.

## Core principles (unchanged)

1. **Pain is behavior, not information.** Injected content is an executable
   rule (problem → fix), not reminder text.
2. **Detection on every loop.** The post-step hook fires after every tool
   call, not only when the user types.
3. **Independent API, zero main-session tokens.** Embedding, cosine
   matching, and judging all run out-of-band.
4. **Memories must be verified.** Seeds are human-verified; new rules are
   judged by an independent LLM and quarantined until they recur.
5. **Pre-filter first.** Exit code + stderr quick filter before embedding.
6. **All three layers run from the first memory.**

## v4 architecture

```
            ┌─────────────────────────── host (any agent) ───────────────────────────┐
            │  Claude Code      Cursor / Codex / ...        shell / CI     Python    │
            │  hooks            MCP client                  pm exec        import     │
            └───────┬──────────────────┬─────────────────────┬──────────────┬─────────┘
                    │ stdin JSON       │ JSON-RPC (stdio)    │ subprocess   │ SDK call
                    ▼                  ▼                     ▼              ▼
            ┌──────────────────────── adapters ─────────────────────────────────────┐
            │ claude_code.py     mcp_server.py     exec_runner.py  (direct)        │
            └───────┬──────────────────┬─────────────────────┬──────────────┬─────────┘
                    └──────────────────┴──────────┬──────────┴──────────────┘
                                                  ▼
                          ┌──────────────── PainEngine ─────────────────┐
        Observation ───►  │ prefilter → embed → cosine match → format   │ ───► Injection
                          │   └ miss + error → LLMJudge → write-back    │
                          └───────┬─────────────────────────────────────┘
                                  │
                     ┌────────────┼───────────────────────────┐
                     ▼            ▼                           ▼
               MemoryStore    AutoEmbedder                LLMJudge
               chains.json    server → openai → ollama    any OpenAI-
               index.npz      → st → ngram → hash         compatible API
                     │
        ┌────────────┴─────────────────────────┐
        ▼                                      ▼
  PatternGrower (Layer 2)               PrincipleMiner (Layer 3)
  cluster chains → rules                rules → principles (merge/create)
  rules + principle index               expand coverage, rebuild index,
                                        principles feed back at 2× weight
```

## Data flow: the trust pipeline

```
failure ──► prefilter (hard error?) ──► LLM judge ──► is_problem?
                                                       │
   ┌───────────────────────────────────────────────────┘
   ▼
write chain (result="speculative", event_count=1)
   │
   ├─ near-duplicate exists (cosine > 0.88)? → append recurrence event
   │
   ├─ recurrences < 3 → quarantined from task-entry retrieval
   │                     (post-step injection still allowed — it's labeled)
   │
   └─ recurrences ≥ 3 → surfaces at task entry; eligible for Layer 2 clustering
                          → rule (confidence = mean pairwise cosine)
                            → Layer 3 merge/create principle
                              → principle index (weight 2.0) → back to Layer 1
```

## Data structures (backward compatible with v3)

`chains.json`, `index.npz`, `principles.json`, `principle_index.npz` keep
their v3 schemas. v4 additions live in the same store directory:
`rules.json` (Layer 2 output, previously written into a sibling tool) and
`activity.log` (JSONL).

Chain (one memory = one behavior rule):

```json
{
  "id": "chain_100",
  "pattern_type": "empty_result",
  "severity": "P1",
  "tags": ["npm", "install"],
  "events": [{
    "timestamp": "2026-08-29T00:00:00+00:00",
    "summary": "WHAT — the problem",
    "workaround": "HOW — the verified fix",
    "result": "verified | speculative",
    "context_snapshot": "WHY — root cause"
  }],
  "event_count": 1,
  "source_file": "llm_judge | manual | seed"
}
```

Embedding text per chain: `tags + summary + context_snapshot + workaround`.

## Key parameters

| Parameter | Default | Meaning |
|---|---|---|
| `threshold` | 0.70 | memory injection gate |
| `cross_scope_threshold` | 0.78 | elevated gate when the tool touches paths outside cwd |
| `dedup_threshold` | 0.88 | write-side: near-identical → recurrence event |
| `max_results_detector` | 2 | max rules injected per step |
| `max_results_retriever` | 3 | max items injected at task entry |
| `principle_weight` | 2.0 | retrieval weight for principles |
| `speculative_min_recurrence` | 3 | quarantine release threshold |
| cluster threshold / density | 0.82 / 3 | Layer 2 clustering |
| merge threshold | 0.85 | Layer 3 rule→principle merge |

## What v4 changed (and why)

| v3 (Claude Code only) | v4 (agent-agnostic) | Why |
|---|---|---|
| Hook scripts read Claude's stdin schema | `Observation` in, `Injection` out; adapters translate | one engine, many hosts |
| DeepSeek hardcoded | any OpenAI-compatible endpoint via config | no vendor lock |
| ST model or hash mock | 6-step provider ladder incl. zero-dep n-gram semantics | works everywhere, degrades gracefully |
| One global memory dir | per-project scope hash | cross-project noise was the #1 source of false positives (the v3.5 cross-dir threshold hack exists no more) |
| Layer 2 wrote into `../pattern-guard/rules.json` | rules live in the store | no sibling-tool coupling |
| Chinese-only injections | `locale = en | zh` | general audience |
| Invoke-only scripts | installable package + CLI + MCP + SDK | `pip install` is the whole setup |

## Non-goals

- Not a general RAG memory: pain memory stores *behavioral rules about
  failures*, not documents or chat history.
- Not autonomous: injections are labeled "reference only" — the host agent
  always judges applicability.
- No server process required: everything runs as short-lived, crash-proof
  child processes; the only daemon (the embedding server) is optional.
