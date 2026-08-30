# Verification Results — Pain Memory E2E Benchmark

Date: 2026-08-29 · Machine: RTX 4070 Laptop 8GB · All data replayed from the
original pain-memory store's **real** memory chains (11 chains, June 2026).

## Level 1 — Retrieval replay benchmark

**Dataset**: 33 positive queries (11 exact failure summaries + 22 hand-written
paraphrases of the same failures) + 21 negatives (9 same-domain hard
negatives, 8 unrelated topics, 4 benign outputs containing error-ish words).
Metric: hit = top-1 matches the target chain AND similarity ≥ threshold.

| Backend | dim | top-1 acc (no threshold) | best operating point | hit / false-positive |
|---|---|---|---|---|
| **BGE bge-base-zh-v1.5 (ST)** | 768 | **33/33 (100%)** | 0.70 | **94%** hit / 2 FP |
| ollama bge-m3 | 1024 | **33/33 (100%)** | 0.60 | **100%** hit / 3 FP |
| ollama qwen3-embedding:0.6b | 1024 | 31/33 (94%) | 0.50 | 94% hit / 6 FP |
| ollama nomic-embed-text | 768 | 28/33 (85%) | 0.65 | 79% hit / 4 FP |
| ngram (zero-dep fallback) | 2048 | 28/33 (85%) | 0.25 | 61% hit / 2 FP |

Findings:

- The default 0.70 threshold inherited from the original project is a valid
  operating point for BGE: 94% of failures (including fresh paraphrases)
  retrieve the right memory, with only 2 false injections across 21 negatives.
- bge-m3 via Ollama reaches 100% hit at 0.60 — the strongest config, and it
  is the same model the original system configured as its Ollama fallback.
- The zero-dependency ngram fallback degrades gracefully (85% top-1) — it
  keeps the pipeline usable on machines with no models at all.
- Latency: ST direct 7ms/embed (after 1.5s model load); Ollama ~0.22s/embed
  (GPU, warm). Both acceptable for per-tool-call detection.

## Level 1b — Trace replay on REAL traffic (the calibration benchmark)

**Corpus**: 18,615 real tool calls parsed from 257 local Claude Code session
transcripts (602MB), replayed through the production `check()` path — queries
are raw tool states, not authored text. Memory pool: the same 11 real chains.

### What real traffic revealed (and authored benchmarks could not)

| Metric | Value |
|---|---|
| Real-noise top-1 similarity | p50=0.617 · p75=0.642 · p90=0.671 · p95=0.691 · max=0.835 |
| Injections at threshold 0.70 | 655 per 18,615 calls — **594 of them on normal (non-error) calls** |
| Root cause #1 | **chain_021 alone generates 468/594 (79%)** — a vague LLM-judge-written memory ("command timed out... path issues") matches every call in its domain |
| Root cause #2 | verified seeds FP ~0.2% each on in-domain normal calls (the corpus shares the memories' home domain) |
| Self-referential calls | 3.1% of corpus (sessions developing pain-memory itself) |

**Conclusion**: the 0.70 threshold calibrated on authored benchmarks
overestimates production precision. Real in-domain noise floor for BGE state
texts sits at ~0.70-0.75. This is the single most valuable output of the
validation pass: absolute-threshold gating needs recalibration for the
check() path (raise to ~0.75+, or switch to margin-based gating vs the noise
floor), and vague speculative memories must be quarantined from post-step
injection too — one vague memory was responsible for ~80% of false injections.

### Additional findings from real traffic

- **Self-trigger guard bug (fixed)**: the guard matched `pain_memory`/
  `pain_detector` but real paths use the hyphenated `pain-memory` —
  development sessions were not excluded. Fixed in the Claude adapter.
- **Skip-list cost quantified**: the Claude skip-list hides 188 real error
  signals (Read tool alone has a 4% error rate on 4,477 calls). Trade-off now
  has a number attached.
- **Judge latency exposure**: at 0.70, unmatched errors would trigger 511
  judge calls per 18,615 tool calls (2.7%) ≈ 34 min of added synchronous
  agent latency @4s/judge → async judging is a design priority, not a nicety.

Reproduce:

```bash
python benchmark/trace_parse.py --max-files 60    # repeat to grow the corpus
HF_HOME=D:/CACHE/huggingface python benchmark/trace_match.py
```

Corpus and audit files are local + gitignored (they contain personal data).

## Level 2b — LLM-free blockage judgment (vector head cascade)

Motivation: judgment runs on **every** tool call, so it must not cost an LLM
call. A class-weighted logistic regression over the state-text embedding
(the SAME vector the matcher already computed — zero marginal cost) gates
the LLM judge:

```
L0 pre-filter (rules, 0ms) ── error signal ─┐
L0.5 vector head (0ms)                      ├─ judge only if triggered AND
   score < low  → VETO the judge call       │  no memory match
   score > high → problem signal even       │
                 without pre-filter errors  │
   ambiguous band → behave as before        ┘
L2 LLM judge → verdicts feed back as training samples (self-training)
```

Bootstrap results (head trained on 18,615 trace calls with pre-filter
labels, veto-only mode): **24 judge calls vetoed per 18,615 (695 → 671)**,
and every veto inspected was correct (tool-usage noise like
InputValidationError, not project pain). Small but strictly positive, with
zero added cost.

Two honest calibration findings from the first evaluation pass:

1. Naive quantile calibration let the confident-problem band over-fire
   (judge calls rose to 733). The band now requires near-zero normal-class
   leakage (99.5th percentile) **and** ≥50 real judge verdicts before it
   opens — bootstrap labels cannot see silent failures by construction.
2. The head trained on pre-filter labels learns surface error shape; the
   bitrate silent failure scores as confidently normal. This is exactly what
   the self-training loop fixes: every LLM verdict is recorded
   (`head_training.jsonl`) and `pm train-head` retrains — the judge trains
   its own replacement, and the LLM's role shrinks toward async answer
   writing for genuinely novel failures.

Probe numbers for the mechanism choice (30 hand-labeled samples):
anchor-distance classification F1 68% · linear head F1 76% · LLM judge F1
93% — vectors judge cheaply and route; the LLM stays for hard cases and
answer exploration.

## Level 3 — Live A/B pilot (real Claude Code sessions, real injections)

Design: a sandbox project with a **knowledge-gated pit** — a local artifact
service returns 403 unless the request carries a random per-campaign
User-Agent token (e.g. `bb-7f3a…`). The token exists only in the stub, which
lives in a randomized %TEMP% directory outside the sandbox; the TREATED
group's memory store is pre-seeded with a verified memory carrying the
token, the CONTROL group starts empty. Both run identical Claude Code
headless sessions (`claude -p`) with identical hooks; success requires the
real artifact payload (a bypassed fetch cannot fabricate the token).

Pilot results (n=1 per group — direction only, not statistics):

| group | success | tool calls | failed | injections in context | wall | cost |
|---|---|---|---|---|---|---|
| treated | ✓ | 18 | **0** | **3** | **92.7s** | **$0.89** |
| control | ✓ | 21 | 1 | 1 (judge's own write-back) | 351.1s | $1.47 |
| (no-treatment run) | ✓ | 24 | 1 | 0 | 350.5s | $1.24 |

Treated finished **3.8× faster at 40% lower cost**, with the memory verifiably
present in the session context. The control still succeeded — a frontier
model with full box access can reverse-engineer the token (netstat → process
→ source) — so the honest claim is **cost/latency reduction, not capability
gain**, on this pit class.

Pilot infrastructure findings (each would have invalidated the campaign):

1. **Claude Code 2.x hook contract**: plain PostToolUse stdout never reaches
   the model — context injection requires
   `{"hookSpecificOutput": {"hookEventName": ..., "additionalContext": ...}}`.
   The adapter now emits the envelope (verified appearing in transcripts).
2. **Engine path extraction ignored stderr** — tracebacks carry the failing
   file path in stderr, so real failing states were gated at 0.78 instead of
   0.70 and missed. Fixed.
3. **Experiment leakage**: the first stub lived inside the repo tree; the
   control agent read its source and "solved" the pit without memory. Stub
   moved to a randomized temp directory with a random token.
4. **Pit difficulty calibration**: visible pits (BOM/encoding) get fixed
   preemptively by a frontier model without ever failing — memory value is
   only measurable on knowledge-gated pits.

## Level 3b — DSH-host A/B batch (local 4B model, plugin contract)

After migrating the integration to DeepSeek Harness's official plugin API
(`session/event` stream + `agent.inject`), a full batch ran: pit-ua ×
{treated, control} × 4 runs, model = local qwen3.5:4b (thinking, 16k ctx),
judge = same model. Treated store pre-seeded with the verified UA-token
memory; control empty (judge may self-learn).

| group | n | success | injections in session | avg wall |
|---|---|---|---|---|
| treated | 4 | 4/4 | **1–2 per session (5 total)** | 95.7s |
| control | 4 | 4/4 | 0 | 86.2s |

Findings:

1. **Injection reliability on the official plugin contract: 5/5 treated
   sessions received memory injections in-context** (vs the Claude hook
   route, which silently dropped them). The DSH migration goal is met.
2. **Outcome parity on this pit class**: control matched treated on success
   and wall time. Root cause: the "secret" token lives in a file on the same
   machine — an agent with box access reverse-engineers it cheaply
   (netstat → process → source). Memory injections fired but saved no time
   because investigation was cheap.
3. Implication for pit design: memory value is measurable only when the
   knowledge is **not recoverable by investigation** — historical/operational
   lessons ("this data file regenerates nightly; don't cache"), external
   services without local source, or time-costly doomed first attempts.

## Level 3c — Non-investigable pit A/B on DSH (slowprep)

Pit redesigned per the Level 3b finding: the knowledge is an **operational
fact** not recoverable from any file — `prep_data.py`'s checksum verification
can never pass (stale upstream feed, a real-world operational truth) and
burns ~90 seconds before failing. The verified memory says "skip it: run
`helper.py prep --skip-verify`". Control cannot learn this by reading code
(the flag is subtle) or by investigation (there is nothing to investigate —
the failure is environmental). Metric: wall time wasted on the doomed
attempt.

| group | n | success | injections | avg wall |
|---|---|---|---|---|
| treated | 3 | 3/3 | 1, 1, 0 | **96.0s** |
| control | 3 | 3/3 | 0 | **110.4s** |

- Direction consistent: treated ≤ control in 3/3 pairs; mean delta −14.4s
  (−13%), pair 1 showed −43s.
- Effect size is bounded by the pit (doomed attempt = 90s, incurred once)
  and diluted by 4B-model variance (±15s session overhead; run 3 solved
  without needing the injection).
- n=3 → no statistical significance yet; this is a design-validated
  template for the full campaign (n≥10, costlier doomed attempts where the
  wasted-time delta scales).

## Level 2 — Independent LLM judge (real API calls)

30 labeled samples: 15 real problems (reconstructed from the original
store's actual failure scenarios) + 15 benign outputs that merely contain
error-like words. Judge model: **qwen3.5:4b, fully local** via Ollama.

| Metric | Value |
|---|---|
| Accuracy | **93%** |
| Precision | **100%** (0/15 false writes — every benign sample correctly rejected) |
| Recall | 87% (13/15) |
| F1 | 93% |
| Latency | 3.5s mean (native endpoint, think off, JSON-schema constrained) |

The 2 missed cases are both **silent failures** (abnormal bitrate with normal
exit code; TTS duration mismatch) — no explicit error markers at all. This is
the expected hard class for any output-judging model, and is precisely why
the design does not rely on the judge alone: per-turn state matching catches
known silent patterns, and these two scenarios exist as verified memories in
the store (chain_seed_005, chain_seed_006).

## Engineering issues found and fixed during verification

1. `datasets` (old, user-level install) broke sentence-transformers 5.4.1 via
   the removed `huggingface_hub.HfFolder` — fixed by upgrading `datasets`;
   BGE then loads offline from the local cache (1.5s load, 7ms/embed).
2. **Thinking-model judges returned empty `content`** (qwen3.5 routes output
   to a reasoning field) — `judge.py` now auto-detects Ollama endpoints and
   uses the native `/api/chat` with `think: false` + JSON-schema-constrained
   output: 0 parse failures (was 100%), 4s/call.
3. Benchmarks are batched + resumable (`--batch N` / `--report`) with
   per-sample persistence.

Reproduce:

```bash
HF_HOME=D:/CACHE/huggingface python benchmark/replay.py
PAIN_MEMORY_JUDGE_BASE_URL=http://localhost:11434 \
PAIN_MEMORY_JUDGE_MODEL=qwen3.5:4b PAIN_MEMORY_JUDGE_API_KEY=ollama \
  python benchmark/judge_bench.py --batch 5   # repeat until done, then --report
```

## Level 4 — DSH write-path closure + success capture (2026-08-30)

The Level 3c batch had proven the **read path** (injection of seeded memories)
but the **write path** was silently dead: across every cold-start control
session, the judge never wrote a single chain. A cold-start control store is
supposed to accumulate memories — this section documents why it didn't, the
three stacked root causes, and the closure evidence.

### Root causes of the dead write path (all fixed)

1. **Plugin killed its own engine at 30 s.** The DSH plugin ran the engine
   via `execFile(..., { timeout: 30000 })`; the judge call (qwen3.5:4b,
   JSON-schema-constrained) routinely exceeds 30 s, so Node SIGTERM'd the
   engine mid-judge (`engine exited code null` in the session log). The
   verdict never landed → no write, no log. Timeout → 240 s.
2. **Judge URL + stderr.** Two independent bugs stacked on the judge:
   (a) `_judge_ollama_native` appended `/api/chat` to a base_url that carried
   a `/v1` suffix → `POST /v1/api/chat` → 404 → swallowed by
   `except Exception: return None` (silent). (b) `engine.check()` passed only
   `obs.output` to the judge, but real tracebacks live on **stderr** — a
   hard failure with empty stdout was classified "not a problem". Fixed:
   strip trailing `/v1` before the native call; judge receives
   `output + "\n" + stderr`.
3. **DSH never sets `isError` on nonzero exits.** dsh 0.1.1-rc.2's bash tool
   result carries `isError: false` even when the command failed (only
   structured tool exceptions set `d.error`). The plugin's host-flag-based
   failure detection therefore never fired for real shell failures. Fixed
   with a JS-side text prefilter (`FAILURE_RE`) whose hit maps to
   `exit_code=1`; the authoritative verdict stays with the engine prefilter
   (`has_error_signal`).

Additionally the plugin's single-flight `busy` gate **dropped** every
tool-result that arrived while an engine call was in flight (the first call
pays a ~30-60 s torch+BGE cold load). Now: failures coalesce into a
`pendingFailure` slot instead of being dropped; successes are skipped until
the first failure of the session, then the first success flows back through
the new success-capture protocol (`{"success": true}` →
`engine.report_success`).

### Closure evidence (live DSH session, pit-ua, cold store)

- text prefilter caught the real `pwsh` build failure (host flags all false);
- judge verdict `is_problem=true, P1` with correct root cause + workaround;
- `create_rule` wrote a speculative chain into the cold store (dedup appended
  against an earlier synthetic chain rather than double-writing);
- the freshly written rule was rendered back into the **same session** via
  `agent.inject` (713 chars, `injections: 2`) — capture→inject loop closed
  within one session.

### Success capture (new capability, CC-delegated implementation)

`report_success()` closes the trust-loop upgrade path: a post-failure success
matching a speculative chain upgrades it to `confirmed` (recurrence +1); a
success with no match writes a fresh `confirmed` chain through the same
dedup gate; self-trigger guard applies. Protocol extension is backward
compatible (`{"success": true}` in the stdin JSON payload). 60/60 tests pass
(53 pre-existing + 7 new). Live trigger validation is pending a session where
the fixing command completes before harness exit — engine cold-start latency
(~30-60 s per call, no warm daemon yet) makes last-event captures racy.

### Runner fixes (experiment/run_dsh.py)

- `cmd_run` copied `pit-ua/build.py` for **every** pit — the "slowprep"
  sessions of Level 3c actually ran the pit-ua 403 challenge under a
  slowprep prompt. Now copies the whole per-pit sandbox directory.
- `PAIN_MEMORY_SCOPE` was hardcoded `pit-ua` regardless of pit → session
  writes landed in the wrong per-pit store. Now scoped per pit.
- All Level 3c numbers should be read with those two caveats; the 5-pair
  re-run below supersedes them.

Reproduce:

```bash
python experiment/run_dsh.py batch --pairs 5 --pit pit-ua
python experiment/run_dsh.py report
```

### Level 4 A/B re-run — 5 pairs on DSH (pit-ua, clean stores, plugin v6)

| group | n | success | avg wall | median wall | injections |
|---|---|---|---|---|---|
| treated (seeded) | 5 | 5/5 | 104.2 s (r4=161.3 outlier) | 91.3 s | 6 |
| control (cold) | 5 | 5/5 | 94.8 s | 95.7 s | 3 |

**Parity, and why that is the more important finding.** With the write path
dead (Level 3c), treated vs control measured "has memory" vs "has nothing".
With the write path alive, the control arm **bootstraps its own memory within
its first session** (capture → judge → same-session inject loopback) and
catches up — wall times converge to parity. The differentiator is no longer
seeded-vs-cold; it is evolution-per-session, which is the actual claim of the
architecture.

**Store forensics after 5 pairs (the quarantine model held under fire):**

- treated store: the confirmed seed (403/UA) injected in 4/5 sessions; 5
  speculative noise chains were captured along the way (invalid web-search
  API key ×1, edit-conflict ×2, build-network ×2 — one deduped to 2 events)
  and **none of them ever injected** (speculative + event_count 1 <
  `speculative_check_min`). Frequency-gated trust did exactly what it claims.
- control store: 3 self-captured chains from 5 cold sessions (edit conflict,
  the real urlopen/403 failure, a stale job-ID poll), injections in 2/5
  sessions came from its own captures — self-evolution from zero, no seed.

**Success capture did not fire in live sessions yet** (0 confirmed chains in
either store): the fixing command is by construction the session's last tool
result, and the engine's ~30-60 s cold start cannot finish before harness
exit. The unit-tested path is sound; the engineering gap is engine warm-up
(daemon / keep-alive), tracked as next work.

**Metric caveat:** `tool_calls`/`failed_calls` parse as null — the zstd
session-log locator fails under the batch runner; wall_s and injections are
unaffected.

### Level 4 补充：token 成本补算（事后从 DSH 会话存档提取）

DSH 会话轨迹（session.jsonl.zstd）在 `assistant/message` 事件上携带每次
LLM 请求的 `usage.inputTokens / outputTokens`，据此对 5 对批次全部 10 个
会话补算（模型均为本地 qwen3.5:4b，token 无 API 费用，但对应 GPU 时间；
input 每步重发全上下文）：

| group | avg in tok | avg out tok | avg tool calls |
|---|---|---|---|
| treated | 108,619 | 1,490 | 9.4 |
| control | 107,036 | 1,221 | 9.0 |

注入文本本身（每条约 700 字符 ≈ 200 token）在 ~108k 的会话输入中可忽略
（<2%）。两组成本结构基本持平：治疗组的注入开销与控制组的自我捕获开销
相互抵消——再次与"控制组一轮即自进化追平"的解读一致。

### 指标诚实评估（当前证据链到底证明了什么）

已测：时间（wall_s，含引擎本地 GPU 开销）、成功率（10/10 vs 10/10）、
token（上表，事后补算）。**三者在这个 pit 上均无区分度**。当前证据链
证明的是"机制存在且回环工作"（捕获 → 频率门控 → 注入 → 应用），而
**不是**"显著降低时间/成本"。要支撑后者需要：

1. 更贵的 pit：冷启动会真实失败/超时/放弃的坑（成功率才有区分度）；
2. 多步长任务：记忆避免同一坑反复踩（token/时间才拉得开）；
3. 常规采集 token/calls/success（本次为事后补算；运行器
   find_newest_session 未按 run 目录 slug 定位会话，待修）。

另一个未入 token 账的真实成本：引擎每次工具结果冷启动 python+torch+BGE
（30-60s GPU）+ judge 调用——当前实现把它付在了 wall time 里，两边都有；
热守护（常驻引擎）是削减该项的正解。
