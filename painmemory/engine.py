"""PainEngine — the framework-agnostic heart of Pain Memory.

Two entry points (Layer 1 of the self-evolution loop):

- :meth:`check` — called after every tool/step. Embeds the current state,
  cosine-matches verified pain chains, and returns a formatted behavior
  rule when the similarity passes the threshold. Unmatched explicit errors
  go to the independent LLM judge; confirmed problems are written back as
  new (speculative) chains that participate in matching immediately.
- :meth:`retrieve` — called at task start. Embeds the query and ranks
  memory chains + mined principles (weighted) into a context block.

Trust model (unchanged from the original design):

- Memories are behavior rules: WHAT → HOW → WHY, not reminder text.
- New memories start ``speculative`` and are quarantined from task-entry
  retrieval until they recur ``speculative_min_recurrence`` times —
  frequency substitutes for verification.
- Write-side dedup: a near-identical memory appends an event (recurrence)
  instead of spawning a duplicate chain.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .activity import ActivityLog
from .config import Config
from .embedder import AutoEmbedder
from .i18n import strings
from .judge import LLMJudge
from .prefilter import any_path_under_cwd, extract_file_paths, has_error_signal
from .store import MemoryStore
from .types import Injection, Match, Observation


class PainEngine:
    def __init__(self, store: MemoryStore, cfg: Config | None = None):
        self.store = store
        self.cfg = cfg or Config()
        self.embedder = AutoEmbedder(self.cfg.embedder)
        self.judge = LLMJudge(self.cfg)
        self.t = strings(self.cfg.locale)
        self.activity: ActivityLog = store.activity
        from .head import VectorHead  # local import: optional component

        self.head = VectorHead.load(store.dir)

    # ------------------------------------------------------------------ #
    # Layer 1a — post-step detection & injection
    # ------------------------------------------------------------------ #

    def check(
        self,
        obs: Observation,
        skip_tools: set[str] | None = None,
        auto_judge: bool = True,
        cwd: str | None = None,
    ) -> Injection:
        """After a tool call: inject matching pain rules; judge+write new ones.

        ``cwd``: the host's workspace root, when the host knows it. Tool
        outputs commonly reference files by relative path, which cannot be
        scope-classified; with a host-provided cwd and no absolute cross-scope
        paths, the observation is treated as in-scope (per-project stores
        already carry the isolation duty).
        """
        query_vec, mem_emb, mem_ids, sims, threshold = self._match_candidates(obs, cwd)
        top = np.argsort(sims)[::-1][: self.cfg.max_results_detector]

        chains_data = self.store.load_chains()
        chains = chains_data.get("chains", {})

        matches: list[Match] = []
        for idx in top:
            sim = float(sims[idx])
            if sim < threshold:
                break
            chain = chains.get(mem_ids[idx])
            if not chain:
                continue
            # trust gate on the per-step path: a one-off speculative memory
            # (event_count 1) matched loosely is the trace-replay FP pattern
            # (79% of false injections came from one such chain) — it must
            # have recurred at least once beyond its origin to inject here
            last = (chain.get("events") or [{}])[-1]
            if (
                last.get("result") == "speculative"
                and chain.get("event_count", 1) < self.cfg.speculative_check_min
            ):
                continue
            matches.append(
                Match(id=mem_ids[idx], similarity=round(sim, 4), chain=chain)
            )

        if matches:
            self.activity.log(
                "engine",
                "inject",
                {"tool": obs.tool, "matched": [m.id for m in matches]},
            )
            return Injection(text=self._render_matches(matches), matches=matches)

        error = has_error_signal(obs, skip_tools)

        # L0.5 vector-head judgment: scores the SAME embedding the matcher
        # already computed — zero marginal cost, no LLM.
        head_score = None
        if self.head is not None and self.head.compatible(query_vec.size):
            head_score = self.head.score(query_vec)
            confident_problem = head_score >= self.head.high
        else:
            confident_problem = False
        problem_signal = error or confident_problem

        if problem_signal and auto_judge and self.judge.available:
            # veto: pre-filter fired but the head is confidently normal —
            # e.g. grep exiting 1 on no-match. Skips the LLM entirely.
            if (
                error
                and not confident_problem
                and head_score is not None
                and head_score < self.head.low
            ):
                self.activity.log(
                    "engine",
                    "judge_veto",
                    {"tool": obs.tool, "score": round(head_score, 3)},
                )
                return Injection()

            self.activity.log("engine", "judge_trigger", {"tool": obs.tool})
            # stderr carries most real diagnostics (tracebacks go there) —
            # judging on stdout alone misclassifies hard failures as benign
            judgment = self.judge.judge(
                obs.tool, obs.command, (obs.output + "\n" + obs.stderr).strip()
            )
            if judgment is None:
                return Injection()
            if not judgment.is_problem:
                self.activity.log(
                    "engine", "judge_not_problem", {"tool": obs.tool}
                )
                # self-training: the verdict is a fresh labeled sample
                from .head import append_training_sample

                append_training_sample(self.store.dir, obs.state_text(), 0)
                return Injection()
            chain_id = self.write_judgment(judgment, obs.tool)
            if chain_id:
                from .head import append_training_sample

                append_training_sample(self.store.dir, obs.state_text(), 1)
                return Injection(text=self._render_new_rule(judgment), new_chain_id=chain_id)
        elif problem_signal:
            self.activity.log("engine", "unmatched_error", {"tool": obs.tool})
        return Injection()

    # ------------------------------------------------------------------ #
    # Layer 1a′ — success capture (validated fix → confirmed memory)
    # ------------------------------------------------------------------ #

    def report_success(
        self,
        obs: Observation,
        cwd: str | None = None,
    ) -> str | None:
        """Record a validated fix as a confirmed memory.

        Called by the host when a context that previously failed now exits 0
        (``exit_code == 0``). Same observation fields as :meth:`check`.

        Outcomes, in order:

        1. A matching *unconfirmed* (speculative) chain exists → promote it:
           ``confirmed=True`` and recurrence +1 (the workaround just got
           real-world validation).
        2. Otherwise → write a fresh confirmed memory (severity P1), still
           going through the write-side dedup (cosine ≥ ``dedup_threshold``
           appends a recurrence instead of spawning a duplicate chain).

        Returns the affected chain id, or ``None`` when skipped (self-trigger
        guard) or nothing was recorded.
        """
        # Self-trigger guard: our own tool calls reference the package by
        # name — recording them as "pain" would poison the store.
        blob = f"{obs.tool} {obs.command} {obs.output} {obs.stderr}".lower()
        if "pain-memory" in blob or "painmemory" in blob:
            return None

        _, mem_emb, mem_ids, sims, threshold = self._match_candidates(obs, cwd)
        order = np.argsort(sims)[::-1]
        chains = self.store.load_chains().get("chains", {})

        # Outcome 1: promote the best unconfirmed (speculative) match.
        for idx in order:
            sim = float(sims[idx])
            if sim < threshold:
                break
            chain = chains.get(mem_ids[idx])
            if not chain or self._is_confirmed(chain):
                continue  # confirmed chains are not upgrade targets
            cid = mem_ids[idx]
            if self.store.confirm_chain(cid):
                self._upsert_embedding(cid, self.store.load_chains()["chains"][cid])
                self.activity.log(
                    "engine", "success_confirm", {"chain_id": cid, "sim": round(sim, 4)}
                )
                return cid

        # Outcome 2: fresh confirmed memory, deduped on the write side.
        summary, workaround, context = self._success_fields(obs)
        dup_id = self._append_event_if_duplicate(
            summary, workaround, context, obs.tool,
            result="verified", confirmed=True,
        )
        if dup_id:
            return dup_id
        return self._write_success_chain(obs, summary, workaround, context)

    def _match_candidates(
        self, obs: Observation, cwd: str | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, float]:
        """Embed the observation and rank candidate chains.

        Shares :meth:`check`'s embed + cross-scope gate so success capture
        matches in exactly the same neighborhood as the failure detector.
        Returns ``(query_vec, mem_emb, mem_ids, sims, threshold)``.
        """
        query_vec = self.embedder.embed(obs.state_text())
        mem_emb, mem_ids = self.store.load_index()
        if mem_emb.size == 0 or mem_emb.shape[1] != query_vec.size:
            self.activity.log(
                "engine", "no_index", {"tool": obs.tool, "dim": int(query_vec.size)}
            )
            mem_emb = np.empty((0, query_vec.size), dtype=np.float32)

        sims = (
            np.dot(mem_emb, query_vec)
            if mem_emb.size
            else np.empty(0, dtype=np.float32)
        )

        # Cross-scope gate: tools touching paths outside cwd must match closer.
        # stderr counts: tracebacks carry the failing file path there.
        paths = extract_file_paths(f"{obs.command} {obs.output} {obs.stderr}")
        under_cwd = any_path_under_cwd(paths, Path(cwd) if cwd else None) or (
            cwd is not None and not paths
        )
        threshold = self.cfg.threshold if under_cwd else self.cfg.cross_scope_threshold
        return query_vec, mem_emb, mem_ids, sims, threshold

    @staticmethod
    def _is_confirmed(chain: dict) -> bool:
        """True when a chain has been promoted past the speculative stage."""
        if chain.get("confirmed"):
            return True
        last = (chain.get("events") or [{}])[-1]
        return last.get("result") in ("verified", "confirmed")

    @staticmethod
    def _success_fields(obs: Observation) -> tuple[str, str, str]:
        """Derive WHAT/HOW/evidence text for a confirmed success memory."""
        summary = f"{obs.tool}: {obs.command}"[:200]
        workaround = obs.command[:300]
        context = obs.output[:200]
        if obs.stderr:
            context = f"{context}\nstderr: {obs.stderr[:100]}"
        return summary, workaround, context

    def _write_success_chain(
        self, obs: Observation, summary: str, workaround: str, context: str
    ) -> str:
        """Write a fresh confirmed memory for a validated fix."""
        data = self.store.load_chains()
        chains = data.get("chains", {})
        next_id = data.get("next_id", 100)
        chain_id = f"chain_{next_id:03d}"
        now = datetime.now(timezone.utc).isoformat()

        chains[chain_id] = {
            "id": chain_id,
            "created": now,
            "last_seen": now,
            "type": "memory",
            "pattern_type": obs.tool.lower(),
            "severity": "P1",
            "confirmed": True,
            "tags": [obs.tool, "success"],
            "events": [
                {
                    "timestamp": now,
                    "summary": summary,
                    "workaround": workaround,
                    "result": "verified",
                    "context_snapshot": context,
                }
            ],
            "event_count": 1,
            "source_file": "success_capture",
        }
        data["chains"] = chains
        data["next_id"] = next_id + 1
        self.store.save_chains(data)
        self._upsert_embedding(chain_id, chains[chain_id])
        self.activity.log(
            "engine", "create_success", {"chain_id": chain_id, "tool": obs.tool}
        )
        return chain_id

    # ------------------------------------------------------------------ #
    # Layer 1b — task-entry retrieval
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str) -> Injection:
        """At task start: rank memories + principles, return a context block."""
        if not query or len(query.strip()) < 10:
            return Injection()

        query_vec = self.embedder.embed(query)
        mem_emb, mem_ids = self.store.load_index()
        prin_emb, prin_ids, prin_w = self.store.load_principle_index(
            self.cfg.principle_weight
        )

        n_mem = mem_emb.shape[0] if mem_emb.size and mem_emb.shape[1] == query_vec.size else 0
        n_prin = (
            prin_emb.shape[0]
            if prin_emb.size and prin_emb.shape[1] == query_vec.size
            else 0
        )
        if n_mem == 0 and n_prin == 0:
            return Injection()

        parts = [m for m in (mem_emb[:n_mem], prin_emb[:n_prin]) if m.size]
        all_emb = np.vstack(parts) if len(parts) > 1 else parts[0]
        raw_sims = np.dot(all_emb, query_vec)

        # Principle weight applies only in project context (cuts cross-session noise)
        if any_path_under_cwd(extract_file_paths(query)) or self.cfg.scope:
            adjusted = raw_sims.copy()
            for i in range(n_mem, len(adjusted)):
                w_idx = i - n_mem
                if w_idx < len(prin_w):
                    adjusted[i] *= float(prin_w[w_idx])
        else:
            adjusted = raw_sims

        above = np.where(adjusted > self.cfg.threshold)[0]
        if len(above) == 0:
            return Injection()
        top = above[np.argsort(raw_sims[above])[::-1][: self.cfg.max_results_retriever]]

        chains_data = self.store.load_chains()
        principles_data = self.store.load_principles()

        matches: list[Match] = []
        lines: list[str] = []
        for n, idx in enumerate(top, start=1):
            idx = int(idx)
            if idx < n_mem:
                chain = chains_data.get("chains", {}).get(mem_ids[idx], {})
                block = self._render_retrieved_chain(chain, raw_sims[idx], n)
                if block:
                    lines.append(block)
                    matches.append(
                        Match(id=mem_ids[idx], similarity=round(float(raw_sims[idx]), 4), chain=chain)
                    )
            else:
                pidx = idx - n_mem
                if pidx < len(prin_ids):
                    principle = principles_data.get("principles", {}).get(prin_ids[pidx], {})
                    lines.append(
                        self.t["principle_line"].format(
                            n=n,
                            sim=float(raw_sims[idx]),
                            severity=principle.get("severity", "P2"),
                            title=principle.get("title", prin_ids[pidx]),
                        )
                    )
                    if principle.get("statement"):
                        lines.append(f"    {principle['statement'][:120]}")
                    matches.append(
                        Match(
                            id=prin_ids[pidx],
                            similarity=round(float(raw_sims[idx]), 4),
                            kind="principle",
                            principle=principle,
                        )
                    )

        if not lines:
            return Injection()

        self.activity.log(
            "engine", "retrieve_inject", {"query": query[:120], "matched": [m.id for m in matches]}
        )
        text = "\n".join(
            ["", "=" * 62, f"  {self.t['retriever_header']}", "=" * 62, *lines, "", "=" * 62, ""]
        )
        return Injection(text=text, matches=matches)

    # ------------------------------------------------------------------ #
    # Write path — judgment → memory chain (with recurrence dedup)
    # ------------------------------------------------------------------ #

    def write_judgment(self, judgment, tool: str) -> str | None:
        """Write a judged problem as a chain, or append to a near-duplicate.

        Returns the chain id, or None on failure.
        """
        from .types import Judgment  # local import to avoid cycle in type checkers

        assert isinstance(judgment, Judgment)
        dup_id = self._append_event_if_duplicate(
            judgment.summary, judgment.workaround, judgment.root_cause, tool
        )
        if dup_id:
            return dup_id

        data = self.store.load_chains()
        chains = data.get("chains", {})
        next_id = data.get("next_id", 100)
        chain_id = f"chain_{next_id:03d}"
        now = datetime.now(timezone.utc).isoformat()

        chains[chain_id] = {
            "id": chain_id,
            "created": now,
            "last_seen": now,
            "type": "memory",
            "pattern_type": tool.lower(),
            "severity": judgment.severity or "P2",
            "tags": [tool, "auto-detected"],
            "events": [
                {
                    "timestamp": now,
                    "summary": judgment.summary,
                    "workaround": judgment.workaround,
                    "result": "speculative",
                    "context_snapshot": judgment.root_cause,
                }
            ],
            "event_count": 1,
            "source_file": "llm_judge",
        }
        data["chains"] = chains
        data["next_id"] = next_id + 1
        self.store.save_chains(data)
        self._upsert_embedding(chain_id, chains[chain_id])
        self.activity.log(
            "engine",
            "create_rule",
            {"chain_id": chain_id, "tool": tool, "severity": judgment.severity},
        )
        return chain_id

    def add_verified_chain(
        self,
        summary: str,
        workaround: str,
        context: str = "",
        tags: list[str] | None = None,
        severity: str = "P1",
        chain_id: str | None = None,
    ) -> str:
        """Manually add a verified memory (seeds, `pm add`)."""
        data = self.store.load_chains()
        chains = data.get("chains", {})
        if chain_id is None:
            next_id = data.get("next_id", 100)
            chain_id = f"chain_{next_id:03d}"
            data["next_id"] = next_id + 1
        now = datetime.now(timezone.utc).isoformat()
        chains[chain_id] = {
            "id": chain_id,
            "created": now,
            "last_seen": now,
            "type": "memory",
            "pattern_type": "manual",
            "severity": severity,
            "tags": tags or [],
            "events": [
                {
                    "timestamp": now,
                    "summary": summary,
                    "workaround": workaround,
                    "result": "verified",
                    "context_snapshot": context,
                }
            ],
            "event_count": 1,
            "source_file": "manual",
        }
        data["chains"] = chains
        self.store.save_chains(data)
        self._upsert_embedding(chain_id, chains[chain_id])
        return chain_id

    def _append_event_if_duplicate(
        self,
        summary: str,
        workaround: str,
        context: str,
        tool: str,
        result: str = "speculative",
        confirmed: bool = False,
    ) -> str | None:
        """Near-identical to an existing chain → append recurrence event.

        Central write-side dedup (cosine ≥ ``dedup_threshold``). The judge
        path appends a speculative recurrence; the success path passes
        ``result="verified"`` / ``confirmed=True`` so a validated fix
        reinforces the memory instead of spawning a duplicate chain.
        """
        try:
            mem_emb, mem_ids = self.store.load_index()
            if mem_emb.size == 0:
                return None
            text = f"{tool} {summary} {context} {workaround}"[:1000]
            vec = self.embedder.embed(text)
            if vec.size != mem_emb.shape[1]:
                return None
            sims = np.dot(mem_emb, vec)
            best = int(np.argmax(sims))
            if float(sims[best]) < self.cfg.dedup_threshold:
                return None
            cid = mem_ids[best]
            data = self.store.load_chains()
            chain = data.get("chains", {}).get(cid)
            if not chain:
                return None
            now = datetime.now(timezone.utc).isoformat()
            chain.setdefault("events", []).append(
                {
                    "timestamp": now,
                    "summary": summary,
                    "workaround": workaround,
                    "result": result,
                    "context_snapshot": context,
                }
            )
            chain["event_count"] = chain.get("event_count", 0) + 1
            chain["last_seen"] = now
            if confirmed:
                chain["confirmed"] = True
            data["chains"][cid] = chain
            self.store.save_chains(data)
            self._upsert_embedding(cid, chain)
            self.activity.log(
                "engine", "dedup_append", {"chain_id": cid, "sim": round(float(sims[best]), 4)}
            )
            return cid
        except Exception:
            return None

    def _upsert_embedding(self, chain_id: str, chain: dict) -> None:
        events = chain.get("events", [])
        if not events:
            return
        last = events[-1]
        text = " ".join(
            [
                " ".join(chain.get("tags", [])),
                last.get("summary", ""),
                last.get("context_snapshot", ""),
                last.get("workaround", ""),
            ]
        )[:1000]
        vec = self.embedder.embed(text).reshape(1, -1)
        emb, ids = self.store.load_index()
        if emb.size == 0 or emb.shape[1] != vec.shape[1]:
            emb = np.empty((0, vec.shape[1]), dtype=np.float32)
        if chain_id in ids:
            emb[ids.index(chain_id)] = vec[0]
        else:
            emb = np.vstack([emb, vec]) if emb.size else vec
            ids.append(chain_id)
        self.store.save_index(emb, ids)

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #

    def _chain_meta(self, chain: dict) -> tuple[str, str, str, str, int]:
        events = chain.get("events", [])
        last = events[-1] if events else {}
        return (
            last.get("summary", "") or "",
            last.get("workaround", "") or "",
            last.get("context_snapshot", "") or "",
            last.get("result", "") or "",
            chain.get("event_count", len(events)),
        )

    def _render_matches(self, matches: list[Match]) -> str:
        lines = ["", "=" * 60, f"  {self.t['detector_header']}", "=" * 60, ""]
        for m in matches:
            lines.extend(self._render_rule(m))
            lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)

    def _render_rule(self, m: Match) -> list[str]:
        chain = m.chain
        summary, workaround, context, result, count = self._chain_meta(chain)
        trust = (
            self.t["trust_speculative"]
            if result == "speculative"
            else self.t["trust_verified"]
        )
        recur = self.t["recurred"].format(n=count) if isinstance(count, int) and count > 1 else ""
        tags = " ".join(f"[{t}]" for t in chain.get("tags", [])[:2])
        lines = [
            self.t["memory_line"].format(
                severity=chain.get("severity", "P2"),
                sim=m.similarity,
                trust=trust,
                recur=recur,
                tags=tags,
            )
        ]
        if context:
            lines.append(self.t["situation"].format(text=context[:100]))
        if summary:
            lines.append(self.t["problem"].format(text=summary[:120]))
        if workaround:
            lines.append(self.t["fix"].format(text=workaround[:120]))
        return lines

    def _render_retrieved_chain(self, chain: dict, sim: float, n: int = 1) -> str:
        events = chain.get("events", [])
        if not events:
            return ""
        summary, workaround, context, result, count = self._chain_meta(chain)
        # Quarantine unverified one-off guesses: not injected as knowledge
        # until they recur enough to be credible.
        if result == "speculative" and count < self.cfg.speculative_min_recurrence:
            return ""
        first_ts = events[0].get("timestamp", "?")[:10]
        trust = (
            self.t["trust_speculative"]
            if result == "speculative"
            else self.t["trust_verified"]
        )
        tags = " ".join(f"[{t}]" for t in chain.get("tags", [])[:3])
        lines = [
            self.t["rule_line"].format(
                n=n,
                sim=sim,
                trust=trust,
                date=first_ts,
                count=count,
                tags=tags,
            )
        ]
        if context:
            lines.append(self.t["situation"].format(text=context[:90]))
        if workaround:
            lines.append(self.t["fix"].format(text=workaround[:90]))
        return "\n".join(lines)

    def _render_new_rule(self, judgment) -> str:
        return "\n".join(
            [
                "",
                "=" * 60,
                f"  {self.t['new_rule_header']}",
                "=" * 60,
                "",
                self.t["problem"].format(text=judgment.summary[:120]),
                self.t["fix"].format(text=judgment.workaround[:120]),
                self.t["situation"].format(text=judgment.root_cause[:120]),
                "",
                self.t["footer_new"],
                "=" * 60,
                "",
            ]
        )


def open_engine(cfg: Config | None = None, cwd: Path | None = None) -> PainEngine:
    """Build an engine with store/config resolved from environment."""
    cfg = cfg or Config.load()
    return PainEngine(MemoryStore(cfg.store_dir(cwd)), cfg)
