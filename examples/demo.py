#!/usr/bin/env python3
"""Zero-dependency end-to-end demo of Pain Memory.

Run:  python examples/demo.py

Scenario: an agent keeps hitting the same failing build. Watch Pain Memory
catch the second occurrence, grow a pattern rule from repeated pain, and
distill it into a principle — all offline (char n-gram embedder, no API
keys, no model downloads).
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Isolated store so the demo never touches real memory
os.environ["PAIN_MEMORY_HOME"] = str(Path(tempfile.mkdtemp(prefix="pain_demo_")))
os.environ["PAIN_MEMORY_SCOPE"] = "demo"

from painmemory.config import Config          # noqa: E402
from painmemory.embedder import NgramEmbedder  # noqa: E402
from painmemory.engine import PainEngine       # noqa: E402
from painmemory.grower import PatternGrower    # noqa: E402
from painmemory.miner import PrincipleMiner    # noqa: E402
from painmemory.store import MemoryStore       # noqa: E402
from painmemory.types import Observation       # noqa: E402


def banner(title: str) -> None:
    print(f"\n{'=' * 64}\n  {title}\n{'=' * 64}")


def main() -> None:
    cfg = Config.load()  # honors PAIN_MEMORY_HOME / PAIN_MEMORY_SCOPE above
    cfg.threshold = 0.30  # n-gram embeddings score lower than model ones
    cfg.cross_scope_threshold = 0.30
    engine = PainEngine(MemoryStore(cfg.store_dir()), cfg)
    engine.embedder = NgramEmbedder()

    # A manually verified memory (in production this comes from seeds or the judge)
    engine.add_verified_chain(
        summary="vite build fails: npm ERR! missing script build (stale cache)",
        workaround="clear the npm cache, verify package.json scripts, retry",
        context="environment state, not code",
        tags=["vite", "build"],
        severity="P1",
    )

    banner("Step 1 — agent runs a failing build (first time)")
    inj = engine.check(Observation(
        tool="Bash", command="npm run build", exit_code=1,
        stderr="npm ERR! missing script: build"))
    print(inj.text or "(silent — first occurrence)")

    banner("Step 2 — agent runs a similar failing build later, in another task")
    inj = engine.check(Observation(
        tool="Bash", command="npm run build --verbose", exit_code=1,
        stderr="npm ERR! missing script: build\nsh: vite: command not found"))
    print(inj.text or "(silent)")

    banner("Step 3 — task-entry retrieval: agent asks how to fix the build")
    inj = engine.retrieve("the vite build command fails, how do I fix npm build?")
    print(inj.text or "(no relevant memories)")

    banner("Step 4 — Layer 2: three similar pains cluster into a pattern rule")
    for i in range(2):  # two more similar pains → cluster of 3
        engine.add_verified_chain(
            summary=f"vite build fails: npm ERR! missing script build (case {i})",
            workaround="clear the npm cache, verify package.json scripts, retry",
            context="environment state, not code",
            tags=["vite", "build"],
        )
    summary = PatternGrower(engine.store, engine.embedder).grow()
    print(summary["message"])
    for rule in engine.store.load_rules():
        print(f"\n  {rule['id']} [{rule['severity']} conf={rule['confidence']}]:")
        print("  " + rule["warning"].replace("\n", "\n  "))

    banner("Step 5 — Layer 3: consolidate rules into principles that feed back")
    summary = PrincipleMiner(engine.store, engine.embedder).mine()
    print(f"principles: {summary['principles_before']} → {summary['principles_after']}")
    for pid, p in engine.store.load_principles()["principles"].items():
        print(f"\n  {pid} — {p['title']}")
        print(f"  covers rules: {p.get('source_rules', [])}")
        print(f"  {p['statement'][:100]}")

    banner(f"Store: {engine.store.dir}")


if __name__ == "__main__":
    main()
