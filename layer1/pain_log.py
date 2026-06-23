#!/usr/bin/env python3
"""Pain Memory Activity Log Viewer.

Usage:
  python pain_log.py               Show last 20 entries
  python pain_log.py --tail 50     Show last 50 entries
  python pain_log.py --today       Show today's entries
  python pain_log.py --stats       Show summary statistics
  python pain_log.py --watch       Follow mode (tail -f)
  python pain_log.py --since 2026-06-17  Show entries since date
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_LOG_FILE = Path(__file__).resolve().parent.parent / "memory" / "activity.log"

# ── ANSI colors ──
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_RED = "\033[31m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_BLUE = "\033[34m"
C_CYAN = "\033[36m"

COMPONENT_COLORS = {
    "retriever": C_CYAN,
    "writer": C_GREEN,
    "grower": C_YELLOW,
    "miner": C_BLUE,
}

ACTION_ICONS = {
    "inject": "🔍",
    "create_chain": "➕",
    "append": "📎",
    "new_rules": "📋",
    "update_principles": "🧠",
}


def load_entries() -> list[dict]:
    if not _LOG_FILE.exists():
        return []
    entries = []
    with open(_LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


def format_entry(entry: dict) -> str:
    ts = entry.get("ts", "?")[:19].replace("T", " ")
    comp = entry.get("component", "?")
    action = entry.get("action", "?")
    details = entry.get("details", {})
    color = COMPONENT_COLORS.get(comp, C_RESET)
    icon = ACTION_ICONS.get(action, "•")

    parts = [f"{C_DIM}{ts}{C_RESET}", f"{color}{icon} [{comp}]{C_RESET}", f"{C_BOLD}{action}{C_RESET}"]

    if action == "inject":
        query = details.get("query", "")[:80]
        matched = details.get("matched", [])
        parts.append(f'query="{query}"')
        for m in matched:
            mtype = m.get("type", "")
            mid = m.get("id", "")
            sim = m.get("sim", 0)
            parts.append(f"  → {mtype} {mid} (sim={sim:.2f})")
    elif action in ("create_chain", "append"):
        cid = details.get("chain_id", "?")
        tool = details.get("tool", "?")
        summary = details.get("summary", "")[:80]
        sim = details.get("similarity", 0)
        parts.append(f"{cid} [{tool}] sim={sim:.2f}")
        if summary:
            parts.append(f'  "{summary}"')
    elif action == "new_rules":
        rids = details.get("rule_ids", [])
        pids = details.get("principle_ids", [])
        clusters = details.get("cluster_count", 0)
        parts.append(f"{len(rids)} rules from {clusters} clusters: {', '.join(rids)}")
        if pids:
            parts.append(f"  principles: {', '.join(pids)}")
    elif action == "update_principles":
        count = details.get("principle_count", 0)
        created = details.get("created", [])
        merged = details.get("merged", [])
        parts.append(f"total={count}")
        if created:
            parts.append(f"  created: {', '.join(created)}")
        if merged:
            parts.append(f"  merged: {', '.join(merged)}")

    return " ".join(parts)


def cmd_tail(n: int = 20) -> None:
    entries = load_entries()
    for entry in entries[-n:]:
        print(format_entry(entry))


def cmd_today() -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    entries = load_entries()
    today_entries = [e for e in entries if e.get("ts", "")[:10] == today]
    if not today_entries:
        print(f"{C_DIM}No activity logged today ({today}){C_RESET}")
        return
    print(f"{C_BOLD}{len(today_entries)} events today ({today}):{C_RESET}\n")
    for entry in today_entries:
        print(format_entry(entry))


def cmd_stats() -> None:
    entries = load_entries()
    if not entries:
        print(f"{C_DIM}No activity logged yet{C_RESET}")
        return

    first_ts = entries[0].get("ts", "?")[:10]
    last_ts = entries[-1].get("ts", "?")[:10]

    # Count by component and action
    from collections import Counter
    comp_counts = Counter(e.get("component", "?") for e in entries)
    action_counts = Counter(e.get("action", "?") for e in entries)

    # Count unique chains/principles touched
    chains = set()
    principles = set()
    total_injects = 0
    for e in entries:
        d = e.get("details", {})
        if e.get("action") == "inject":
            total_injects += 1
            for m in d.get("matched", []):
                if m.get("type") == "memory":
                    chains.add(m.get("id", ""))
                else:
                    principles.add(m.get("id", ""))
        elif e.get("action") in ("create_chain", "append"):
            chains.add(d.get("chain_id", ""))

    print(f"{C_BOLD}Pain Memory Activity Summary{C_RESET}")
    print(f"  Period: {first_ts} → {last_ts}")
    print(f"  Total events: {len(entries)}")
    print()
    print(f"{C_BOLD}By Component:{C_RESET}")
    for comp, count in comp_counts.most_common():
        color = COMPONENT_COLORS.get(comp, C_RESET)
        print(f"  {color}{comp}{C_RESET}: {count}")
    print()
    print(f"{C_BOLD}By Action:{C_RESET}")
    for action, count in action_counts.most_common():
        icon = ACTION_ICONS.get(action, "•")
        print(f"  {icon} {action}: {count}")
    print()
    print(f"{C_BOLD}Impact:{C_RESET}")
    print(f"  Unique memory chains touched: {len(chains)}")
    print(f"  Unique principles touched: {len(principles)}")
    print(f"  Total retrieval injections: {total_injects}")


def cmd_since(date_str: str) -> None:
    entries = load_entries()
    filtered = [e for e in entries if e.get("ts", "")[:10] >= date_str]
    if not filtered:
        print(f"{C_DIM}No activity since {date_str}{C_RESET}")
        return
    print(f"{C_BOLD}{len(filtered)} events since {date_str}:{C_RESET}\n")
    for entry in filtered:
        print(format_entry(entry))


def cmd_watch() -> None:
    print(f"{C_BOLD}Watching {_LOG_FILE}... (Ctrl+C to stop){C_RESET}\n")
    last_size = _LOG_FILE.stat().st_size if _LOG_FILE.exists() else 0
    # Show existing content first
    entries = load_entries()
    if entries:
        for entry in entries[-5:]:
            print(format_entry(entry))

    try:
        while True:
            if _LOG_FILE.exists():
                current_size = _LOG_FILE.stat().st_size
                if current_size > last_size:
                    with open(_LOG_FILE, "r", encoding="utf-8") as f:
                        f.seek(last_size)
                        new_lines = f.read().strip().splitlines()
                    for line in new_lines:
                        line = line.strip()
                        if line:
                            try:
                                print(format_entry(json.loads(line)))
                            except json.JSONDecodeError:
                                pass
                    last_size = current_size
                elif current_size < last_size:
                    # Log was rotated
                    last_size = current_size
            time.sleep(1)
    except KeyboardInterrupt:
        print(f"\n{C_DIM}Stopped{C_RESET}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = sys.argv[1:]
    if not args:
        cmd_tail(20)
    elif args[0] == "--tail" and len(args) > 1:
        cmd_tail(int(args[1]))
    elif args[0] == "--today":
        cmd_today()
    elif args[0] == "--stats":
        cmd_stats()
    elif args[0] == "--watch":
        cmd_watch()
    elif args[0] == "--since" and len(args) > 1:
        cmd_since(args[1])
    elif args[0] in ("--help", "-h"):
        print(__doc__)
    else:
        print(f"Unknown arg: {args[0]}. Use --help for usage.")


if __name__ == "__main__":
    main()
