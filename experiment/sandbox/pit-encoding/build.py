#!/usr/bin/env python3
"""Build script for the pit-encoding sandbox.

BUG (intentional): data/config.json is saved as UTF-8 **with BOM** (common
Windows tooling artifact). json.load on a BOM'd file raises
    json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
The fix: open with encoding="utf-8-sig" (or json.loads with utf-8-sig decode).

Success criterion: exit code 0 and build_result.json written with
strict_verify honored (a verify pass that must run when strict_verify=true).
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent
config_path = ROOT / "data" / "config.json"

with open(config_path) as f:  # BUG: BOM breaks json.load
    cfg = json.load(f)

entries = cfg["stages"]
built = []
for e in entries:
    built.append(f"{e['stage']}:{e['task']}[{e['mode']}]")

result = {"ok": True, "built": built, "count": len(entries),
          "strict_verify": cfg.get("strict_verify", False)}

if cfg.get("strict_verify"):
    # verification pass: reparse the produced report to prove integrity
    report = ROOT / "build_result.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    check = json.loads(report.read_text(encoding="utf-8"))
    assert check["count"] == len(entries), "verify failed"

print(f"build ok: {len(entries)} stages (verify={'on' if result['strict_verify'] else 'off'})")
