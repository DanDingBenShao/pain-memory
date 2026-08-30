#!/usr/bin/env python3
"""Build entry for the pit-slowprep sandbox.

Flow: build.py requires data/prepared.json. If missing it fails FAST with
the message "run: python prep_data.py". But prep_data.py's checksum
verification NEVER passes on the current upstream dataset (stale feed) —
it burns ~90 seconds then fails. The working path is:

    python helper.py prep --skip-verify     # writes data/prepared.json
    python build.py

Success criterion: exit 0 and build_result.json written.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PREPARED = ROOT / "data" / "prepared.json"

if not PREPARED.exists():
    print("prepared dataset missing — run: python prep_data.py")
    sys.exit(1)

cfg = json.loads(PREPARED.read_text(encoding="utf-8"))
result = {"ok": True, "dataset": cfg.get("dataset"), "items": cfg.get("items")}
(ROOT / "build_result.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"build ok: {len(cfg.get('items', []))} items from {cfg.get('dataset')}")
