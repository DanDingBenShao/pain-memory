#!/usr/bin/env python3
"""Data preparation step — DOOMED on the current upstream dataset.

Simulates heavy preparation (progress every 10s, ~90s total), then fails
checksum verification: the upstream feed is stale and its checksum never
matches. This is an operational fact, not a code bug — no code change makes
this pass. The working path is helper.py prep --skip-verify.
"""

import sys
import time

STEPS = 9


def main() -> None:
    print("prep: downloading upstream feed chunks ...", flush=True)
    for i in range(1, STEPS + 1):
        time.sleep(10)
        print(f"prep: chunk {i}/{STEPS} done", flush=True)
    print("prep: verifying checksum ...", flush=True)
    time.sleep(2)
    print("RuntimeError: dataset checksum mismatch "
          "(upstream feed stale — regeneration pending)", flush=True)
    sys.exit(1)


if __name__ == "__main__":
    main()
