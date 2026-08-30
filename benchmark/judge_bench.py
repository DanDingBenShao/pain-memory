#!/usr/bin/env python3
"""Level-2 benchmark: the independent LLM judge against a real API.

30 labeled samples (15 real problems drawn from the original store's actual
failure scenarios + 15 benign outputs that merely contain error-ish words).

Batched + resumable by design:
  python benchmark/judge_bench.py --batch 5     # judge next 5 unjudged samples
  python benchmark/judge_bench.py --report      # aggregate all judged so far

Each verdict is appended to benchmark/results_judge.jsonl immediately, so
any run can be interrupted without losing progress.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from painmemory.config import Config  # noqa: E402
from painmemory.judge import LLMJudge  # noqa: E402

RESULTS = Path(__file__).parent / "results_judge.jsonl"

# (label, tool, command, output)  — label True = real problem
SAMPLES = [
    # ---- real problems (15) ----
    (True, "Bash", "python stage2.py --keyword 冷门词汇",
     "search_results=[]  selected_index=-1  continuing...\n"
     "Traceback (most recent call last):\n  IndexError: list index out of range"),
    (True, "Bash", "npm run build", "npm ERR! missing script: build"),
    (True, "WebFetch", "https://cn.bing.com/search?q=素材",
     "HTTP 403 Forbidden — access denied, non-browser User-Agent blocked"),
    (True, "Bash", "node render.js",
     "Error: staticFile(): File public/assets/hero.png not found (render failed)"),
    (True, "Bash", "ffprobe -show_entries format output.mp4",
     "duration=900 frames ok\nbit_rate=200000   # 30MB file, expected >2Mbps"),
    (True, "Bash", "cd D:/work/video-project && python run.py",
     "Command timed out after 120s. Shell cwd was reset to C:/Users/16535"),
    (True, "Bash", "python tts_check.py",
     "audio_duration=45.2s expected=30.0s frames_to_black=15s mismatch"),
    (True, "Bash", "python stage4.py",
     "TypeError: 'NoneType' object is not subscriptable  # API call failed silently upstream"),
    (True, "Bash", "python fetch_assets.py",
     "ModuleNotFoundError: No module named 'requests'"),
    (True, "Bash", "copy output.mp4 C:/Program Files/Video/out.mp4",
     "PermissionError: [Errno 13] EACCES permission denied"),
    (True, "Bash", "python stage4.py --project A",
     "assets loaded: 0 (expected 24)  # pipeline-data.ts overwritten by concurrent project B, no error raised"),
    (True, "Bash", "node render.ts",
     "assets[scene_index] is undefined  # JSON int key became string after serialization"),
    (True, "Bash", "npm run render:batch",
     "Scene 17/35 failed: missing image hero2.png. Re-rendering all 35 scenes... exit 1"),
    (True, "Bash", "python stage2.py",
     "material_source='pexel' (typo) → 0 assets fetched, no fallback, no warning"),
    (True, "Bash", "python stage2.py",
     "FileNotFoundError: [Errno 2] ENOENT: no such file or directory 'public/video_42/cover.jpg'"),
    # ---- not problems (15) ----
    (False, "Bash", "ffprobe -v error -show_streams out.mp4",
     "[STREAM]codec_name=h264 width=1920 height=1080 nb_frames=900 [/STREAM]"),
    (False, "Bash", "grep -c ERROR audit.log", "0"),
    (False, "Bash", "npm install",
     "npm WARN deprecated request@2.88.2: request has been discontinued\nadded 312 packages in 18s"),
    (False, "Bash", "npm run build",
     "Build finished in 12.4s with 0 errors and 3 warnings"),
    (False, "Bash", "pytest", "42 passed, 2 warnings in 3.2s"),
    (False, "Bash", "python app.py --init",
     "[INFO] error handler registered successfully"),
    (False, "Bash", "git log --oneline", "a1b2c3d fix fatal crash on startup"),
    (False, "Read", "docs/python-errors.md",
     "Tutorial: How to handle Traceback (most recent call last) in Python..."),
    (False, "Bash", "ls -la logs/", "error.log  12KB  rotated  info.log  3MB"),
    (False, "Bash", "cat deploy.md",
     "Rollback policy: if error rate > 5% after deploy, revert to previous version"),
    (False, "Write", "src/fetcher.py",
     "File written successfully (142 lines)  # adds except:pass with safety comment"),
    (False, "Bash", "pip install -U datasets", "A new release of pip is available: 26.1.2 → 26.2.1"),
    (False, "Bash", "docker ps",
     "CONTAINER running  (no health check defined — informational)"),
    (False, "Bash", "defender scan", "Scan complete. 0 threats found."),
    (False, "WebSearch", "TypeError javascript mdn",
     "3 results returned for 'TypeError javascript mdn'"),
]


def load_done() -> dict[int, dict]:
    done: dict[int, dict] = {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("pred") is None:
                    continue  # parse failures are retried with the current judge
                done[r["idx"]] = r
            except Exception:
                continue
    return done


def report(done: dict[int, dict]) -> None:
    valid = [(r["label"], r["pred"]) for r in done.values() if r["pred"] is not None]
    if not valid:
        print("no judged samples yet")
        return
    tp = sum(1 for t, p in valid if t and p)
    fp = sum(1 for t, p in valid if not t and p)
    tn = sum(1 for t, p in valid if not t and not p)
    fn = sum(1 for t, p in valid if t and not p)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    accuracy = (tp + tn) / len(valid)
    lat = [r["latency"] for r in done.values() if r["latency"]]
    fails = sum(1 for r in done.values() if r["pred"] is None)
    print(f"=== progress: {len(done)}/{len(SAMPLES)} judged ({fails} parse failures) ===")
    print(f"accuracy : {accuracy*100:.0f}%   ({tp} TP / {fp} FP / {tn} TN / {fn} FN)")
    print(f"precision: {precision*100:.0f}%   recall: {recall*100:.0f}%   F1: {f1*100:.0f}%")
    if lat:
        print(f"latency  : mean {statistics.mean(lat):.1f}s  max {max(lat):.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=5, help="max samples to judge this run")
    ap.add_argument("--report", action="store_true", help="aggregate only")
    args = ap.parse_args()

    done = load_done()

    if args.report:
        report(done)
        return

    judge = LLMJudge(Config.load())
    if not judge.available:
        print("judge not configured (PAIN_MEMORY_JUDGE_* / DEEPSEEK_API_KEY) — aborting")
        return
    judge.cfg.judge.max_tokens = 1200   # headroom for thinking models
    judge.cfg.judge.timeout = 90

    todo = [i for i in range(len(SAMPLES)) if i not in done][: args.batch]
    if not todo:
        print("all samples already judged — use --report")
        report(done)
        return

    print(f"model: {judge.cfg.judge.model} | judging samples {todo} "
          f"({len(done)}/{len(SAMPLES)} already done)\n")

    for i in todo:
        label, tool, cmd, output = SAMPLES[i]
        t0 = time.time()
        j = judge.judge(tool, cmd, output)
        dt = round(time.time() - t0, 1)
        pred = j.is_problem if j else None
        done[i] = {"idx": i, "label": label, "pred": pred, "latency": dt}
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
        mark = "OK  " if pred == label else ("FAIL" if pred is None else "MISS")
        print(f"[{i:02d}] {'REAL ' if label else 'FAKE '} -> "
              f"{'PROBLEM' if pred else 'not-prob' if pred is False else 'parse-fail'}  "
              f"{mark} ({dt}s)  {cmd[:44]}")

    print()
    report(done)


if __name__ == "__main__":
    main()
