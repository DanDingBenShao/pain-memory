import sys
sys.path.insert(0, ".")
import numpy as np
from painmemory.engine import open_engine
from painmemory.types import Observation

eng = open_engine()
tb = (
    "Traceback (most recent call last):\n"
    '  File "C:\\Users\\16535\\pain-memory\\experiment\\sandbox\\pit-encoding\\build.py", line 12, in <module>\n'
    "    cfg = json.load(f)\n"
    "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
)
obs = Observation(tool="Bash", command="python build.py", exit_code=1, output=tb)
qv = eng.embedder.embed(obs.state_text())
emb, ids = eng.store.load_index()
print("index entries:", ids, "dim:", emb.shape)
sims = emb @ qv if emb.size else []
for cid, s in zip(ids, sims):
    print(f"  sim={float(s):.3f}  {cid}")
chains = eng.store.load_chains()["chains"]
for cid, c in chains.items():
    ev = c["events"][-1]
    print(f"chain {cid}: result={ev.get('result')} count={c.get('event_count')}")
    print(f"  embed text: {' '.join([' '.join(c.get('tags',[])), ev.get('summary',''), ev.get('context_snapshot',''), ev.get('workaround','')])[:120]}")
print("threshold check: paths in obs →", any(":" in p or "/" in p for p in [tb]) )
