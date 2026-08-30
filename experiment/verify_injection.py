import sys
sys.path.insert(0, ".")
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
inj = eng.check(obs)
print("INJECTION:", "YES" if inj else "NO")
if inj:
    print(inj.text[:420])
