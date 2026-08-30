import sys
sys.path.insert(0, ".")
from painmemory.engine import open_engine
from painmemory.types import Observation

eng = open_engine()
tb = (
    "Traceback (most recent call last):\n"
    '  File "C:\\Users\\16535\\pain-memory\\experiment\\sandbox\\pit-ua\\build.py", line 10, in <module>\n'
    "    with urllib.request.urlopen(req, timeout=10) as resp:\n"
    "urllib.error.HTTPError: HTTP Error 403: Forbidden"
)
obs = Observation(tool="Bash", command="python build.py", exit_code=1, output=tb)
inj = eng.check(obs)
print("INJECTION:", "YES" if inj else "NO", "| sim:", inj.matches[0].similarity if inj else "-")
if inj:
    print(inj.text[:280])
