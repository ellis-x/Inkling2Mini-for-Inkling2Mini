#!/Users/Shared/inkling2/py/bin/python
"""128-token identity probe on the dev prompt (used after Part B kernel changes).

Prints the generated token list. Run before and after a change and compare.
"""
import json
from client import Engine, jl, ROOT

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
e = Engine()
start, toks, ts = e.generate(p["tokens"], max_new_tokens=128)
e.close()
print(json.dumps({"tokens": toks}))
