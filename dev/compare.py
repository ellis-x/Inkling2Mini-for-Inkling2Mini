#!/Users/Shared/inkling2/py/bin/python
import json, os, sys
from client import Engine, jl, ROOT

rows = jl(ROOT / "dev/speed_prompts.jsonl")
p = rows[0]
e = Engine()
_, outs, _ = e.generate(p["tokens"], 128)
ref = p.get("ref_output")
if ref is None:
    print("no reference output in dev prompt file; expected-tokens comparison skipped")
    e.close()
    raise SystemExit(0)
print("engine:", outs[:40])
print("ref   :", ref[:40])
prefix = next((i for i, (a, b) in enumerate(zip(outs, ref)) if a != b), min(len(outs), len(ref)))
print("common prefix:", prefix)
e.close()
