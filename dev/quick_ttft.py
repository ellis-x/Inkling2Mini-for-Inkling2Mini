#!/Users/Shared/inkling2/py/bin/python
import json, sys
from client import Engine, jl, ROOT

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
e = Engine(extra_env={"ENGINE_PREFILL_ATTN_NAX": sys.argv[1] if len(sys.argv) > 1 else "off"})
t0 = time_s = None
starts = []
for _ in range(3):
    start, toks, ts = e.generate(p["tokens"], max_new_tokens=32)
    print(f"TTFT={(ts[0]-start)*1000:.1f} ms  total32={(ts[-1]-start)*1000:.1f} ms  first={toks[:8]}")
print("runs_identical", )
e.close()
