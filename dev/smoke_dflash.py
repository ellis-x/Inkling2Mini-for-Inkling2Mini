#!/Users/Shared/inkling2/py/bin/python
import json, os, subprocess, time, sys
from pathlib import Path
from client import Engine, jl, ROOT

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
env = {"ENGINE_DRAFT": "dflash2", "ENGINE_DRAFT_STATS": "1"}
e = Engine(extra_env=env)
start, toks, ts = e.generate(p["tokens"], max_new_tokens=32)
print(json.dumps({"load_s": round(e.load_seconds, 1), "new_tokens": len(toks),
                  "ttft_ms": round(1000 * (ts[0] - start), 1) if ts else None,
                  "first_tokens": toks[:8]}))
e.close()
