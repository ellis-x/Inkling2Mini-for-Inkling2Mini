#!/Users/Shared/inkling2/py/bin/python
"""Smoke-test the engine with the quantization switches; prints tokens + timing."""
import json, sys
from client import Engine, jl, ROOT

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
e = Engine()
start, toks, ts = e.generate(p["tokens"][:400], max_new_tokens=32)
print(json.dumps({
    "ttft_ms": round(ts[0] - start, 3) * 1000 if ts else None,
    "n_toks": len(toks),
    "first32": toks[:32],
    "runs_identical_start": toks[:32],
}))
e.close()
