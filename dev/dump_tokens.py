#!/Users/Shared/inkling2/py/bin/python
"""Dump the exact 128 greedy token ids of the dev prompt for one engine config.

Usage: dev/gpu_lock.py -- dev/dump_tokens.py [output.json]
"""
import json, os, sys
from pathlib import Path

from client import Engine, jl, ROOT

ref = jl(ROOT / "dev/speed_prompts.jsonl")[0]
out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tokens.json")
e = Engine()
t0_tokens = None
start, toks, ts = e.generate(ref["tokens"], max_new_tokens=128)
e.close()
out.write_text(json.dumps({"tokens": toks, "prompt_len": len(ref["tokens"]),
                           "ref_len": len(ref["ref_output"])}))
print(f"new_tokens={len(toks)} -> {out}")
print("prefix with reference:",
      next((i for i, (a, b) in enumerate(zip(toks, ref["ref_output"])) if a != b),
           min(len(toks), len(ref["ref_output"]))))
