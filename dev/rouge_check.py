#!/Users/Shared/inkling2/py/bin/python
"""ROUGE-L (token-level LCS) + prefix vs reference for the speed prompt."""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))

from client import Engine

rows = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = rows["tokens"]
ref = rows["ref_output"]

env_args = dict(kv.split("=", 1) for kv in sys.argv[1:] if "=" in kv)
e = Engine(env_args)
start, toks, ts = e.generate(prompt, 128)
e.close()

def prefix(a, b):
    p = 0
    for x, y in zip(a, b):
        if x != y: break
        p += 1
    return p

def lcs(a, b):
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]: curr[j] = prev[j - 1] + 1
            else: curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]

print(json.dumps({
    "env": env_args,
    "len": len(toks),
    "prefix": prefix(toks, ref),
    "rouge_l": round(lcs(toks, ref) / len(ref), 4),
}))
