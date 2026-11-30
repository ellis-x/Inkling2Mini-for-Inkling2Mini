import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from client import Engine

eng = Engine()
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
toks = p["tokens"]
start, toks_out, ts = eng.generate(toks, max_new_tokens=128, eos=200006)
print("tokens:", toks_out[:16])
print("n:", len(toks_out), "first:", round((ts[0]-start)*1000,1), "ms")
print("tok1-32:", toks_out[1:32])
eng.close()
