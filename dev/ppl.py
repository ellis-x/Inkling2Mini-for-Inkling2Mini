#!/Users/Shared/inkling2/py/bin/python
"""Dev perplexity: 24 windows of 2048 tokens of source code (repos unrelated to the benchmark), via `logprobs`.

Run as `dev/gpu_lock.py -- dev/ppl.py [n_windows]`. Compares to the reference implementation's PPL on the same windows.
"""
import json, math, sys
from client import Engine, jl, ROOT

rows = jl(ROOT / "dev/ppl.jsonl")[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
ref = json.loads((ROOT / "dev/ppl_ref.json").read_text())
e = Engine()
nll = []
for r in rows:
    lp = e.logprobs(r["tokens"], 1)
    nll.append(-sum(lp) / len(lp))
e.close()
ref_nll = sum(r["ref_nll_mean"] for r in rows) / len(rows)
mean = sum(nll) / len(nll)
print(json.dumps({"windows": len(rows), "ppl": round(math.exp(mean), 4), "reference_ppl": round(math.exp(ref_nll), 4),
                  "ratio": round(math.exp(mean - ref_nll), 4)}))
