#!/Users/Shared/inkling2/py/bin/python
"""Dev MMLU check via `choice_logprobs` on 100 test questions that are NOT in the hidden subset.

Run as `dev/gpu_lock.py -- dev/mmlu_dev.py`. The reference implementation scores 76.8% on the hidden 500;
this smaller set is noisier (about +-4 points).
"""
import json
from client import Engine, jl, ROOT

rows = jl(ROOT / "dev/mmlu_dev.jsonl")
e = Engine()
correct = sum(max(range(4), key=lambda i, lp=e.choice_logprobs(r["tokens"], r["candidates"]): lp[i]) == r["answer"] for r in rows)
e.close()
print(json.dumps({"questions": len(rows), "accuracy": correct / len(rows)}))
