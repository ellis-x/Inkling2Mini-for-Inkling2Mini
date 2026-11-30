#!/Users/Shared/inkling2/py/bin/python
"""Dev speed probe on a synthetic code-explanation prompt, timed like the hidden eval.

Run as `dev/gpu_lock.py -- dev/speed_probe.py`. Prints TTFT/TPS (1 warm-up + 3 runs) and how close the greedy
output is to the reference implementation's output for this prompt.
"""
import json
from client import Engine, jl, ROOT

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
e = Engine()
e.generate(p["tokens"])
ttft, lat, outs = [], [], []
for _ in range(3):
    start, toks, ts = e.generate(p["tokens"])
    ttft.append(ts[0] - start)
    lat.append((ts[-1] - ts[0]) / max(1, len(toks) - 1))
    outs.append(toks)
e.close()
ref = p.get("ref_output")
prefix = next((i for i, (a, b) in enumerate(zip(outs[0], ref)) if a != b), min(len(outs[0]), len(ref))) if ref else None
print(json.dumps({"prompt_tokens": len(p["tokens"]), "load_s": round(e.load_seconds, 1),
                  "ttft_ms": round(1000 * sum(ttft) / 3, 1), "tps": round(3 / sum(lat), 2),
                  "new_tokens": len(outs[0]), "common_prefix_with_reference": prefix, "reference_len": (len(ref) if ref else None),
                  "runs_identical": all(o == outs[0] for o in outs)}))
