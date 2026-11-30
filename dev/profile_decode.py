#!/Users/Shared/inkling2/py/bin/python
"""Profile the plain decode path: 1 prefill + N decode steps."""
import json, sys, os, cProfile, pstats
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "engine" / "vendor"))
sys.path.insert(0, str(HERE / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

# small prompt: 16 tokens
prompt = list(range(100, 116))
cache = model.make_cache()
tokens = mx.array(prompt, dtype=mx.int32)[None]
out = model(tokens, cache=cache)
mx.eval(out)

import time
# steady-state decode timing
n = 32
started = time.perf_counter()
for i in range(n):
    next_tok = mx.argmax(out[0, -1]).item()
    cur = mx.array([next_tok], dtype=mx.int32)[None]
    out = model(cur, cache=cache)
    mx.eval(out)
t_all = (time.perf_counter() - started) / n
print(f"decode per token: {t_all*1000:.2f} ms")

# profile 8 decode steps
started = time.perf_counter()
pr = cProfile.Profile()
pr.enable()
for i in range(8):
    next_tok = mx.argmax(out[0, -1]).item()
    cur = mx.array([next_tok], dtype=mx.int32)[None]
    out = model(cur, cache=cache)
    mx.eval(out)
pr.disable()
t_prof = (time.perf_counter() - started) / 8
print(f"profiled decode per token: {t_prof*1000:.2f} ms")

stats = pstats.Stats(pr)
print("\n=== cumulative (top 30) ===")
stats.sort_stats("tottime").print_stats(30)
