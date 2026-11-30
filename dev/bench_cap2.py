#!/Users/Shared/inkling2/py/bin/python
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

from compiled_decode import FlatRuntime, pick_capacity

def bench(capacity_fn, label):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    next_tok = mx.argmax(logits[0, -1]).item()
    cap = capacity_fn(len(prompt_tokens), 128)
    fr = FlatRuntime(model, cache, capacity=cap, window=1024)
    n = 128
    # warmup
    for i in range(4):
        logits = fr.step(mx.array([next_tok], dtype=mx.int32))
        next_tok = mx.argmax(logits[0, -1]).item()
    t0 = time.time()
    for i in range(n):
        logits = fr.step(mx.array([next_tok], dtype=mx.int32))
        next_tok = mx.argmax(logits[0, -1]).item()
    dt = (time.time() - t0) / n
    print(f"{label}: capacity {cap}: {dt*1000:.2f} ms/tok ({1000/dt:.1f} TPS)", flush=True)

def cap_fixed(_, __): return 4096
def cap_adapt(l, n, _c=None):
    return pick_capacity(l, n, max_capacity=8192)

bench(cap_fixed, "fixed 4096")
bench(cap_adapt, "adaptive  ")
