#!/Users/Shared/inkling2/py/bin/python
"""Compare flat decode cost vs global capacity (and sliding window), on a short prompt."""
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
# use a short prompt so all capacities fit
prompt_short = prompt_tokens[:180]

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

from compiled_decode import FlatRuntime

def bench(capacity, label):
    cache = model.make_cache()
    tokens = mx.array(prompt_short, dtype=mx.int32)[None]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    fr = FlatRuntime(model, cache, capacity=capacity, window=1024)
    next_tok = mx.argmax(logits[0, -1]).item()
    n = 64
    # warmup
    for i in range(4):
        logits = fr.step(mx.array([next_tok], dtype=mx.int32))
        next_tok = mx.argmax(logits[0, -1]).item()
    t0 = time.time()
    for i in range(n):
        logits = fr.step(mx.array([next_tok], dtype=mx.int32))
        next_tok = mx.argmax(logits[0, -1]).item()
    dt = (time.time() - t0) / n
    print(f"capacity {capacity}: {dt*1000:.2f} ms/tok", flush=True)

for cap in (256, 512, 1024, 2048, 4096):
    bench(cap, f"cap {cap}")
