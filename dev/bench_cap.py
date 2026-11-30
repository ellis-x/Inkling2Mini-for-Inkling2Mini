#!/Users/Shared/inkling2/py/bin/python
"""Sweep flat-path global buffer capacity for decode speed (128 tokens)."""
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
MAX_NEW = 128

import compiled_decode

for cap in [2352, 2560, 3072, 4096]:
    compiled_decode._COMPILE_CACHE.clear()
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    next_token = mx.argmax(logits[0, -1]).item()
    from compiled_decode import FlatRuntime
    fr = FlatRuntime(model, cache, capacity=cap, window=1024)
    seq = []
    for _ in range(4):
        if next_token == 200006: break
        seq.append(next_token)
        next_token = fr.step(mx.array([next_token], dtype=mx.int32)).item()
    warm = len(seq)
    t0 = time.time()
    seq = list(seq)
    while len(seq) < MAX_NEW:
        if next_token == 200006: break
        seq.append(next_token)
        next_token = fr.step(mx.array([next_token], dtype=mx.int32)).item()
    dt = time.time() - t0
    n = len(seq) - warm
    print(f"cap {cap}: {n} tokens in {dt:.2f}s -> {dt/n*1000:.2f} ms/tok ({n/dt:.1f} tok/s)", flush=True)
