#!/Users/Shared/inkling2/py/bin/python
"""Benchmark: vanilla plain decode vs flat compiled decode, greedy 128 tokens."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
import json

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

MAX_NEW = 128

def bench(path, label):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    next_token = mx.argmax(logits[0, -1]).item()
    if path == "vanilla":
        fr = None
    else:
        from compiled_decode import FlatRuntime
        t0 = time.time()
        capacity = ((len(prompt_tokens) + MAX_NEW + 63) // 64) * 64
        fr = FlatRuntime(model, cache, capacity=capacity, window=1024)
        t_compile = time.time() - t0
        print(f"  (flat init/compile: {t_compile:.1f}s)", flush=True)
    tokens_out = []
    # warm-up
    for _ in range(4):
        if next_token == 200006:
            break
        tokens_out.append(next_token)
        if path == "vanilla":
            cur = mx.array([next_token], dtype=mx.int32)[None]
            logits = model(cur, cache=cache)
            mx.eval(logits)
            next_token = mx.argmax(logits[0, -1]).item()
        else:
            token_out = fr.step(mx.array([next_token], dtype=mx.int32))
            next_token = int(token_out.item())
    warm = len(tokens_out)
    t0 = time.time()
    seq = list(tokens_out)
    while len(seq) < MAX_NEW:
        if next_token == 200006:
            break
        seq.append(next_token)
        if path == "vanilla":
            cur = mx.array([next_token], dtype=mx.int32)[None]
            logits = model(cur, cache=cache)
            mx.eval(logits)
            next_token = mx.argmax(logits[0, -1]).item()
        else:
            token_out = fr.step(mx.array([next_token], dtype=mx.int32))
            next_token = int(token_out.item())
    dt = time.time() - t0
    n = len(seq) - warm
    tps = n / dt
    print(f"  {label}: {n} tokens in {dt:.2f}s -> {dt/n*1000:.2f} ms/tok ({tps:.1f} tok/s)", flush=True)
    return seq, dt

print("vanilla...", flush=True)
v_seq, v_dt = bench("vanilla", "vanilla")
print("flat...", flush=True)
f_seq, f_dt = bench("flat", "flat")
n = min(len(v_seq), len(f_seq))
match = v_seq[:n] == f_seq[:n]
print(f"IDENTICAL: {match} ({n}/{max(len(v_seq), len(f_seq))})", flush=True)
print(f"speedup: {v_dt / f_dt:.3f}x", flush=True)
