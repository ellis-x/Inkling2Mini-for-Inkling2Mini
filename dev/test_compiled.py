#!/Users/Shared/inkling2/py/bin/python
"""Validate the compiled decode step against the vanilla plain path.

Generates tokens with both paths (identical structure) and checks they match.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "dev"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
from client import jl, ROOT as _ROOT

prompt_tokens = jl(ROOT / "dev/speed_prompts.jsonl")[0]["tokens"]
MAX_NEW = 64
EOS = 200006

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

def prefill():
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    next_token = mx.argmax(logits[0, -1]).item()
    return cache, next_token

def vanilla_path():
    cache, next_token = prefill()
    tokens = []
    while len(tokens) < MAX_NEW:
        if next_token == EOS:
            break
        tokens.append(next_token)
        cur = mx.array([next_token], dtype=mx.int32)[None]
        logits = model(cur, cache=cache)
        mx.eval(logits)
        next_token = mx.argmax(logits[0, -1]).item()
    return tokens

def flat_path():
    cache, next_token = prefill()
    from compiled_decode import FlatRuntime
    fr = FlatRuntime(model, cache, capacity=((len(prompt_tokens) + MAX_NEW + 63) // 64) * 64, window=1024)
    tokens = []
    while len(tokens) < MAX_NEW:
        if next_token == EOS:
            break
        tokens.append(next_token)
        cur = mx.array([next_token], dtype=mx.int32)
        token_out = fr.step(cur)
        next_token = int(token_out.item())
    return tokens

print("vanilla generating...", flush=True)
v0 = time.time()
vanilla_tokens = vanilla_path()
t_vanilla = time.time() - v0
print(f"vanilla: {len(vanilla_tokens)} tokens in {t_vanilla:.1f}s", flush=True)

print("flat path compiling & generating...", flush=True)
f0 = time.time()
flat_tokens = flat_path()
t_flat = time.time() - f0
print(f"flat: {len(flat_tokens)} tokens in {t_flat:.1f}s", flush=True)

n = min(len(vanilla_tokens), len(flat_tokens))
match = flat_tokens[:n] == vanilla_tokens[:n]
print(f"IDENTICAL prefix: {match} ({n}/{max(len(flat_tokens), len(vanilla_tokens))})", flush=True)
if not match:
    for i, (a, b) in enumerate(zip(flat_tokens, vanilla_tokens)):
        if a != b:
            print(f"divergence at {i}: flat={a} vanilla={b}", flush=True)
            break
    print("vanilla tokens:", vanilla_tokens, flush=True)
    print("flat tokens:", flat_tokens, flush=True)
