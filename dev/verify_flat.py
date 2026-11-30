#!/Users/Shared/inkling2/py/bin/python
"""Verify the flat compiled decode path: greedy token sequence identical to the vanilla path."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import json
from mlx_lm.utils import load_model
from compiled_decode import FlatRuntime

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

MAX_NEW = 128
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()

# Vanilla: greedy decode MAX_NEW tokens
vanilla_seq = []
cur = mx.array([next_token], dtype=mx.int32)[None]
for step in range(MAX_NEW):
    logits = model(cur, cache=cache)
    x = int(mx.argmax(logits[0, -1]).item())
    vanilla_seq.append(x)
    if x == 200006:
        break
    cur = mx.array([x], dtype=mx.int32)[None]

# Flat path: same token stream from the same prefill state
cache2 = model.make_cache()
logits2 = model(tokens, cache=cache2)
mx.eval(logits2)
next_token2 = int(mx.argmax(logits2[0, -1]).item())
assert next_token2 == next_token, f"prefill mismatch: {next_token2} vs {next_token}"
capacity = ((len(prompt_tokens) + MAX_NEW + 63) // 64) * 64
runtime = FlatRuntime(model, cache2, capacity=capacity, window=1024)
flat_seq = []
cur = next_token2
for step in range(MAX_NEW):
    token_out = runtime.step(mx.array([cur], dtype=mx.int32))
    x = int(token_out.item())
    flat_seq.append(x)
    if x == 200006:
        break
    cur = x

n = min(len(vanilla_seq), len(flat_seq))
match = vanilla_seq[:n] == flat_seq[:n]
print(f"vanilla {len(vanilla_seq)} toks vs flat {len(flat_seq)} toks")
print(f"IDENTICAL: {match} ({n}/{max(len(vanilla_seq), len(flat_seq))})")
if not match:
    for i in range(n):
        if vanilla_seq[i] != flat_seq[i]:
            print(f"first diff at step {i}: vanilla {vanilla_seq[i]} vs flat {flat_seq[i]}")
            break
