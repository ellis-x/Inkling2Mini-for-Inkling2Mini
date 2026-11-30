#!/Users/Shared/inkling2/py/bin/python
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

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()

# Vanilla: two decode steps
vanilla_logits = []
cur = mx.array([next_token], dtype=mx.int32)[None]
for step in range(3):
    logits = model(cur, cache=cache)
    x = mx.argmax(logits[0, -1])
    print(f"vanilla step {step}: argmax {x.item()}")
    vanilla_logits.append((logits[0, -1], x.item()))
    cur = mx.array([x.item()], dtype=mx.int32)[None]

# Flat path: same token stream from the same prefill state
cache2 = model.make_cache()
logits2 = model(tokens, cache=cache2)
mx.eval(logits2)
next_token2 = mx.argmax(logits2[0, -1]).item()
assert next_token2 == next_token, f"prefill mismatch: {next_token2} vs {next_token}"

runtime = FlatRuntime(model, cache2, capacity=4096, window=1024)
runtime_logits = []
cur = next_token2
for step in range(3):
    logits = runtime.step(mx.array([cur], dtype=mx.int32)[None][0]) if False else runtime.step(mx.array([cur], dtype=mx.int32))
    x = mx.argmax(logits[0, -1] if logits.ndim > 1 else logits[0])
    print(f"flat step {step}: argmax {x.item()}")
    runtime_logits.append((logits[0, -1] if logits.ndim > 1 else logits[0], x.item()))
    cur = x.item()

# Compare logits per step
print()
print("=== logit comparison ===")
for i in range(3):
    vl = vanilla_logits[i][0]
    fl = runtime_logits[i][0]
    diff = mx.abs(vl.astype(mx.float32) - fl.astype(mx.float32)).max().item()
    print(f"step {i}: vanilla argmax {vanilla_logits[i][1]} vs flat argmax {runtime_logits[i][1]}; max abs logit diff {diff}")
