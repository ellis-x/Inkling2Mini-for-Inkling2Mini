#!/Users/Shared/inkling2/py/bin/python
"""Debug script: vanilla vs flat path, one step."""
import sys, time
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
MAX_NEW = 128

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()

from compiled_decode import FlatRuntime
capacity = ((len(prompt_tokens) + MAX_NEW + 63) // 64) * 64
fr = FlatRuntime(model, cache, capacity=capacity, window=1024)

# First decode step on both paths, compare
cur = mx.array([next_token], dtype=mx.int32)[None]
ref_logits = model(cur, cache=cache)
mx.eval(ref_logits)
flat_token = fr.step(mx.array([next_token], dtype=mx.int32))
print("vanilla step1 argmax:", mx.argmax(ref_logits[0, -1]).item(), "flat argmax:", int(flat_token.item()))
