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
from compiled_decode import extract_flat_state
from mlx_vlm.models.cache import CacheList

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()

text_model = model.model.language_model
capacity, window = 4096, 1024
kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = extract_flat_state(text_model, cache, capacity, window)

# Capture real _attention from L.Attention - replicate via hook on mx.fast.scaled_dot_product_attention
captured = []
import mlx.core as mx_core
orig_fused = mx_core.fast.scaled_dot_product_attention
def capture(query, key, value, **kwargs):
    out = orig_fused(query, key, value, **kwargs)
    captured.append((query, key, value, kwargs.get("mask"), kwargs.get("sinks"), out, kwargs))
    return out
mx_core.fast.scaled_dot_product_attention = capture
cur = mx.array([next_token], dtype=mx.int32)[None]
text_model(cur, cache=cache)
mx.eval(captured[0][-1])
mx_core.fast.scaled_dot_product_attention = orig_fused

q,k,val,mask,sinks,out,kw = captured[5]
print("vanilla out shape:", out.shape)
print("vanilla q dtype:", q.dtype, "k dtype:", k.dtype, "val dtype:", val.dtype, "mask dtype:", mask.dtype)
print("vanilla sinks dtype:", sinks.dtype, "sinks shape:", sinks.shape)
print("vanilla q[0,0,0,:5]:", q[0,0,0,:5].tolist())
print("vanilla k[0,0,0,:5]:", k[0,0,0,:5].tolist())
print("vanilla sinks:", sinks.tolist()[:5])
print("vanilla mask[0,0,0,:5]:", mask[0,0,0,:5].tolist())
print("vanilla mask[0,0,0,-5:]:", mask[0,0,0,-5:].tolist())
print("vanilla mask[0,0,0,1200:1205]:", mask[0,0,0,1200:1205].tolist())
print("out[0,0,0,:5]:", out[0,0,0,:5].tolist())
print("out max:", out.max().item())
print("scale:", kw.get("scale"))
