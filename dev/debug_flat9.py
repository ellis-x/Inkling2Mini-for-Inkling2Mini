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
from compiled_decode import (
    FlatGlobalCache, FlatRotatingCache, FlatConvCache,
    extract_flat_state,
)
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

kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = extract_flat_state(
    text_model, cache, capacity, window
)
visits = text_model.layer_visits
n_visits = len(visits)
sliding_set = set(sliding_idx)
sliding_ids = {i: k for k, i in enumerate(sliding_idx)}

captured = []
import mlx.core as mx_core
orig_fused = mx_core.fast.scaled_dot_product_attention
def capture_fused(query, key, value, **kwargs):
    out = orig_fused(query, key, value, **kwargs)
    captured.append((query, key, value, kwargs.get("mask"), kwargs.get("sinks"), out))
    return out

# vanilla
mx_core.fast.scaled_dot_product_attention = capture_fused
cur = mx.array([next_token], dtype=mx.int32)[None]
vanilla_hidden = text_model(cur, cache=cache)
mx.eval(vanilla_hidden)
mx_core.fast.scaled_dot_product_attention = orig_fused

# Flat
def make_shims(kv_flat, conv_flat, off_flat, idx_flat):
    caches = []
    for i in range(n_visits):
        layer = visits[i]
        is_sliding = i in sliding_set
        if is_sliding:
            shim = FlatRotatingCache.__new__(FlatRotatingCache)
            shim.max_size = window
            shim.keep = 0
            shim.heads = layer.self_attn.num_key_value_heads
            shim.head_dim = layer.self_attn.head_dim
            shim.keys = kv_flat[2 * i]
            shim.values = kv_flat[2 * i + 1]
            shim.offset = off_flat[i]
            shim._idx = idx_flat[sliding_ids[i]]
        else:
            shim = FlatGlobalCache.__new__(FlatGlobalCache)
            shim.capacity = capacity
            shim.heads = layer.self_attn.num_key_value_heads
            shim.head_dim = layer.self_attn.head_dim
            shim.keys = kv_flat[2 * i]
            shim.values = kv_flat[2 * i + 1]
            shim.offset = off_flat[i]
        conv = FlatConvCache([conv_flat[4 * i + j] for j in range(4)])
        caches.append(CacheList(shim, conv))
    return caches

# capture only visit-5 attention outputs
captured_flat = []
visit5_flat = None
def capture_fused_flat(query, key, value, **kwargs):
    out = orig_fused(query, key, value, **kwargs)
    return out
# Simpler: capture via index — vanilla captured[5] == visit 5
v_visit5 = captured[5]
print("vanilla visit5 mask shape:", v_visit5[3].shape, "sinks:", v_visit5[4].shape if v_visit5[4] is not None else None)

mx_core.fast.scaled_dot_product_attention = capture_fused
flat_caches = make_shims(kv_flat, conv_flat, off_flat, idx_flat)
flat_hidden = text_model(cur, cache=flat_caches)
mx.eval(flat_hidden)
mx_core.fast.scaled_dot_product_attention = orig_fused
# captured now has 48 more entries (visit 0..47 again)
f_visit5 = captured[48 + 5]
print("flat visit5 mask shape:", f_visit5[3].shape, "sinks:", f_visit5[4].shape if f_visit5[4] is not None else None)

q_v, k_v, val_v, mask_v, sinks_v, out_v = v_visit5
q_f, k_f, val_f, mask_f, sinks_f, out_f = f_visit5
print("mask_v sum:", mask_v.sum().item(), "mask_f sum:", mask_f.sum().item())
print("mask_v[0,0,0,:5]:", mask_v[0,0,0,:5].tolist())
print("mask_f[0,0,0,:5]:", mask_f[0,0,0,:5].tolist())
print("mask_v[0,0,0,-5:]:", mask_v[0,0,0,-5:].tolist())
print("mask_f[0,0,0,-5:]:", mask_f[0,0,0,-5:].tolist())
print("mask_f[0,0,0,1870:1875]:", mask_f[0,0,0,1870:1875].tolist())
print("out_v max:", out_v.max().item(), "out_f max:", out_f.max().item())
print("out diff:", mx.abs(out_v.astype(mx.float32) - out_f.astype(mx.float32)).max().item())
# compare only visible region
print("out_v[0,0,0,:5]:", out_v[0,0,0,:5].tolist())
print("out_f[0,0,0,:5]:", out_f[0,0,0,:5].tolist())
