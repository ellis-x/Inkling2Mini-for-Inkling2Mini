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

# vanilla capture
import mlx.core as mx_core
captured_v = []
captured_f = []
orig = mx_core.fast.scaled_dot_product_attention
def cap_v(query, key, value, **kwargs):
    out = orig(query, key, value, **kwargs)
    captured_v.append((query, key, value, kwargs.get("mask"), kwargs.get("sinks"), out, kwargs))
    return out
def cap_f(query, key, value, **kwargs):
    out = orig(query, key, value, **kwargs)
    captured_f.append((query, key, value, kwargs.get("mask"), kwargs.get("sinks"), out, kwargs))
    return out

mx_core.fast.scaled_dot_product_attention = cap_v
cur = mx.array([next_token], dtype=mx.int32)[None]
text_model(cur, cache=cache)
mx.eval(captured_v[5][-1])
mx_core.fast.scaled_dot_product_attention = orig

# Flat shim (after prefill, before any decode step)
kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = extract_flat_state(text_model, cache, capacity, window)
visits = text_model.layer_visits
n_visits = len(visits)
sliding_set = set(sliding_idx)
sliding_ids = {i: k for k, i in enumerate(sliding_idx)}
from compiled_decode import FlatGlobalCache, FlatRotatingCache, FlatConvCache

# IMPORTANT: extract_flat_state reads caches AFTER vanilla decode step was done? No -
# vanilla decode step above already ran text_model(cur, cache=cache) which MUTATED caches.
# Re-extract from a fresh prefill instead!
print("---- IMPORTANT: cache mutated above; rebuilding fresh caches ----")
cache2 = model.make_cache()
tokens2 = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits2 = model(tokens2, cache=cache2)
mx.eval(logits2)
next_token2 = mx.argmax(logits2[0, -1]).item()
assert next_token2 == next_token

kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = extract_flat_state(text_model, cache2, capacity, window)

def make_shims():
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

mx_core.fast.scaled_dot_product_attention = cap_f
cur2 = mx.array([next_token2], dtype=mx.int32)[None]
flat_caches = make_shims()
text_model(cur2, cache=flat_caches)
mx.eval(captured_f[5][-1])
mx_core.fast.scaled_dot_product_attention = orig

q_v, k_v, val_v, mask_v, sinks_v, out_v, kw_v = captured_v[5]
q_f, k_f, val_f, mask_f, sinks_f, out_f, kw_f = captured_f[5]
print("vanilla: q", q_v.shape, "k", k_v.shape, "mask", mask_v.shape, "sinks", sinks_v.shape)
print("flat:    q", q_f.shape, "k", k_f.shape, "mask", mask_f.shape, "sinks", sinks_f.shape)
print("mask_f[0, :, 0, 1871:] diff vs mask_v[0, :, 0, :]:",
      mx.abs(mask_f[0, :, 0, 1871:].astype(mx.float32) - mask_v[0, :, 0, :].astype(mx.float32)).max().item())
print("q diff:", mx.abs(q_v.astype(mx.float32) - q_f.astype(mx.float32)).max().item())
print("sinks diff:", mx.abs(sinks_v.astype(mx.float32) - sinks_f.astype(mx.float32)).max().item())
print("k[0,0,:5]v:", k_v[0,0,:5].tolist())
print("k[0,0,:5]f:", k_f[0,0,:5].tolist())
print("k_v last 5:", k_v[0,0,-5:].tolist())
print("k_f last 5:", k_f[0,0,-5:].tolist())
print("mask_f[0,0,0,1871:1880]:", mask_f[0,0,0,1871:1880].tolist())
print("mask_v[0,0,0,0:5]:", mask_v[0,0,0,0:5].tolist())
print("out_v[0,0,0,:5]:", out_v[0,0,0,:5].tolist())
print("out_f[0,0,0,:5]:", out_f[0,0,0,:5].tolist())
print("out diff:", mx.abs(out_v.astype(mx.float32) - out_f.astype(mx.float32)).max().item())
