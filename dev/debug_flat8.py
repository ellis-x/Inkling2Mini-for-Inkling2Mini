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
import mlx_lm.models.inkling2.layers as L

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

orig_attention = L.Attention._attention
calls_v = []
calls_f = []
def hook(captured):
    def _attention(self, query, key, value, position_bias, sinks, cache):
        out = orig_attention(self, query, key, value, position_bias, sinks, cache)
        captured.append((query, key, value, position_bias, sinks, out, cache))
        return out
    return _attention

L.Attention._attention = hook(calls_v)
cur = mx.array([next_token], dtype=mx.int32)[None]
vanilla_hidden = text_model(cur, cache=cache)
mx.eval(vanilla_hidden)
L.Attention._attention = orig_attention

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

L.Attention._attention = hook(calls_f)
flat_caches = make_shims(kv_flat, conv_flat, off_flat, idx_flat)
flat_hidden = text_model(cur, cache=flat_caches)
mx.eval(flat_hidden)
L.Attention._attention = orig_attention

v5 = calls_v[5]
f5 = calls_f[5]
q_v, k_v, val_v, pb_v, sinks_v, out_v, cache_v = v5
q_f, k_f, val_f, pb_f, sinks_f, out_f, cache_f = f5
print("visit5 keys vanilla dtype:", k_v.dtype, k_v.shape, "flat:", k_f.dtype, k_f.shape)
print("visit5 values val vanilla dtype:", val_v.dtype, val_v.shape, "flat:", val_f.dtype, val_f.shape)
print("visit5 q vanilla:", q_v.shape, q_v.dtype, "flat:", q_f.shape, q_f.dtype)
print("visit5 position_bias v:", pb_v.shape, pb_v.dtype, "flat:", pb_f.shape, pb_f.dtype)
print("visit5 sinks v:", sinks_v.shape, sinks_v.dtype, "flat:", sinks_f.shape, sinks_f.dtype)
val_v_slice = val_v[..., :2225, :]
val_f_slice = val_f[..., :2225, :]
print("visit5 value max diff (first 2225):", mx.abs(val_v_slice.astype(mx.float32) - val_f_slice.astype(mx.float32)).max().item())
print("visit5 key max diff (first 2225):", mx.abs(k_v[..., :2225, :].astype(mx.float32) - k_f[..., :2225, :].astype(mx.float32)).max().item())
mb = mx.abs(pb_v.astype(mx.float32) - pb_f.astype(mx.float32)).max().item()
print("visit5 position_bias max diff:", mb)
print("attn out max diff:", mx.abs(out_v.astype(mx.float32) - out_f.astype(mx.float32)).max().item())
