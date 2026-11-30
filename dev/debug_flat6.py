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

captured_v = []
captured_f = []
orig_call = L.DecoderLayer.__call__

def hook(captured):
    def _call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
        out = orig_call(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
        captured.append((hidden_states, block_states, out[0], out[1]))
        return out
    return _call

cur = mx.array([next_token], dtype=mx.int32)[None]
L.DecoderLayer.__call__ = hook(captured_v)
vanilla_hidden = text_model(cur, cache=cache)
mx.eval(vanilla_hidden)
L.DecoderLayer.__call__ = orig_call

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

L.DecoderLayer.__call__ = hook(captured_f)
flat_caches = make_shims(kv_flat, conv_flat, off_flat, idx_flat)
flat_hidden = text_model(cur, cache=flat_caches)
mx.eval(flat_hidden)
L.DecoderLayer.__call__ = orig_call

print("captured v:", len(captured_v), "f:", len(captured_f))
for i in range(len(captured_v)):
    hi_v, bs_v, ho_v, bs_out_v = captured_v[i]
    hi_f, bs_f, ho_f, bs_out_f = captured_f[i]
    d_in = mx.abs(hi_v.astype(mx.float32) - hi_f.astype(mx.float32)).max().item()
    d_out = mx.abs(ho_v.astype(mx.float32) - ho_f.astype(mx.float32)).max().item()
    if bs_v is None:
        d_bs_in = 0.0
    else:
        d_bs_in = mx.abs(bs_v.astype(mx.float32) - bs_f.astype(mx.float32)).max().item()
    if bs_out_v is None:
        d_bs_out = 0.0
    else:
        d_bs_out = mx.abs(bs_out_v.astype(mx.float32) - bs_out_f.astype(mx.float32)).max().item()
    print(f"visit {i}: in_h={d_in:.3f} out_h={d_out:.3f} in_bs={d_bs_in:.3f} out_bs={d_bs_out:.3f}")
