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

# Vanilla hook to capture hidden entering/exiting each visit
captured_v = []
captured_f = []
orig_call = L.DecoderLayer.__call__

def hook(captured):
    def _call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
        captured.append(("in", hidden_states))
        out = orig_call(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
        captured.append(("out", out[0]))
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

print("captured vanilla:", len(captured_v), "flat:", len(captured_f))
ins_v = [c[1] for j, c in enumerate(captured_v) if j % 2 == 0]
ins_f = [c[1] for j, c in enumerate(captured_f) if j % 2 == 0]
outs_v = [c[1] for j, c in enumerate(captured_v) if j % 2 == 1]
outs_f = [c[1] for j, c in enumerate(captured_f) if j % 2 == 1]
print("visits captured v:", len(ins_v), "f:", len(ins_f))
for i in range(len(ins_v)):
    d = mx.abs(ins_v[i].astype(mx.float32) - ins_f[i].astype(mx.float32)).max().item()
    print(f"visit {i} input hidden max diff: {d}")
    if d > 0:
        break
