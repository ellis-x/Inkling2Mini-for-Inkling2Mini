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
print("next token after prefill:", next_token)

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
orig_call = text_model.__class__.__call__

def shim_step(token_idx, kv_flat, conv_flat, off_flat, idx_flat, variant):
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
    hidden = text_model(token_idx[None], cache=caches)
    return hidden, caches

cur = mx.array([next_token], dtype=mx.int32)[None]

# Vanilla path hidden
vanilla_hidden = text_model(cur, cache=cache)
mx.eval(vanilla_hidden)

# flat shim hidden
flat_hidden, flat_caches = shim_step(mx.array([next_token], dtype=mx.int32), kv_flat, conv_flat, off_flat, idx_flat, "flat")
mx.eval(flat_hidden)

print("vanilla hidden shape:", vanilla_hidden.shape, "flat hidden shape:", flat_hidden.shape)
print("vanilla hidden[0,:5]:", vanilla_hidden[0, :5].tolist())
print("flat hidden[0,:5]:", flat_hidden[0, :5].tolist())
print("max abs diff:", mx.abs(vanilla_hidden[0].astype(mx.float32) - flat_hidden[0].astype(mx.float32)).max().item())

# Compare conv states after step 1
ref_conv = cache[0][1]
flat_conv = flat_caches[0][1]
for j in range(4):
    r = ref_conv.cache[j]
    f = flat_conv.cache[j]
    if r is None or f is None:
        print(f"conv slot {j}: ref={'None' if r is None else r.shape} flat={'None' if f is None else f.shape}")
        continue
    print(f"conv slot {j}: ref shape {r.shape} flat shape {f.shape} diff {mx.abs(r.astype(mx.float32) - f.astype(mx.float32)).max().item()}")
