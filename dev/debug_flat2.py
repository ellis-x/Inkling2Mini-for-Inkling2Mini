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
    extract_flat_state, build_compiled_step,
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

# Extract flat state BEFORE any decode step
kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = extract_flat_state(
    text_model, cache, capacity, window
)
visits = text_model.layer_visits
n_visits = len(visits)
sliding_set = set(sliding_idx)
sliding_ids = {i: k for k, i in enumerate(sliding_idx)}
softcap = model.args.text.final_logit_softcapping
unpadded = model.args.text.unpadded_vocab_size

def shim_step(token_idx, kv_flat, conv_flat, off_flat, idx_flat):
    caches = []
    for i in range(n_visits):
        keys = kv_flat[2 * i]
        values = kv_flat[2 * i + 1]
        off = off_flat[i]
        layer = visits[i]
        is_sliding = i in sliding_set
        if is_sliding:
            shim = FlatRotatingCache.__new__(FlatRotatingCache)
            shim.max_size = window
            shim.keep = 0
            shim.heads = layer.self_attn.num_key_value_heads
            shim.head_dim = layer.self_attn.head_dim
            shim.keys = keys
            shim.values = values
            shim.offset = off
            shim._idx = idx_flat[sliding_ids[i]]
        else:
            shim = FlatGlobalCache.__new__(FlatGlobalCache)
            shim.capacity = capacity
            shim.heads = layer.self_attn.num_key_value_heads
            shim.head_dim = layer.self_attn.head_dim
            shim.keys = keys
            shim.values = values
            shim.offset = off
        conv = FlatConvCache([conv_flat[4 * i + j] for j in range(4)])
        caches.append(CacheList(shim, conv))
    hidden = text_model(token_idx[None], cache=caches)
    logits = model.lm_head(hidden)
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., :unpadded]
    return logits, caches

# Vanilla decode step (mutates vanilla caches)
cur = mx.array([next_token], dtype=mx.int32)[None]
ref_logits = model(cur, cache=cache)
mx.eval(ref_logits)

# Flat shim step (independent fresh arrays captured BEFORE vanilla step)
flat_logits, flat_caches = shim_step(mx.array([next_token], dtype=mx.int32), kv_flat, conv_flat, off_flat, idx_flat)
mx.eval(flat_logits)

print("vanilla logits[0,-1,:5]:", ref_logits[0, -1, :5].tolist())
print("flat shim logits[0,-1,:5]:", flat_logits[0, -1, :5].tolist())
print("vanilla argmax:", mx.argmax(ref_logits[0, -1]).item(), "flat shim argmax:", mx.argmax(flat_logits[0, -1]).item())
print("max abs diff:", mx.abs(ref_logits[0, -1].astype(mx.float32) - flat_logits[0, -1].astype(mx.float32)).max().item())

# Now compare global KV buffers (first global visit) and sliding buffers after step
ref_kv_caches = cache
flat_kv = flat_caches[0][0]
print("first flat kv type:", type(flat_kv).__name__)
# Find first global visit index
first_global = next(i for i in range(n_visits) if i not in sliding_set)
print("first global visit:", first_global)
ref_g = cache[first_global][0]
flat_g = flat_caches[first_global][0]
print("ref global keys shape:", ref_g.keys.shape, "flat:", flat_g.keys.shape)
print("ref global offset:", ref_g.offset, "flat:", flat_g.offset)
print("global keys max diff:", mx.abs(ref_g.keys[..., :ref_g.offset, :].astype(mx.float32) - flat_g.keys[..., :ref_g.offset, :].astype(mx.float32)).max().item())
print("global values max diff:", mx.abs(ref_g.values[..., :ref_g.offset, :].astype(mx.float32) - flat_g.values[..., :ref_g.offset, :].astype(mx.float32)).max().item())

# Compare sliding buffer of first sliding visit
first_sliding = next(i for i in range(n_visits) if i in sliding_set)
ref_s = cache[first_sliding][0]
flat_s = flat_caches[first_sliding][0]
print("first sliding visit:", first_sliding)
print("ref sliding keys shape:", ref_s.keys.shape, "_idx:", ref_s._idx, "offset:", ref_s.offset)
print("flat sliding keys shape:", flat_s.keys.shape, "_idx:", flat_s._idx, "offset:", flat_s.offset)
print("sliding keys max diff:", mx.abs(ref_s.keys[..., :ref_s.offset, :].astype(mx.float32) - flat_s.keys[..., :ref_s.offset, :].astype(mx.float32)).max().item())
print("sliding values max diff:", mx.abs(ref_s.values[..., :ref_s.offset, :].astype(mx.float32) - flat_s.values[..., :ref_s.offset, :].astype(mx.float32)).max().item())
