#!/Users/Shared/inkling2/py/bin/python
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx

# Reproduce REAL-ish inputs: take the actual captured vanilla visit5 tensors.
# To avoid rerunning the model, regenerate q,k,v,sinks from a quick prefill with the same prompt.
import json
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()

# Capture the real visit5 inputs by monkeypatching fused
import mlx.core as mx_core
captured = []
orig = mx_core.fast.scaled_dot_product_attention
def cap(query, key, value, **kwargs):
    out = orig(query, key, value, **kwargs)
    captured.append((query, key, value, kwargs.get("mask"), kwargs.get("sinks"), out, kwargs))
    return out
mx_core.fast.scaled_dot_product_attention = cap
cur = mx.array([next_token], dtype=mx.int32)[None]
text_model = model.model.language_model
text_model(cur, cache=cache)
mx.eval(captured[5][-1])
mx_core.fast.scaled_dot_product_attention = orig

q, k, v, mask, sinks, out, kw = captured[5]
print("S:", k.shape[2], "out:", out.shape, "scale:", kw.get("scale"))

# Now: pad the SAME q/k/v/mask/sinks to S=4096 with -inf mask entries for positions 2225..4095 (same direction as flat)
S = k.shape[2]
S_full = 4096
assert S_full > S
zeros = mx.zeros((1, k.shape[1], S_full - S, k.shape[3]), dtype=mx.bfloat16)
k_full = mx.concatenate([k, zeros], axis=2)
v_full = mx.concatenate([v, zeros], axis=2)
# mask: same length 2225 for vanilla; flat mask (1,24,1,4096): positions 0..2224 same bias values, positions 2225..4095 = -inf
mask_v = mask[0, :, 0, :]  # (24, S)
neg = mx.full((24, S_full - S), -mx.inf, dtype=mx.bfloat16)
mask_full = mx.concatenate([mask_v, neg], axis=1)  # (24, S_full)
# NOTE: this is NOT the actual flat mask - the actual flat mask has 1871 invisible leading positions
# and 2225 visible trailing ones. But first test: does padding the tail with -inf cause a diff?
out_full = mx.fast.scaled_dot_product_attention(
    q, k_full, v_full, scale=kw.get("scale"), mask=mask_full[None, :, None, :],
    sinks=sinks.astype(mx.bfloat16)
)
print("tail-pad-inf diff:", mx.abs(out.astype(mx.float32) - out_full.astype(mx.float32)).max().item())

# Now the actual flat layout: 1871 invisible leading positions, 2225 visible trailing
S_full2 = 4096
invisible = S_full2 - S
zeros_h = mx.zeros((1, k.shape[1], invisible, k.shape[3]), dtype=mx.bfloat16)
k_full2 = mx.concatenate([zeros_h, k], axis=2)
v_full2 = mx.concatenate([zeros_h, v], axis=2)
neg2 = mx.full((24, invisible), -mx.inf, dtype=mx.bfloat16)
mask_full2 = mx.concatenate([neg2, mask_v], axis=1)
out_full2 = mx.fast.scaled_dot_product_attention(
    q, k_full2, v_full2, scale=kw.get("scale"), mask=mask_full2[None, :, None, :],
    sinks=sinks.astype(mx.bfloat16)
)
print("leading-pad-inf diff:", mx.abs(out.astype(mx.float32) - out_full2.astype(mx.float32)).max().item())

# And with zero mask instead of -inf for invisible positions
zero_mask2 = mx.concatenate([mx.zeros((24, invisible), dtype=mx.bfloat16), mask_v], axis=1)
out_full3 = mx.fast.scaled_dot_product_attention(
    q, k_full2, v_full2, scale=kw.get("scale"), mask=zero_mask2[None, :, None, :],
    sinks=sinks.astype(mx.bfloat16)
)
print("leading-pad-zero-mask diff:", mx.abs(out.astype(mx.float32) - out_full3.astype(mx.float32)).max().item())

# Sanity: vanilla output only on first 2225 vs full 4096 — compare flattened visible regions can't be done directly,
# but let's directly compare: out vs out_full3 — outputs over full S.
print("out_v[0,0,0,:5]:", out[0,0,0,:5].tolist())
print("out_full2[0,0,0,:5]:", out_full2[0,0,0,:5].tolist())
print("out_full3[0,0,0,:5]:", out_full3[0,0,0,:5].tolist())
