#!/Users/Shared/inkling2/py/bin/python
"""Does the masked SDPA over a wide (filled+padded) buffer match the narrow (exact-fill) one?"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine" / "vendor"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx

B, H, L, S, D = 1, 24, 1, 32, 128
fill = S
wide = 1024

torch = None

import mlx.core as mx
torch_seed = 42
g = mx.random.key(0)
query = mx.random.normal((B, H, L, D), key=g).astype(mx.bfloat16)
key = mx.random.normal((B, H, fill, D), key=mx.random.key(1)).astype(mx.bfloat16)
value = mx.random.normal((B, H, fill, D), key=mx.random.key(2)).astype(mx.bfloat16)
sinks = mx.random.normal((B, 1, H), key=mx.random.key(3)).astype(mx.bfloat16)

# vanilla width
mask = mx.where(mx.ones((H, fill)), 1.0, -mx.inf).astype(mx.bfloat16)
out_narrow = mx.fast.scaled_dot_product_attention(
    query, key, value, scale=D**-0.5, mask=mask[None, :, None, :],
    sinks=sinks[0, 0].astype(mx.bfloat16),
)

# wide width: same values front-loaded, rest masked
key_w = mx.zeros((B, H, wide, D), dtype=mx.bfloat16)
value_w = mx.zeros((B, H, wide, D), dtype=mx.bfloat16)
key_w = mx.concatenate([key, mx.zeros((B, H, wide - fill, D), dtype=mx.bfloat16)], axis=2)
value_w = mx.concatenate([value, mx.zeros((B, H, wide - fill, D), dtype=mx.bfloat16)], axis=2)
mask_w = mx.where(mx.concatenate([mx.ones((H, fill)), mx.zeros((H, wide - fill))], axis=1), 1.0, -mx.inf).astype(mx.bfloat16)
out_wide = mx.fast.scaled_dot_product_attention(
    query, key_w, value_w, scale=D**-0.5, mask=mask_w[None, :, None, :],
    sinks=sinks[0, 0].astype(mx.bfloat16),
)
print("narrow vs wide max abs delta:", float(mx.abs(out_narrow - out_wide).max().item()))
print("narrow sample:", float(out_narrow[0, 0, 0, 0].item()))
print("wide sample:", float(out_wide[0, 0, 0, 0].item()))
