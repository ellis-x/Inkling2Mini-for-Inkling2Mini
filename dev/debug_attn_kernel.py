#!/Users/Shared/inkling2/py/bin/python
import sys
from pathlib import Path
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx

# Reproduce the exact attention computation for a global visit.
# vanilla: S = 2225 — flat: S = 4096 — same visible region [0, 2224].
B, Hq, L, Hkv, D, R = 1, 24, 1, 8, 128, 1024
S = 2225
q = mx.zeros((1, 24, 1, 128), dtype=mx.bfloat16)
k = mx.zeros((1, 8, S, 128), dtype=mx.bfloat16)
v = mx.zeros((1, 8, S, 128), dtype=mx.bfloat16)
position_bias = mx.zeros((1, 1, 24, R), dtype=mx.bfloat16).astype(mx.float32)
sinks = mx.zeros((1, 1, 24), dtype=mx.bfloat16)
scaling = 128 ** -0.5

# vanilla mask values
end = 2225
query_positions = mx.array([2224], dtype=mx.int32)
key_positions_v = mx.arange(2225)
distance_v = query_positions.reshape(1) - key_positions_v.reshape(S)
bias_v = mx.take(position_bias[0, 0], mx.clip(distance_v, 0, R - 1), axis=-1)
bias_v = mx.where(distance_v < R, bias_v, mx.zeros_like(bias_v))
visible_v = (distance_v >= 0) & (key_positions_v >= 0)
mask_v = mx.where(visible_v, bias_v, -mx.inf).astype(mx.bfloat16)

out_v = mx.fast.scaled_dot_product_attention(
    q, k, v, scale=scaling, mask=mask_v[None, :, None, :], sinks=sinks[0, 0].astype(mx.bfloat16)
)

# flat mask (full buffer, dynamic offset)
end_dyn = mx.array([2225], dtype=mx.int32)
S_full = 4096
query_positions_f = (end_dyn - 1)[:, None] + mx.arange(1)
key_positions_f = (end_dyn - S_full)[:, None] + mx.arange(S_full)
distance_f = query_positions_f.reshape(1) - key_positions_f.reshape(S_full)
bias_f = mx.take(position_bias[0, 0], mx.clip(distance_f, 0, R - 1), axis=-1)
bias_f = mx.where(distance_f < R, bias_f, mx.zeros_like(bias_f))
visible_f = (distance_f >= 0) & (key_positions_f.reshape(S_full) >= 0)
mask_f = mx.where(visible_f, bias_f, -mx.inf).astype(mx.bfloat16)

print("mask_v shape:", mask_v.shape, "mask_f shape:", mask_f.shape)
print("distance_v:", distance_v[:5].tolist(), "...", distance_v[-5:].tolist())
print("distance_f[:5]:", distance_f[:5].tolist(), "distance_f[-5:]:", distance_f[-5:].tolist())
print("visible_v count:", visible_v.sum().item(), "visible_f count:", visible_f.sum().item())

k_full = mx.zeros((1, 8, S_full, 128), dtype=mx.bfloat16)
v_full = mx.zeros((1, 8, S_full, 128), dtype=mx.bfloat16)
k_full[..., :S, :] = k
v_full[..., :S, :] = v
out_f = mx.fast.scaled_dot_product_attention(
    q, k_full, v_full, scale=scaling, mask=mask_f[None, :, None, :], sinks=sinks[0, 0].astype(mx.bfloat16)
)

print("out_v shape:", out_v.shape, "out_f shape:", out_f.shape)
print("out diff:", mx.abs(out_v.astype(mx.float32) - out_f.astype(mx.float32)).max().item())

# Now check: does the kernel handle S=4096 with -inf masks differently? Test with non-inf mask constant.
mask_f2 = mx.where(visible_f, bias_f, mx.zeros_like(bias_f)).astype(mx.bfloat16)
out_f2 = mx.fast.scaled_dot_product_attention(
    q, k_full, v_full, scale=scaling, mask=mask_f2[None, :, None, :], sinks=sinks[0, 0].astype(mx.bfloat16)
)
mask_v2 = mx.where(visible_v, bias_v, mx.zeros_like(bias_v)).astype(mx.bfloat16)
out_v2 = mx.fast.scaled_dot_product_attention(
    q, k, v, scale=scaling, mask=mask_v2[None, :, None, :], sinks=sinks[0, 0].astype(mx.bfloat16)
)
print("zero-mask out diff:", mx.abs(out_v2.astype(mx.float32) - out_f2.astype(mx.float32)).max().item())
