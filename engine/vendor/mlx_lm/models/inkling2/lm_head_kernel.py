# Copyright © 2026 Apple Inc.
"""Fused lm_head matvec + softcap Metal kernel.

Computes float32 softcapped logits for one token:
    out[i] = tanh(bf16(x @ W[i].T) / softcap) * softcap
for i in [0, unpadded). One SIMD group per row. The caller argmaxes the
float32 row (matching the engine's current matmul -> astype -> tanh -> argmax).
"""

import mlx.core as mx
from functools import lru_cache

_KERNEL_SOURCE = """
    constexpr int C = COL;
    const uint i = thread_position_in_grid.x;
    const uint row = i >> 5;
    const uint lane = i & 31;
    const device uint4* x4 = (const device uint4*)(x);
    const device uint4* w4 = (const device uint4*)(W + size_t(row) * C);
    float acc = 0.0f;
    for (int j = 0; j < C / 256; ++j) {
        const uint idx = lane + 32 * j;
        uint4 xu = x4[idx];
        uint4 wu = w4[idx];
        float lo_x0 = as_type<float>(xu.x << 16);
        float hi_x0 = as_type<float>(xu.x & 0xffff0000u);
        float lo_x1 = as_type<float>(xu.y << 16);
        float hi_x1 = as_type<float>(xu.y & 0xffff0000u);
        float lo_x2 = as_type<float>(xu.z << 16);
        float hi_x2 = as_type<float>(xu.z & 0xffff0000u);
        float lo_x3 = as_type<float>(xu.w << 16);
        float hi_x3 = as_type<float>(xu.w & 0xffff0000u);
        float lo_w0 = as_type<float>(wu.x << 16);
        float hi_w0 = as_type<float>(wu.x & 0xffff0000u);
        float lo_w1 = as_type<float>(wu.y << 16);
        float hi_w1 = as_type<float>(wu.y & 0xffff0000u);
        float lo_w2 = as_type<float>(wu.z << 16);
        float hi_w2 = as_type<float>(wu.z & 0xffff0000u);
        float lo_w3 = as_type<float>(wu.w << 16);
        float hi_w3 = as_type<float>(wu.w & 0xffff0000u);
        acc += lo_x0 * lo_w0 + hi_x0 * hi_w0;
        acc += lo_x1 * lo_w1 + hi_x1 * hi_w1;
        acc += lo_x2 * lo_w2 + hi_x2 * hi_w2;
        acc += lo_x3 * lo_w3 + hi_x3 * hi_w3;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float v = float(bfloat16_t(acc));
        float s = softcap[0];
        out[row] = tanh(v / s) * s;
    }
"""


@lru_cache(maxsize=1)
def _kernel_for(col):
    return mx.fast.metal_kernel(
        name="lm_head_softcap",
        input_names=["x", "W", "softcap"],
        output_names=["out"],
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
        source=_KERNEL_SOURCE,
    )


def lm_head_softcap(x, weight, softcap, unpadded):
    """x: (1, 1, C) or (C,) bf16. weight: (N, C) bf16. Returns (unpadded,) float32.
    Computes tanh(bf16(matvec) / softcap) * softcap per row."""
    x_flat = x.reshape(-1)
    N = min(unpadded, weight.shape[0])
    C = weight.shape[1]
    kernel = _kernel_for(C)
    result = kernel(
        inputs=[x_flat, weight, mx.array([softcap], dtype=mx.float32)],
        template=[
            ("COL", C),
            ("T", weight.dtype),
        ],
        grid=(N * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N,)],
        output_dtypes=[mx.float32],
    )
    return result[0]
