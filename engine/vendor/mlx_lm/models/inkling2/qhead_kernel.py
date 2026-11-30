# Copyright © 2026 Apple Inc.
"""Fused NVFP4 matvec + softcap for the one-token lm_head pass.

Computes, for one token,
    out[i] = tanh(bf16(x @ W[i].T) / softcap) * softcap
for i in [0, N), where W is NVFP4-packed (4-bit E2M1, group_size=16, UE4M3
scales, one scalar global scale). Output is float32 softcapped logits.

One simdgroup per 4 output rows (mirrors the experts' kernel); the whole
vocab is processed by (N / 4) simdgroups. Weights are read once per call,
so the cost is ~N * (K/8) * 4B of packed data plus N * (K/16) scales.
"""

import mlx.core as mx
from functools import lru_cache

_KERNEL_SOURCE = r"""
    constexpr uint ROW_CNT = ROWS;
    constexpr uint K = SIZE;
    constexpr uint IN_PK = K / 8;
    constexpr uint IN_GRP = K / 16;

    const uint i = thread_position_in_grid.x;
    const uint lane = i & 31u;
    const uint sg = i >> 5;
    const uint row_group = sg;
    const uint first_row = row_group << 2;

    const float inv_scale_enc = global_scale[0] / (448.0f * 6.0f);
    const float sc_softcap = softcap[0];

    const device uint32_t* wbase = (const device uint32_t*)weight;
    const device uint8_t* sbase = (const device uint8_t*)scales;
    const device uint4* x4 = (const device uint4*)x;
    device float* outbase = (device float*)out;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int xlane = lane * 16;
    for (int kb = 0; kb < K; kb += 512) {
        const int rem = K - kb;
        if (rem < 512 && xlane >= rem) continue;

        uint4 xv0 = x4[(kb >> 3) + lane * 2];
        uint4 xv1 = x4[(kb >> 3) + lane * 2 + 1];

        float xf[16];
        xf[0]  = as_type<float>(xv0.x << 16);
        xf[1]  = as_type<float>(xv0.x & 0xffff0000u);
        xf[2]  = as_type<float>(xv0.y << 16);
        xf[3]  = as_type<float>(xv0.y & 0xffff0000u);
        xf[4]  = as_type<float>(xv0.z << 16);
        xf[5]  = as_type<float>(xv0.z & 0xffff0000u);
        xf[6]  = as_type<float>(xv0.w << 16);
        xf[7]  = as_type<float>(xv0.w & 0xffff0000u);
        xf[8]  = as_type<float>(xv1.x << 16);
        xf[9]  = as_type<float>(xv1.x & 0xffff0000u);
        xf[10] = as_type<float>(xv1.y << 16);
        xf[11] = as_type<float>(xv1.y & 0xffff0000u);
        xf[12] = as_type<float>(xv1.z << 16);
        xf[13] = as_type<float>(xv1.z & 0xffff0000u);
        xf[14] = as_type<float>(xv1.w << 16);
        xf[15] = as_type<float>(xv1.w & 0xffff0000u);

        const uint wrow = (kb >> 3) + lane * 2;
        const uint grp = (kb >> 4) + lane;

        uint32_t w0 = wbase[((first_row + 0) * IN_PK) + wrow];
        uint32_t w1 = wbase[((first_row + 0) * IN_PK) + wrow + 1];
        uint32_t w2 = wbase[((first_row + 1) * IN_PK) + wrow];
        uint32_t w3 = wbase[((first_row + 1) * IN_PK) + wrow + 1];
        uint32_t w4 = wbase[((first_row + 2) * IN_PK) + wrow];
        uint32_t w5 = wbase[((first_row + 2) * IN_PK) + wrow + 1];
        uint32_t w6 = wbase[((first_row + 3) * IN_PK) + wrow];
        uint32_t w7 = wbase[((first_row + 3) * IN_PK) + wrow + 1];

        uint8_t s0 = sbase[(first_row + 0) * IN_GRP + grp];
        uint8_t s1 = sbase[(first_row + 1) * IN_GRP + grp];
        uint8_t s2 = sbase[(first_row + 2) * IN_GRP + grp];
        uint8_t s3 = sbase[(first_row + 3) * IN_GRP + grp];

        uint16_t u0 = uint16_t(s0 & 0x7fu); u0 = (u0 << 7) | (((u0 + 1u) >> 7) << 14) | uint16_t((s0 >> 7) & 1u) << 15;
        uint16_t u1 = uint16_t(s1 & 0x7fu); u1 = (u1 << 7) | (((u1 + 1u) >> 7) << 14) | uint16_t((s1 >> 7) & 1u) << 15;
        uint16_t u2 = uint16_t(s2 & 0x7fu); u2 = (u2 << 7) | (((u2 + 1u) >> 7) << 14) | uint16_t((s2 >> 7) & 1u) << 15;
        uint16_t u3 = uint16_t(s3 & 0x7fu); u3 = (u3 << 7) | (((u3 + 1u) >> 7) << 14) | uint16_t((s3 >> 7) & 1u) << 15;
        float sc0 = float(as_type<half>(u0)) * 256.0f;
        float sc1 = float(as_type<half>(u1)) * 256.0f;
        float sc2 = float(as_type<half>(u2)) * 256.0f;
        float sc3 = float(as_type<half>(u3)) * 256.0f;

        float4 q_lo = decode4(w0 & 0x0F0F0F0Fu);
        float4 q_hi = decode4((w0 >> 4) & 0x0F0F0F0Fu);
        float sum0 = xf[0]*q_lo.x + xf[2]*q_lo.y + xf[4]*q_lo.z + xf[6]*q_lo.w
                   + xf[1]*q_hi.x + xf[3]*q_hi.y + xf[5]*q_hi.z + xf[7]*q_hi.w;
        q_lo = decode4(w1 & 0x0F0F0F0Fu);
        q_hi = decode4((w1 >> 4) & 0x0F0F0F0Fu);
        sum0 += xf[8]*q_lo.x + xf[10]*q_lo.y + xf[12]*q_lo.z + xf[14]*q_lo.w
              + xf[9]*q_hi.x + xf[11]*q_hi.y + xf[13]*q_hi.z + xf[15]*q_hi.w;

        float4 r_lo = decode4(w2 & 0x0F0F0F0Fu);
        float4 r_hi = decode4((w2 >> 4) & 0x0F0F0F0Fu);
        float sum1 = xf[0]*r_lo.x + xf[2]*r_lo.y + xf[4]*r_lo.z + xf[6]*r_lo.w
                   + xf[1]*r_hi.x + xf[3]*r_hi.y + xf[5]*r_hi.z + xf[7]*r_hi.w;
        r_lo = decode4(w3 & 0x0F0F0F0Fu);
        r_hi = decode4((w3 >> 4) & 0x0F0F0F0Fu);
        sum1 += xf[8]*r_lo.x + xf[10]*r_lo.y + xf[12]*r_lo.z + xf[14]*r_lo.w
              + xf[9]*r_hi.x + xf[11]*r_hi.y + xf[13]*r_hi.z + xf[15]*r_hi.w;

        float4 t_lo = decode4(w4 & 0x0F0F0F0Fu);
        float4 t_hi = decode4((w4 >> 4) & 0x0F0F0F0Fu);
        float sum2 = xf[0]*t_lo.x + xf[2]*t_lo.y + xf[4]*t_lo.z + xf[6]*t_lo.w
                   + xf[1]*t_hi.x + xf[3]*t_hi.y + xf[5]*t_hi.z + xf[7]*t_hi.w;
        t_lo = decode4(w5 & 0x0F0F0F0Fu);
        t_hi = decode4((w5 >> 4) & 0x0F0F0F0Fu);
        sum2 += xf[8]*t_lo.x + xf[10]*t_lo.y + xf[12]*t_lo.z + xf[14]*t_lo.w
              + xf[9]*t_hi.x + xf[11]*t_hi.y + xf[13]*t_hi.z + xf[15]*t_hi.w;

        float4 u_lo = decode4(w6 & 0x0F0F0F0Fu);
        float4 u_hi = decode4((w6 >> 4) & 0x0F0F0F0Fu);
        float sum3 = xf[0]*u_lo.x + xf[2]*u_lo.y + xf[4]*u_lo.z + xf[6]*u_lo.w
                   + xf[1]*u_hi.x + xf[3]*u_hi.y + xf[5]*u_hi.z + xf[7]*u_hi.w;
        u_lo = decode4(w7 & 0x0F0F0F0Fu);
        u_hi = decode4((w7 >> 4) & 0x0F0F0F0Fu);
        sum3 += xf[8]*u_lo.x + xf[10]*u_lo.y + xf[12]*u_lo.z + xf[14]*u_lo.w
              + xf[9]*u_hi.x + xf[11]*u_hi.y + xf[13]*u_hi.z + xf[15]*u_hi.w;

        acc0 += sc0 * sum0;
        acc1 += sc1 * sum1;
        acc2 += sc2 * sum2;
        acc3 += sc3 * sum3;
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        float v0 = float(bfloat16_t(acc0 * 16384.0f * inv_scale_enc));
        float v1 = float(bfloat16_t(acc1 * 16384.0f * inv_scale_enc));
        float v2 = float(bfloat16_t(acc2 * 16384.0f * inv_scale_enc));
        float v3 = float(bfloat16_t(acc3 * 16384.0f * inv_scale_enc));
        outbase[first_row + 0] = tanh(v0 / sc_softcap) * sc_softcap;
        outbase[first_row + 1] = tanh(v1 / sc_softcap) * sc_softcap;
        outbase[first_row + 2] = tanh(v2 / sc_softcap) * sc_softcap;
        outbase[first_row + 3] = tanh(v3 / sc_softcap) * sc_softcap;
    }
"""

_HEADER = """
    // 4 E2M1 nibbles (one per byte of x) -> exact fp16 values, times 2^-14
    static inline float4 decode4(uint32_t x) {
        const uint32_t e = x & 0x00FF00FFu;
        const uint32_t o = (x >> 8) & 0x00FF00FFu;
        const half2 a = as_type<half2>(((e & 0x00080008u) << 12) | ((e & 0x00070007u) << 9));
        const half2 b = as_type<half2>(((o & 0x00080008u) << 12) | ((o & 0x00070007u) << 9));
        return float4(float(a[0]), float(b[0]), float(a[1]), float(b[1]));
    }
"""


@lru_cache(maxsize=8)
def _kernel_for(size, rows):
    return mx.fast.metal_kernel(
        name="qhead_softcap",
        input_names=["x", "weight", "scales", "global_scale", "softcap"],
        output_names=["out"],
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
        header=_HEADER,
        source=_KERNEL_SOURCE,
    )


def qhead_softcap(x_flat, weight, scales, global_scale, softcap, num_rows=None):
    """x_flat: (K,) bf16; weight: (N, K/8) uint32; scales: (N, K/16) uint8;
    global_scale: (1,) float32; softcap: (1,) float32.
    Returns (N,) float32 softcapped logits."""
    N = int(weight.shape[0])
    assert N % 4 == 0, "N must be divisible by 4"
    k = int(weight.shape[1]) * 8
    kernel = _kernel_for(k, N)
    out = kernel(
        inputs=[x_flat, weight, scales, global_scale, softcap],
        template=[
            ("SIZE", k),
            ("ROWS", N),
        ],
        grid=((N // 4) * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N,)],
        output_dtypes=[mx.float32],
    )[0]
    return out
