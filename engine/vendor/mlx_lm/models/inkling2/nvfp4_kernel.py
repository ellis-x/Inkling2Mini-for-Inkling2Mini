# Copyright © 2026 Apple Inc.
"""Custom NVFP4 gather mat-vec kernel for the 8-of-128 one-token decode case.

Computes, for each active expert (rhs_indices) and each output row:
    out[slot, i] = sum_j W[expert, i, j] * x[slot, j]

Weights are NVFP4-packed: 4-bit E2M1 values, group_size=16, UE4M3 scales,
and an optional per-expert global scale (folded as inv_scale_enc =
global_scale / (F8E4M3_MAX * F4E2M1_MAX)). The output is bf16 (T = bfloat16),
matching mx.gather_qmm semantics for transpose=True.

Per simdgroup: one expert slot x 4 output rows x the full reduction. Each
lane covers 16 elements per 512-element block (4 rows share the x load).
The tail block (when K is not a multiple of 512) skips lanes beyond `rem`.
"""

import mlx.core as mx
from functools import lru_cache

_KERNEL_SOURCE = r"""
    constexpr uint ROW_CNT = ROWS;
    constexpr uint K = SIZE;
    constexpr uint IN_PK = K / 8;   // uint32 per row
    constexpr uint IN_GRP = K / 16; // groups per row

    const uint i = thread_position_in_grid.x;
    const uint lane = i & 31u;
    const uint sg = i >> 5;
    const uint rows_per_expert = ROW_CNT >> 2;
    const uint expert_slot = sg / rows_per_expert;
    const uint row_group = sg - expert_slot * rows_per_expert;
    const uint first_row = row_group << 2;

    const uint expert = indices[expert_slot];
    const float inv_scale_enc = global_scale[expert] / (448.0f * 6.0f);

    const device uint32_t* wbase = (const device uint32_t*)weight + size_t(expert) * (ROW_CNT * IN_PK);
    const device uint8_t* sbase = (const device uint8_t*)scales + size_t(expert) * (ROW_CNT * IN_GRP);
    const device uint4* x4 = (const device uint4*)x + (PER_EXPERT_X != 0 ? size_t(expert_slot) * (K >> 3) : 0);
    device bfloat16_t* outbase = (device bfloat16_t*)out + size_t(expert_slot) * ROW_CNT;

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

        // fp8_e4m3 decode for the 4 scales
        uint16_t u0 = uint16_t(s0 & 0x7fu); u0 = (u0 << 7) | (((u0 + 1u) >> 7) << 14) | uint16_t((s0 >> 7) & 1u) << 15;
        uint16_t u1 = uint16_t(s1 & 0x7fu); u1 = (u1 << 7) | (((u1 + 1u) >> 7) << 14) | uint16_t((s1 >> 7) & 1u) << 15;
        uint16_t u2 = uint16_t(s2 & 0x7fu); u2 = (u2 << 7) | (((u2 + 1u) >> 7) << 14) | uint16_t((s2 >> 7) & 1u) << 15;
        uint16_t u3 = uint16_t(s3 & 0x7fu); u3 = (u3 << 7) | (((u3 + 1u) >> 7) << 14) | uint16_t((s3 >> 7) & 1u) << 15;
        float sc0 = float(as_type<half>(u0)) * 256.0f;
        float sc1 = float(as_type<half>(u1)) * 256.0f;
        float sc2 = float(as_type<half>(u2)) * 256.0f;
        float sc3 = float(as_type<half>(u3)) * 256.0f;

        // 8-element decode per uint32 (2 half2 ops per uint32: lo + hi nibbles)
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
        outbase[first_row + 0] = bfloat16_t(acc0 * 16384.0f * inv_scale_enc);
        outbase[first_row + 1] = bfloat16_t(acc1 * 16384.0f * inv_scale_enc);
        outbase[first_row + 2] = bfloat16_t(acc2 * 16384.0f * inv_scale_enc);
        outbase[first_row + 3] = bfloat16_t(acc3 * 16384.0f * inv_scale_enc);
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
def _kernel_for(size, rows, per_expert):
    return mx.fast.metal_kernel(
        name="nvfp4_gather_matvec",
        input_names=["x", "weight", "scales", "global_scale", "indices"],
        output_names=["out"],
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
        header=_HEADER,
        source=_KERNEL_SOURCE,
    )


def nvfp4_gather_matvec(x_flat, weight, scales, global_scale, indices,
                        per_expert_x=False, num_experts=8):
    """x_flat: (K,) or (8*K,) bf16; weight: (128, ROWS, K/8) uint32;
    scales: (128, ROWS, K/16) uint8; global_scale: (128,) float32;
    indices: (8,) uint32.
    Returns (8, ROWS) bf16."""
    rows = int(weight.shape[1])
    k = int(weight.shape[2]) * 8
    per_expert = 1 if per_expert_x else 0
    kernel = _kernel_for(k, rows, per_expert)
    out = kernel(
        inputs=[x_flat, weight, scales, global_scale, indices],
        template=[
            ("SIZE", k),
            ("ROWS", rows),
            ("PER_EXPERT_X", per_expert),
        ],
        grid=(num_experts * (rows // 4) * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_experts, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out
