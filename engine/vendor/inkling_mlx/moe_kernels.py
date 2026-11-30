"""Vendored M=1 MoE kernels (NVFP4 & MXFP8) from inkling-mlx.

Origin: github.com/Balllvin/inkling-mlx @ e9c9113 (see PROVENANCE.md).
Only the M=1 expert path is kept: the NVFP4/MXFP8 gate/up (w13) and down
projection sources and the `moe_m1_experts` dispatcher returning per-slot
outputs (M, TOP_K, D), unweighted. Grouped/bucket/native-prefill code is
not vendored.
"""

from __future__ import annotations

import mlx.core as mx

_DECODERS_HEADER = r"""
constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline float decode_fp8_e4m3(uint8_t value) {
    half decoded = as_type<half>(ushort((value & 127) << 7));
    decoded *= 256.0f;
    return float(value & 128 ? -decoded : decoded);
}

inline float decode_fp8_e8m0(uint8_t value) {
    uint32_t decoded = value == 0 ? 0x400000 : uint32_t(value) << 23;
    return as_type<float>(decoded);
}

inline float reduce8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float softcapped_swiglu(float gate, float up, float gate_cap, float up_cap) {
    float g = metal::precise::tanh(gate / gate_cap) * gate_cap
              * (1.0f / (1.0f + metal::precise::exp(-gate)));
    float u = metal::precise::tanh(up / up_cap) * up_cap;
    return g * u;
}

inline float dot8_nvfp4(uint w, vec<bfloat, 4> x0, vec<bfloat, 4> x1) {
    return float(x0[0]) * E2M1_LUT[w & 0xFu]
         + float(x0[1]) * E2M1_LUT[(w >> 4) & 0xFu]
         + float(x0[2]) * E2M1_LUT[(w >> 8) & 0xFu]
         + float(x0[3]) * E2M1_LUT[(w >> 12) & 0xFu]
         + float(x1[0]) * E2M1_LUT[(w >> 16) & 0xFu]
         + float(x1[1]) * E2M1_LUT[(w >> 20) & 0xFu]
         + float(x1[2]) * E2M1_LUT[(w >> 24) & 0xFu]
         + float(x1[3]) * E2M1_LUT[(w >> 28) & 0xFu];
}

inline float dot4_fp8(uint w, vec<bfloat, 4> x0) {
    return float(x0[0]) * decode_fp8_e4m3(w & 0xFFu)
         + float(x0[1]) * decode_fp8_e4m3((w >> 8) & 0xFFu)
         + float(x0[2]) * decode_fp8_e4m3((w >> 16) & 0xFFu)
         + float(x0[3]) * decode_fp8_e4m3((w >> 24) & 0xFFu);
}

"""

_M1_W13_NVFP4_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint slane = lane & 7u;
    const uint sg = simdgroup_index_in_threadgroup;
    const int r = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * 4 + int(sub);
    const int slot = int(threadgroup_position_in_grid.y);
    const int m = int(threadgroup_position_in_grid.z);
    if (r >= INTER) return;

    const uint e = inds[m * TOP_K + slot];
    const float oscale = gscale[e] * (1.0f / 2688.0f);
    const float gate_cap = caps[0];
    const float up_cap = caps[1];

    constexpr int PAIRS = K / 32;
    constexpr int GROUPS = K / 16;
    constexpr int W_STRIDE = K / 8;
    const device bfloat* xm = x + size_t(m) * K;
    const size_t w_base_g = (size_t(e) * (2 * INTER) + size_t(2 * r)) * W_STRIDE;
    const size_t w_base_u = w_base_g + W_STRIDE;
    const size_t s_base_g = (size_t(e) * (2 * INTER) + size_t(2 * r)) * GROUPS;
    const size_t s_base_u = s_base_g + GROUPS;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int p = int(slane); p < PAIRS; p += 8) {
        const uint4 wg = *(const device uint4*)(w + w_base_g + p * 4);
        const uchar2 sg2 = *(const device uchar2*)(scales + s_base_g + p * 2);
        const uint4 wu = *(const device uint4*)(w + w_base_u + p * 4);
        const uchar2 su2 = *(const device uchar2*)(scales + s_base_u + p * 2);
        auto xp = (const device vec<bfloat, 4>*)(xm + p * 32);
        {
            const vec<bfloat, 4> x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            acc_g += (dot8_nvfp4(wg.x, x0, x1) + dot8_nvfp4(wg.y, x2, x3)) * decode_fp8_e4m3(sg2.x);
            acc_u += (dot8_nvfp4(wu.x, x0, x1) + dot8_nvfp4(wu.y, x2, x3)) * decode_fp8_e4m3(su2.x);
        }
        {
            const vec<bfloat, 4> x0 = xp[4], x1 = xp[5], x2 = xp[6], x3 = xp[7];
            acc_g += (dot8_nvfp4(wg.z, x0, x1) + dot8_nvfp4(wg.w, x2, x3)) * decode_fp8_e4m3(sg2.y);
            acc_u += (dot8_nvfp4(wu.z, x0, x1) + dot8_nvfp4(wu.w, x2, x3)) * decode_fp8_e4m3(su2.y);
        }
    }

    const float gate = float(bfloat(reduce8(acc_g) * oscale));
    const float up = float(bfloat(reduce8(acc_u) * oscale));
    if (slane == 0) {
        out[(size_t(m) * TOP_K + slot) * INTER + r] = bfloat(softcapped_swiglu(gate, up, gate_cap, up_cap));
    }
"""

_M1_W13_MXFP8_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint slane = lane & 7u;
    const uint sg = simdgroup_index_in_threadgroup;
    const int r = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * 4 + int(sub);
    const int slot = int(threadgroup_position_in_grid.y);
    const int m = int(threadgroup_position_in_grid.z);
    if (r >= INTER) return;

    const uint e = inds[m * TOP_K + slot];
    const float gate_cap = caps[0];
    const float up_cap = caps[1];

    constexpr int HGROUPS = K / 16;
    constexpr int SGROUPS = K / 32;
    constexpr int W_STRIDE = K / 4;
    const device bfloat* xm = x + size_t(m) * K;
    const size_t w_base_g = (size_t(e) * (2 * INTER) + size_t(2 * r)) * W_STRIDE;
    const size_t w_base_u = w_base_g + W_STRIDE;
    const size_t s_base_g = (size_t(e) * (2 * INTER) + size_t(2 * r)) * SGROUPS;
    const size_t s_base_u = s_base_g + SGROUPS;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hg = int(slane); hg < HGROUPS; hg += 8) {
        const uint4 wg = *(const device uint4*)(w + w_base_g + hg * 4);
        const float sg_val = decode_fp8_e8m0(scales[s_base_g + (hg >> 1)]);
        const uint4 wu = *(const device uint4*)(w + w_base_u + hg * 4);
        const float su_val = decode_fp8_e8m0(scales[s_base_u + (hg >> 1)]);
        auto xp = (const device vec<bfloat, 4>*)(xm + hg * 16);
        const vec<bfloat, 4> x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        acc_g += (dot4_fp8(wg.x, x0) + dot4_fp8(wg.y, x1) + dot4_fp8(wg.z, x2) + dot4_fp8(wg.w, x3)) * sg_val;
        acc_u += (dot4_fp8(wu.x, x0) + dot4_fp8(wu.y, x1) + dot4_fp8(wu.z, x2) + dot4_fp8(wu.w, x3)) * su_val;
    }

    const float gate = float(bfloat(reduce8(acc_g)));
    const float up = float(bfloat(reduce8(acc_u)));
    if (slane == 0) {
        out[(size_t(m) * TOP_K + slot) * INTER + r] = bfloat(softcapped_swiglu(gate, up, gate_cap, up_cap));
    }
"""

_M1_W2_SPLIT_NVFP4_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint slane = lane & 7u;
    const uint sg = simdgroup_index_in_threadgroup;
    const int d = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * 4 + int(sub);
    const int slot = int(threadgroup_position_in_grid.y);
    const int m = int(threadgroup_position_in_grid.z);
    if (d >= D) return;

    const uint e = inds[m * TOP_K + slot];
    const float oscale = gscale[e] * (1.0f / 2688.0f);
    const device bfloat* hm = h + (size_t(m) * TOP_K + slot) * INTER;

    constexpr int GROUPS = INTER / 16;
    constexpr int W_STRIDE = INTER / 8;
    const size_t w_base = (size_t(e) * D + size_t(d)) * W_STRIDE;
    const size_t s_base = (size_t(e) * D + size_t(d)) * GROUPS;

    float acc = 0.0f;
    for (int g = int(slane); g < GROUPS; g += 8) {
        const uint2 ww = *(const device uint2*)(w + w_base + g * 2);
        const float sv = decode_fp8_e4m3(scales[s_base + g]);
        auto hp = (const device vec<bfloat, 4>*)(hm + g * 16);
        acc += (dot8_nvfp4(ww.x, hp[0], hp[1]) + dot8_nvfp4(ww.y, hp[2], hp[3])) * sv;
    }
    const bfloat yk = bfloat(reduce8(acc) * oscale);
    if (slane == 0) {
        ys[(size_t(m) * TOP_K + slot) * D + d] = yk;
    }
"""

_M1_W2_SPLIT_MXFP8_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint slane = lane & 7u;
    const uint sg = simdgroup_index_in_threadgroup;
    const int d = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * 4 + int(sub);
    const int slot = int(threadgroup_position_in_grid.y);
    const int m = int(threadgroup_position_in_grid.z);
    if (d >= D) return;

    const uint e = inds[m * TOP_K + slot];
    const device bfloat* hm = h + (size_t(m) * TOP_K + slot) * INTER;

    constexpr int HGROUPS = INTER / 16;
    constexpr int SGROUPS = INTER / 32;
    constexpr int W_STRIDE = INTER / 4;
    const size_t w_base = (size_t(e) * D + size_t(d)) * W_STRIDE;
    const size_t s_base = (size_t(e) * D + size_t(d)) * SGROUPS;

    float acc = 0.0f;
    for (int hg = int(slane); hg < HGROUPS; hg += 8) {
        const uint4 ww = *(const device uint4*)(w + w_base + hg * 4);
        const float sv = decode_fp8_e8m0(scales[s_base + (hg >> 1)]);
        auto hp = (const device vec<bfloat, 4>*)(hm + hg * 16);
        acc += (dot4_fp8(ww.x, hp[0]) + dot4_fp8(ww.y, hp[1]) + dot4_fp8(ww.z, hp[2]) + dot4_fp8(ww.w, hp[3])) * sv;
    }
    const bfloat yk = bfloat(reduce8(acc));
    if (slane == 0) {
        ys[(size_t(m) * TOP_K + slot) * D + d] = yk;
    }
"""

_MK: dict = {}
_CAPS: dict = {}


def _get_caps(gate_cap: float, up_cap: float) -> mx.array:
    key = (float(gate_cap), float(up_cap))
    arr = _CAPS.get(key)
    if arr is None:
        arr = _CAPS[key] = mx.array([gate_cap, up_cap], dtype=mx.float32)
    return arr


def _mk(name: str, inputs: list[str], outputs: list[str], source: str):
    k = _MK.get(name)
    if k is None:
        k = _MK[name] = mx.fast.metal_kernel(
            name="inkling_moe3_" + name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=_DECODERS_HEADER,
        )
    return k


def moe_m1_experts(
    x: mx.array,
    inds: mx.array,
    moe,
    *,
    sg_w13: int | None = None,
    sg_w2: int | None = None,
) -> mx.array:
    """M=1..2 MoE experts, returning unweighted per-slot outputs (M, TOP_K, D).

    `moe` needs: .w13_proj.{weight,scales,global_scale,mode},
    .down_proj.{weight,scales,global_scale,input_dims,output_dims},
    .top_k, .gate_cap, .up_cap.
    """
    m = x.shape[0]
    k_dim = x.shape[-1]
    inter = moe.down_proj.input_dims
    d_out = moe.down_proj.output_dims
    top_k = moe.top_k
    mode = moe.w13_proj.mode
    if sg_w13 is None:
        sg_w13 = 8 if mode == "nvfp4" else 4
    if sg_w2 is None:
        sg_w2 = 8
    caps = _get_caps(moe.gate_cap, moe.up_cap)
    inds_u = inds.reshape(m, top_k).astype(mx.uint32)

    nx13 = (inter + sg_w13 * 4 - 1) // (sg_w13 * 4)
    nx2 = (d_out + sg_w2 * 4 - 1) // (sg_w2 * 4)

    if mode == "nvfp4":
        h = _mk(
            "m1_w13_nvfp4",
            ["x", "w", "scales", "gscale", "inds", "caps"],
            ["out"],
            _M1_W13_NVFP4_SRC,
        )(
            inputs=[x.reshape(m, k_dim), moe.w13_proj.weight, moe.w13_proj.scales, moe.w13_proj.global_scale, inds_u, caps],
            template=[("K", k_dim), ("INTER", inter), ("TOP_K", top_k), ("SG", sg_w13)],
            grid=(nx13 * 32 * sg_w13, top_k, m),
            threadgroup=(32 * sg_w13, 1, 1),
            output_shapes=[(m, top_k, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        ys = _mk(
            "m1_w2_split_nvfp4",
            ["h", "w", "scales", "gscale", "inds"],
            ["ys"],
            _M1_W2_SPLIT_NVFP4_SRC,
        )(
            inputs=[h, moe.down_proj.weight, moe.down_proj.scales, moe.down_proj.global_scale, inds_u],
            template=[("D", d_out), ("INTER", inter), ("TOP_K", top_k), ("SG", sg_w2)],
            grid=(nx2 * 32 * sg_w2, top_k, m),
            threadgroup=(32 * sg_w2, 1, 1),
            output_shapes=[(m, top_k, d_out)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return ys
    else:
        h = _mk(
            "m1_w13_mxfp8",
            ["x", "w", "scales", "inds", "caps"],
            ["out"],
            _M1_W13_MXFP8_SRC,
        )(
            inputs=[x.reshape(m, k_dim), moe.w13_proj.weight, moe.w13_proj.scales, inds_u, caps],
            template=[("K", k_dim), ("INTER", inter), ("TOP_K", top_k), ("SG", sg_w13)],
            grid=(nx13 * 32 * sg_w13, top_k, m),
            threadgroup=(32 * sg_w13, 1, 1),
            output_shapes=[(m, top_k, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        ys = _mk(
            "m1_w2_split_mxfp8",
            ["h", "w", "scales", "inds"],
            ["ys"],
            _M1_W2_SPLIT_MXFP8_SRC,
        )(
            inputs=[h, moe.down_proj.weight, moe.down_proj.scales, inds_u],
            template=[("D", d_out), ("INTER", inter), ("TOP_K", top_k), ("SG", sg_w2)],
            grid=(nx2 * 32 * sg_w2, top_k, m),
            threadgroup=(32 * sg_w2, 1, 1),
            output_shapes=[(m, top_k, d_out)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return ys
