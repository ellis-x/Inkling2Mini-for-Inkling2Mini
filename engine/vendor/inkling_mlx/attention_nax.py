"""NAX prefill attention for Inkling-2-Mini (pure Python + mx.fast).

Vendored from inkling-mlx (MIT, see LICENSE/PROVENANCE.md in this directory),
commit e9c9113bb6478047a703ea5ca6f75523a3fee5ed. Only the prefill attention
paths for this model are vendored:

- `relative_attention_nax`: M5 NAX SDPA with exact sink-shift identity, NAX
  rel GEMM (rel table materialised), and SWA q_blk=256 tiling.
- `relative_attention_fused_rel`: pure-Python fallback (shared-KV GQA,
  BQ=64/BK=32, fused rel projection) used when the key span exceeds 32768.
- `_build_rel_mask_fast_kernel`: fused rel-bias/sink mask builder.

The L=1 decode path is intentionally NOT vendored here.
"""

from __future__ import annotations

import mlx.core as mx


_RELATIVE_ATTENTION_FUSED_REL_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 32;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    constexpr int G = HQ / HKV;
    constexpr int Q_SG = BQ / 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int kv_head = threadgroup_position_in_grid.y;
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const int start = key_start[batch];
    const float qscale = scale * LOG2E;

    const int gh = int(sg) / Q_SG;
    const int q_sg = int(sg) % Q_SG;
    const int head = kv_head * G + gh;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row_local = q_sg * 8 + fm;
    const int row = q0 + row_local;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    threadgroup bfloat Ks[D * LDK];
    threadgroup bfloat Vs[BK * LDV];
    threadgroup bfloat Rs[G * BQ * 16];

    for (int idx = int(tid); idx < G * BQ * 4; idx += TG) {
        const int h_l = idx / (BQ * 4);
        const int r_l = (idx / 4) % BQ;
        const int c4 = (idx % 4) * 4;
        const int gr = q0 + r_l;
        vec<T, 4> rv4 = vec<T, 4>(0);
        if (gr < L) {
            const device T* rp = r_vec + (size_t(batch * L + gr) * HQ + (kv_head * G + h_l)) * 16 + c4;
            rv4 = *(const device vec<T, 4>*)rp;
        }
        const int base = (h_l * BQ + r_l) * 16 + c4;
        Rs[base] = bfloat(rv4[0]);
        Rs[base + 1] = bfloat(rv4[1]);
        Rs[base + 2] = bfloat(rv4[2]);
        Rs[base + 3] = bfloat(rv4[3]);
    }

    simdgroup_bfloat8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        bfloat q0v = bfloat(0.0f), q1v = bfloat(0.0f);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            q0v = bfloat(qp[0]);
            q1v = bfloat(qp[1]);
        }
        q_frag[db].thread_elements()[0] = q0v;
        q_frag[db].thread_elements()[1] = q1v;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    first_key = max(first_key, start);
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];
    const threadgroup bfloat* r_row = Rs + (gh * BQ + row_local) * 16;

    for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * D / 8; c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            vec<T, 4> kv0 = vec<T, 4>(0), kv1 = vec<T, 4>(0);
            vec<T, 4> vv0 = vec<T, 4>(0), vv1 = vec<T, 4>(0);
            if (key < S) {
                auto kp = (const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                auto vp = (const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
                kv0 = kp[0]; kv1 = kp[1];
                vv0 = vp[0]; vv1 = vp[1];
            }
            for (int j = 0; j < 4; ++j) {
                Ks[(col + j) * LDK + r] = bfloat(kv0[j]);
                Ks[(col + 4 + j) * LDK + r] = bfloat(kv1[j]);
                Vs[r * LDV + col + j] = bfloat(vv0[j]);
                Vs[r * LDV + col + 4 + j] = bfloat(vv1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + q_sg * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_bfloat8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        const bool tile_has_rel = (first_diag - (k0 + BK - 1)) < R;
        const bool tile_full_vis = row_ok && (k0 >= start) && (k0 + BK - 1 <= diag)
            && (WINDOW == 0 || (diag - k0) < WINDOW);
        float tile_max = -INFINITY;
        if (tile_full_vis && !tile_has_rel) {
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const float s = scores[kb].thread_elements()[e] * qscale;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        } else {
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key;
                    const bool visible = row_ok && d >= 0 && key >= start
                        && (WINDOW == 0 || d < WINDOW);
                    float s = -INFINITY;
                    if (visible) {
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (tile_has_rel && d < R) {
                            auto pp = (const device vec<T, 4>*)(rel_proj_t + size_t(d) * 16);
                            const vec<T, 4> p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
                            const float b = float(r_row[0])*float(p0[0]) + float(r_row[1])*float(p0[1])
                                          + float(r_row[2])*float(p0[2]) + float(r_row[3])*float(p0[3])
                                          + float(r_row[4])*float(p1[0]) + float(r_row[5])*float(p1[1])
                                          + float(r_row[6])*float(p1[2]) + float(r_row[7])*float(p1[3])
                                          + float(r_row[8])*float(p2[0]) + float(r_row[9])*float(p2[1])
                                          + float(r_row[10])*float(p2[2]) + float(r_row[11])*float(p2[3])
                                          + float(r_row[12])*float(p3[0]) + float(r_row[13])*float(p3[1])
                                          + float(r_row[14])*float(p3[2]) + float(r_row[15])*float(p3[3]);
                            s += float(T(b)) * LOG2E;
                        }
                    }
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = metal::precise::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_bfloat8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = metal::precise::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = bfloat(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;
        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_bfloat8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(acc[db].thread_elements()[0] / row_sum);
            op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] / row_sum);
        }
    }
"""

_relative_attention_fused_rel_kernel = mx.fast.metal_kernel(
    name="inkling2_relative_attention_fused_rel_gqa",
    input_names=["q", "k", "v", "r_vec", "rel_proj_t", "sinks", "key_start", "sizes", "scale"],
    output_names=["out"],
    source=_RELATIVE_ATTENTION_FUSED_REL_SOURCE,
    ensure_row_contiguous=False,
)


def relative_attention_fused_rel(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    r_vec: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    key_start: mx.array,
) -> mx.array:
    """Shared-KV GQA (BQ=64, BK=32) causal flash attention fusing r @ rel_proj with zero register spill."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    R = rel_proj_t.shape[0]
    g = Hq // Hkv
    q_sg = 8 if g <= 3 else max(1, 32 // g)
    bq = q_sg * 8
    tg = g * q_sg * 32
    return _relative_attention_fused_rel_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(r_vec),
            rel_proj_t,
            mx.contiguous(sinks.astype(mx.float32)),
            mx.contiguous(key_start.astype(mx.int32)),
            mx.array([L, S], dtype=mx.int32),
            mx.array(scale, dtype=mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", R),
            ("WINDOW", window),
            ("BQ", bq),
            ("TG", tg),
        ],
        grid=((L + bq - 1) // bq * tg, Hkv, B),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


_BUILD_REL_MASK_FAST_SRC = r"""
    const int k = int(thread_position_in_grid.x);     // 0..S-1
    const int q_idx = int(thread_position_in_grid.y); // 0..QL-1
    const int bh = int(thread_position_in_grid.z);    // batch * HQ + head
    const int QL = sizes[0], S = sizes[1], diag_base = sizes[2];
    if (k >= S || q_idx >= QL) return;
    const int batch = bh / HQ;
    const int head = bh % HQ;
    const size_t out_i = (size_t(bh) * QL + q_idx) * S + k;
    const int diag = diag_base + q_idx;
    const int d = diag - k;
    const int start = key_start[batch];
    if (d < 0 || k < start || (WINDOW > 0 && d >= WINDOW)) {
        mask[out_i] = T(-INFINITY);
        return;
    }
    const float sk = sinks[(size_t(batch) * QL + q_idx) * HQ + head];
    if (d >= R) {
        mask[out_i] = T(-sk);
        return;
    }
    const float rb = float(rel_tbl[(size_t(batch * QL + q_idx) * HQ + head) * R + d]);
    mask[out_i] = T(rb - sk);
"""

_build_rel_mask_fast_kernel = mx.fast.metal_kernel(
    name="inkling2_build_rel_mask_fast",
    input_names=["rel_tbl", "sinks", "key_start", "sizes"],
    output_names=["mask"],
    source=_BUILD_REL_MASK_FAST_SRC,
)


def relative_attention_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    r_vec: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    key_start: mx.array,
    rel_proj: mx.array | None = None,
) -> mx.array:
    """M5 NAX SDPA with exact sink-shift identity (zero KV concat), NAX rel GEMM, and SWA q_blk=256 tiling."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    R = rel_proj_t.shape[0]
    ks = mx.contiguous(key_start.astype(mx.int32))

    if window > 0 and S > L + window - 1:
        k_off = S - L - window + 1
        k_use = k[:, :, k_off:, :]
        v_use = v[:, :, k_off:, :]
        s_use = S - k_off
        ks_use = mx.maximum(ks - k_off, 0)
    else:
        k_use, v_use, s_use, ks_use = k, v, S, ks

    if s_use > 32768:
        return relative_attention_fused_rel(
            q, k_use, v_use, r_vec, rel_proj_t, sinks, scale=scale, window=window, key_start=ks_use
        )

    rp = rel_proj if rel_proj is not None else rel_proj_t.T
    rel_tbl = (r_vec.reshape(B * L * Hq, r_vec.shape[-1]) @ rp).reshape(B, L, Hq, R)
    sinks_f32 = mx.contiguous(sinks.astype(mx.float32))
    zero_sinks = mx.zeros((Hq,), dtype=q.dtype)

    if window > 0 and L > 256:
        q_blk = 256
        outs = []
        diag0 = s_use - L
        for q0 in range(0, L, q_blk):
            q1 = min(L, q0 + q_blk)
            ql = q1 - q0
            k_lo = max(0, diag0 + q0 - window + 1)
            k_hi = diag0 + q1
            s_tile = k_hi - k_lo
            ks_tile = mx.maximum(ks_use - k_lo, 0)
            mask = _build_rel_mask_fast_kernel(
                inputs=[
                    mx.contiguous(rel_tbl[:, q0:q1]),
                    mx.contiguous(sinks_f32[:, q0:q1]),
                    ks_tile,
                    mx.array([ql, s_tile, diag0 + q0 - k_lo], dtype=mx.int32),
                ],
                template=[("T", q.dtype), ("HQ", Hq), ("R", R), ("WINDOW", window)],
                grid=(s_tile, ql, B * Hq),
                threadgroup=(min(256, s_tile), 1, 1),
                output_shapes=[(B, Hq, ql, s_tile)],
                output_dtypes=[q.dtype],
            )[0]
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, q0:q1, :],
                    k_use[:, :, k_lo:k_hi, :],
                    v_use[:, :, k_lo:k_hi, :],
                    scale=scale,
                    mask=mask,
                    sinks=zero_sinks,
                ).transpose(0, 2, 1, 3)
            )
        return mx.concatenate(outs, axis=1)

    max_elems = 128 * 1024 * 1024
    q_blk = max(64, min(L, max_elems // max(1, B * Hq * s_use)))
    if q_blk >= L:
        mask = _build_rel_mask_fast_kernel(
            inputs=[
                rel_tbl,
                sinks_f32,
                ks_use,
                mx.array([L, s_use, s_use - L], dtype=mx.int32),
            ],
            template=[("T", q.dtype), ("HQ", Hq), ("R", R), ("WINDOW", window)],
            grid=(s_use, L, B * Hq),
            threadgroup=(min(256, s_use), 1, 1),
            output_shapes=[(B, Hq, L, s_use)],
            output_dtypes=[q.dtype],
        )[0]
        return mx.fast.scaled_dot_product_attention(
            q, k_use, v_use, scale=scale, mask=mask, sinks=zero_sinks
        ).transpose(0, 2, 1, 3)

    outs = []
    for q0 in range(0, L, q_blk):
        q1 = min(L, q0 + q_blk)
        ql = q1 - q0
        k_hi = s_use - L + q1
        mask = _build_rel_mask_fast_kernel(
            inputs=[
                mx.contiguous(rel_tbl[:, q0:q1]),
                mx.contiguous(sinks_f32[:, q0:q1]),
                ks_use,
                mx.array([ql, k_hi, s_use - L + q0], dtype=mx.int32),
            ],
            template=[("T", q.dtype), ("HQ", Hq), ("R", R), ("WINDOW", window)],
            grid=(k_hi, ql, B * Hq),
            threadgroup=(min(256, k_hi), 1, 1),
            output_shapes=[(B, Hq, ql, k_hi)],
            output_dtypes=[q.dtype],
        )[0]
        outs.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, q0:q1, :],
                k_use[:, :, :k_hi, :],
                v_use[:, :, :k_hi, :],
                scale=scale,
                mask=mask,
                sinks=zero_sinks,
            ).transpose(0, 2, 1, 3)
        )
    return mx.concatenate(outs, axis=1)
