#!/Users/Shared/inkling2/py/bin/python
"""Check the custom NVFP4 gather mat-vec against mx.gather_qmm (both layouts)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import mlx.core as mx
from mlx_lm.models.inkling2.nvfp4_kernel import nvfp4_gather_matvec

for (input_features, out_rows, per_expert) in [
    (2304, 2304, False),
    (1152, 2304, True),
]:
    E = 128
    K = input_features
    NCHUNK = K // 8
    NGRP = K // 16
    weight = mx.random.randint(0, 0xffffffff, shape=(E, out_rows, NCHUNK), dtype=mx.uint32)
    scales_i = mx.random.randint(0, 127, shape=(E, out_rows, NGRP), dtype=mx.uint8)
    global_scale = mx.random.uniform(0.001, 0.01, shape=(E,))
    # correct scale range for nvfp4: fp8 e4m3-ish; use bytes 0..126
    x = mx.random.normal((1, 1, 8 if per_expert else 1, 1, K), dtype=mx.bfloat16)
    indices = mx.array([[[1, 2, 3, 4, 5, 6, 7, 8]]], dtype=mx.uint32)

    # reference via mx.gather_qmm
    ref = mx.gather_qmm(
        x, weight, scales_i, None,
        rhs_indices=indices,
        transpose=True,
        group_size=16, bits=4, mode="nvfp4",
        global_scale=global_scale,
        sorted_indices=False,
    )
    assert ref.shape == (1, 1, 8, 1, out_rows), ref.shape

    # custom
    x_flat = x.reshape(-1)
    idx_flat = indices.reshape(-1)
    out = nvfp4_gather_matvec(x_flat, weight, scales_i, global_scale, idx_flat, per_expert_x=per_expert)
    assert out.shape == (8, out_rows), out.shape
    ref_flat = ref.reshape(8, out_rows)
    diff = mx.max(mx.abs(out.astype(mx.float32) - ref_flat.astype(mx.float32))).item()
    max_abs = mx.max(mx.abs(ref_flat.astype(mx.float32))).item()
    rel = diff / max(max_abs, 1e-6)
    print(f"K={K} per_expert={per_expert}: max abs diff {diff:.6e} (ref max {max_abs:.4e}, rel {rel:.3e})")

    # timing: custom vs reference
    def time_op(fn, n=100):
        for _ in range(10):
            r = fn()
        mx.eval(r)
        t = time.perf_counter()
        for _ in range(n):
            r = fn()
            mx.eval(r)
        return (time.perf_counter() - t) / n * 1000

    t_ref = time_op(lambda: mx.gather_qmm(x, weight, scales_i, None, rhs_indices=indices, transpose=True, group_size=16, bits=4, mode="nvfp4", global_scale=global_scale, sorted_indices=False))
    t_custom = time_op(lambda: nvfp4_gather_matvec(x_flat, weight, scales_i, global_scale, idx_flat, per_expert_x=per_expert))
    print(f"  ref {t_ref:.3f} ms   custom {t_custom:.3f} ms   speedup {t_ref/t_custom:.2f}x")
