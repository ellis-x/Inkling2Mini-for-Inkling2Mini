#!/Users/Shared/inkling2/py/bin/python
"""Unit test: real vendored ShortConvolution (vanilla) vs fused short_conv;
   real vanilla ops vs prepare_attention_heads."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as L
from mlx_lm.models.inkling2.kernels import short_conv, prepare_attention_heads

print("== conv ==")
for (Lbl, C) in [(1, 1024), (1, 2304), (4, 1024), (8, 2304), (1024, 2304)]:
    # real vendored ShortConvolution module
    mod = L.ShortConvolution(C, 4)
    weight = mx.random.normal((C, 4, 1), scale=0.4, dtype=mx.bfloat16)
    mod.conv1d.weight = weight
    x = mx.random.normal((1, Lbl, C), scale=1.0, dtype=mx.bfloat16)
    state = mx.random.normal((1, 3, C), scale=1.0, dtype=mx.bfloat16)
    ref_out, ref_win = L.ShortConvolution.__call__(mod, x, state, None)
    # disable fused path (canary): reach the exact vanilla branch by forcing
    # conv_mask sentinel that is not None -> no, we need real vanilla semantics.
    # Instead: emulate vanilla with a fake kernel that returns None via wrong dtype
    # Simpler: bypass the fused gate by monkeypatching its 0-size mask flag.
    import mlx_lm.models.inkling2.kernels as K
    orig_sc = K.short_conv
    K.short_conv = lambda *a, **kw: None
    try:
        ref_out, ref_win = L.ShortConvolution.__call__(mod, x, state, None)
    finally:
        K.short_conv = orig_sc
    fused = short_conv(state, weight, x)
    out, win = fused[0], fused[1]
    print(f"  L={Lbl} C={C}: out maxdiff {mx.max(mx.abs(out.astype(mx.float32)-ref_out.astype(mx.float32))).item():.3e}  win maxdiff {mx.max(mx.abs(win.astype(mx.float32)-ref_win.astype(mx.float32))).item():.3e}")

print("== heads ==")
H = 24; D = 128; HD = 16
q_scale = mx.ones((H, D), dtype=mx.bfloat16)
r_scale = mx.ones((H, HD), dtype=mx.bfloat16)
q = mx.random.normal((1, 1, H, D), scale=1.0, dtype=mx.bfloat16)
k = mx.random.normal((1, 1, H, D), scale=1.0, dtype=mx.bfloat16)
v = mx.random.normal((1, 1, H, D), scale=1.0, dtype=mx.bfloat16)
r = mx.random.normal((1, 1, H, HD), scale=1.0, dtype=mx.bfloat16)
q_clip = L.ScaledL2Clip(H, D, 22.627416997969522)
k_clip = L.L2Clip(22.627416997969522)
r_clip = L.ScaledL2Clip(H, HD, 8.0)
eps = 1e-6
q_ref = q_clip(q); k_ref = k_clip(k)
v_ref = L.unweighted_rms_norm(v.astype(mx.float32), eps).astype(v.dtype)
r_ref = r_clip(r)
fused = prepare_attention_heads(q, k, v, r, q_scale, r_scale, 22.627416997969522, 8.0, eps)
qo, ko, vo, ro = fused
for name, ref, fx in [("q", q_ref, qo), ("k", k_ref, ko), ("v", v_ref, vo), ("r", r_ref, ro)]:
    d = mx.max(mx.abs(ref.astype(mx.float32) - fx.astype(mx.float32))).item()
    print(f"  {name}: maxdiff {d:.3e}")
