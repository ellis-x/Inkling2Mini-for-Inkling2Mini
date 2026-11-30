"""Native NAX flash attention wrapper for Inkling-2-Mini.

Vendored from inkling-mlx (MIT, see LICENSE/PROVENANCE.md in this directory),
commit e9c9113bb6478047a703ea5ca6f75523a3fee5ed. The wrapper loads the
compiled `libinkling_flash_attn.dylib` (see native/flash_attn_nax.mm).

The dylib is a build artifact, never committed. It is looked up in:
  1. engine/build/libinkling_flash_attn.dylib (the workspace build dir)
  2. native/libinkling_flash_attn.dylib (in-tree build)
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import mlx.core as mx
import numpy as np

class _FlashAttnDesc(ctypes.Structure):
    _fields_ = [
        ("B", ctypes.c_int32),
        ("HQ", ctypes.c_int32),
        ("HKV", ctypes.c_int32),
        ("L", ctypes.c_int32),
        ("S", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("R", ctypes.c_int32),
        ("window", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("q_s0", ctypes.c_int64),
        ("q_s1", ctypes.c_int64),
        ("q_s2", ctypes.c_int64),
        ("k_s0", ctypes.c_int64),
        ("k_s1", ctypes.c_int64),
        ("k_s2", ctypes.c_int64),
        ("v_s0", ctypes.c_int64),
        ("v_s1", ctypes.c_int64),
        ("v_s2", ctypes.c_int64),
        ("sinks_is_bf16", ctypes.c_int32),
        ("has_gate", ctypes.c_int32),
        ("gate_off", ctypes.c_int32),
        ("gate_stride", ctypes.c_int32),
        ("variant", ctypes.c_int32),
    ]


_FLASH_ATTN_LIB = None
_FLASH_ATTN_TRIED = False


def _get_flash_attn_lib():
    global _FLASH_ATTN_LIB, _FLASH_ATTN_TRIED
    if not _FLASH_ATTN_TRIED:
        _FLASH_ATTN_TRIED = True
        here = Path(__file__).resolve().parent
        candidates = [
            here.parent.parent / "build" / "libinkling_flash_attn.dylib",
            here / "native" / "libinkling_flash_attn.dylib",
        ]
        lib_path = next((p for p in candidates if p.is_file()), None)
        if lib_path is not None:
            try:
                lib = ctypes.CDLL(str(lib_path))
                lib.inkling_flash_attn_init.restype = ctypes.c_int
                lib.inkling_flash_attn_nax.argtypes = [
                    ctypes.POINTER(_FlashAttnDesc),
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.inkling_flash_attn_nax.restype = ctypes.c_int
                if lib.inkling_flash_attn_init() == 0:
                    _FLASH_ATTN_LIB = lib
            except Exception:
                _FLASH_ATTN_LIB = None
    return _FLASH_ATTN_LIB


def _np_ptr_span_strides(arr: mx.array):
    view = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    nv = np.asarray(view)
    item = nv.itemsize
    strides = tuple(s // item for s in nv.strides)
    if nv.size == 0:
        span = 0
    else:
        span = sum((d - 1) * s for d, s in zip(nv.shape, nv.strides) if d > 0) + item
    return nv, int(nv.ctypes.data), int(span), strides


_FLASH_ATTN_OUT_SCRATCH: dict[tuple[int, int, int, int], tuple[mx.array, np.ndarray, int, int]] = {}


def _get_flash_attn_out(B: int, L: int, HQ: int, D: int):
    key = (B, L, HQ, D)
    entry = _FLASH_ATTN_OUT_SCRATCH.get(key)
    if entry is None:
        if len(_FLASH_ATTN_OUT_SCRATCH) >= 4:
            _FLASH_ATTN_OUT_SCRATCH.clear()
        out = mx.zeros((B, L, HQ, D), dtype=mx.bfloat16)
        mx.eval(out)
        vo, op, on, _ = _np_ptr_span_strides(out)
        entry = (out, vo, op, on)
        _FLASH_ATTN_OUT_SCRATCH[key] = entry
    return entry


def relative_attention_nax_native(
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
    gate_proj: mx.array | None = None,
    gate_off: int = 0,
    gate_stride: int = 0,
) -> mx.array | None:
    """Zero-mask Metal 4.0 NAX FlashAttention with fused NAX Toeplitz rel bias, sinks & optional gate."""
    lib = _get_flash_attn_lib()
    if lib is None or q.dtype != mx.bfloat16 or q.shape[-1] != 128 or r_vec.shape[-1] != 16:
        return None
    B, HQ, L, D = q.shape
    HKV, S = k.shape[1], k.shape[2]
    R = rel_proj_t.shape[0]
    ks = mx.contiguous(key_start.astype(mx.int32))
    if window > 0 and S > L + window - 1:
        k_off = S - L - window + 1
        k_use = k[:, :, k_off:, :]
        v_use = v[:, :, k_off:, :]
        s_use = S - k_off
        ks = mx.maximum(ks - k_off, 0)
    else:
        k_use, v_use, s_use = k, v, S

    r_c = mx.contiguous(r_vec)
    sinks_c = mx.contiguous(sinks)
    to_eval = [q, k_use, v_use, r_c, rel_proj_t, sinks_c, ks]
    if gate_proj is not None:
        to_eval.append(gate_proj)
    mx.eval(*to_eval)
    out, vo, op, on = _get_flash_attn_out(B, L, HQ, D)

    vq, qp, qn, qs = _np_ptr_span_strides(q)
    vk, kp, kn, kst = _np_ptr_span_strides(k_use)
    vv, vp, vn, vst = _np_ptr_span_strides(v_use)
    vr, rp, rn, _ = _np_ptr_span_strides(r_c)
    vpt, ptp, ptn, _ = _np_ptr_span_strides(rel_proj_t)
    vsk, skp, skn, _ = _np_ptr_span_strides(sinks_c)
    vks, ksp, ksn, _ = _np_ptr_span_strides(ks)
    if gate_proj is not None:
        vg, gp, gn, _ = _np_ptr_span_strides(gate_proj)
    else:
        vg, gp, gn = None, 0, 0

    desc = _FlashAttnDesc(
        B=B, HQ=HQ, HKV=HKV, L=L, S=s_use, D=D, R=R, window=window, scale=float(scale),
        q_s0=qs[0], q_s1=qs[1], q_s2=qs[2],
        k_s0=kst[0], k_s1=kst[1], k_s2=kst[2],
        v_s0=vst[0], v_s1=vst[1], v_s2=vst[2],
        sinks_is_bf16=1 if sinks_c.dtype == mx.bfloat16 else 0,
        has_gate=1 if gate_proj is not None else 0,
        gate_off=gate_off,
        gate_stride=gate_stride,
        variant=0,
    )
    rc = lib.inkling_flash_attn_nax(
        ctypes.byref(desc),
        qp, qn, kp, kn, vp, vn, rp, rn, ptp, ptn, skp, skn, ksp, ksn, gp, gn, op, on, None,
    )
    _ = (vq, vk, vv, vr, vpt, vsk, vks, vo, vg)
    if rc != 0:
        return None
    return out
