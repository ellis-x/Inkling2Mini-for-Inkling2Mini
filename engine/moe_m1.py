"""Vendored `moe_m1_experts` (inkling-mlx) integration for the L=1 decode step.

Wired behind env vars so a failure can be traced:
  ENGINE_MOE_M1=<0|1>      master switch (default OFF — opt-in; s031 gate: the
                          kernel did not clear the >=5% TPS bar at the engine
                          level under this machine's load, see NOTES.md s031)
  ENGINE_MOE_M1_NVFP4      enable the NVFP4 (layers 0-19 / visits 0-43) sub-switch
  ENGINE_MOE_M1_MXFP8      enable the MXFP8 (layers 20-23 / visits 44-47) sub-switch

Only the compiled flat decode step (L=1) is affected: the patch is applied
before the FlatSession is constructed (the prefill has already run) and
restored as soon as the flat-session loop exits, so the plain/prefill and
logprob paths always run on the unpatched model.
"""
import os
from functools import partial

import mlx.core as mx
from mlx_lm.models.inkling2.layers import SparseMoeBlock

_orig_sparse_call = None
_patched_count = 0


def _enabled():
    return os.environ.get("ENGINE_MOE_M1", "0") != "0"


def _nvfp4_enabled():
    return os.environ.get("ENGINE_MOE_M1_NVFP4", "1") != "0"


def _mxfp8_enabled():
    return os.environ.get("ENGINE_MOE_M1_MXFP8", "1") != "0"


def _sub_switch_ok(mode):
    if mode == "nvfp4":
        return _nvfp4_enabled()
    if mode == "mxfp8":
        return _mxfp8_enabled()
    return False


class _KernelAdapter:
    """Minimal shim exposing exactly the `moe` attrs moe_m1_experts reads.

    Built per-call from the real SparseMoeBlock; weights are the same
    (identical) packed arrays the uncompiled path uses, so no repacking is
    needed (verified by the s031 repack check).
    """

    def __init__(self, moe):
        experts = moe.experts
        self.w13_proj = experts.gate_up_proj
        self.down_proj = experts.down_proj
        self.top_k = moe.gate.top_k
        self.gate_cap = experts.act_fn.gate_softcap
        self.up_cap = experts.act_fn.up_softcap


def _kernel_call(self, hidden_states):
    # Route identically to the unpatched path (same router kernel).
    import sys
    if not getattr(_kernel_call, "_noted", False):
        _kernel_call._noted = True
        print("moe_m1: kernel path engaged", file=sys.stderr, flush=True)
    selected_experts, routing_weights = self.gate(hidden_states)
    if hidden_states.shape[1] != 1:
        return _orig_sparse_call(self, hidden_states)
    experts = self.experts
    w13 = experts.gate_up_proj
    mode = w13.mode
    if not _sub_switch_ok(mode):
        return _orig_sparse_call(self, hidden_states)
    from inkling_mlx.moe_kernels import moe_m1_experts

    D = hidden_states.shape[-1]
    m = hidden_states.shape[0]
    x = hidden_states.reshape(m, D)
    inds = selected_experts.reshape(m, self.gate.top_k)
    ys = moe_m1_experts(x, inds, _KernelAdapter(self))
    # ys: (m, top_k, D), unweighted. Combine exactly like the unpatched path.
    ys = ys.astype(mx.float32) * routing_weights.reshape(m, self.gate.top_k, 1)
    out = ys.sum(axis=1)
    return out.reshape(hidden_states.shape).astype(hidden_states.dtype)


def patch():
    """Install the kernel-backed SparseMoeBlock.__call__ (L=1 only)."""
    if not _enabled():
        return False
    global _orig_sparse_call, _patched_count
    if _patched_count:
        return True
    _orig_sparse_call = SparseMoeBlock.__call__
    SparseMoeBlock.__call__ = _kernel_call
    _patched_count = 1
    return True


def unpatch():
    global _orig_sparse_call, _patched_count
    if _patched_count:
        SparseMoeBlock.__call__ = _orig_sparse_call
        _orig_sparse_call = None
        _patched_count = 0


def is_patched():
    return _patched_count > 0
