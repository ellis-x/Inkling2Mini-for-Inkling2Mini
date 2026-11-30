#!/Users/Shared/inkling2/py/bin/python
"""Time each piece of the decode step in isolation (compiled, real weights).

Pieces: sliding-attention visit, global-attention visit, NVFP4 MoE visit,
MXFP8 MoE visit, router, message gates (a loop-core visit), lm_head+argmax.
Each piece is compiled with the real model weights and a realistic state
(built from a real prefill through FlatSession) and timed over iterations
after warmup.

Output: JSON lines with the piece name, measured ms, weights-read bytes,
and the ms implied by the memory-bandwidth floor (~537 GB/s).
"""
import json, time, sys
from pathlib import Path

sys.path.insert(0, "engine/vendor")
sys.path.insert(0, "engine")

import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.cache import CacheList
from mlx_lm.models.inkling2.layers import (
    SlidingDecoderLayer, FullDecoderLayer,
)
import faststep
from faststep import FlatSession, _default_capacity, _RingKVShim, _GlobalKVShim, _FlatConvShim

MODEL = Path("/Users/Shared/inkling2/model-stage")

def layer_id_for_visit(i, starts, n_passes):
    """Map a layer_visits index to the physical layer id (matches model.py)."""
    n_core = 12
    if i < starts:
        return i
    if i < starts + n_core * n_passes:
        return starts + (i - starts) % n_core
    return 18 + (i - starts - n_core * n_passes)


def weights_bytes(layer, name):
    """Bytes of weights read by one piece pass (bf16 unless noted)."""
    attn = layer.self_attn
    total = 0
    for n in ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "o_proj", "sink_proj"):
        lin = getattr(attn, n, None)
        if lin is not None and hasattr(lin, "weight") and isinstance(lin.weight, mx.array):
            total += lin.weight.nbytes
    return total


def mlp_bytes(layer):
    total = 0
    for name in ("gate_up_proj", "down_proj"):
        lin = getattr(layer.mlp.experts, name)
        for attr in ("weight",):
            w = getattr(lin, attr, None)
            if w is not None and isinstance(w, mx.array):
                total += w.nbytes
    # quantization: weight is an array of q-values; add scales
    return total


def main():
    model, _ = load_model(MODEL)
    model.eval()
    text_model = model.model.language_model
    args = text_model.args
    visits = text_model.layer_visits
    starts = args.loop_core.start
    n_passes = args.loop_config["num_passes"]

    # Real prefill with a full sliding ring (prompt >= window).
    prompt = list(range(500, 1725))
    cache = model.make_cache()
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    hidden = text_model(tokens, cache=cache)
    mx.eval(hidden)
    last = hidden[:, -1:, :]

    capacity = _default_capacity(len(prompt), 16)
    session = FlatSession(model, cache, capacity=capacity, window=1024)
    kv_flat, conv_flat = session.kv_flat, session.conv_flat
    off_flat, idx_flat = session.off_flat, session.idx_flat
    sliding_idx = session.sliding_idx
    sliding_set = set(sliding_idx)
    n_visits = len(visits)

    # Ring-full distance for the sliding fused mask-free path. A fixed
    # plausible array is enough for timing (every slot is visible).
    win = 1024
    distance = mx.arange(win) * 0

    def shim_for(i):
        layer = visits[i]
        off = off_flat[i]
        if i in sliding_set:
            j = sliding_idx.index(i)
            shim = _RingKVShim(win, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim,
                                kv_flat[2 * i], kv_flat[2 * i + 1], off, idx_flat[j])
            shim._flat_kv = True
            shim._shared_distance = distance
            shim._ring_full = True
        else:
            shim = _GlobalKVShim(capacity, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim,
                                  kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
            shim._flat_kv = True
            shim._flat_layout = True
        conv = _FlatConvShim([conv_flat[4 * i + k] for k in range(4)])
        return shim, conv

    def run_timed(label, fn, iters=60, warmup=15):
        for _ in range(warmup):
            out = fn()
        mx.eval(out)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        mx.eval(out)
        dt = (time.perf_counter() - t0) / iters
        print(f"  {label:<30} {dt*1000:8.3f} ms", flush=True)
        return dt

    h = last[:, -1:, :].astype(mx.bfloat16)

    # --- attention visits ---
    sliding_visit = 0   # layer 0, sliding
    global_visit = 47   # layer 23, full attention

    for label, v in (("sliding-attention visit", sliding_visit),
                     ("global-attention visit", global_visit)):
        layer = visits[v]
        shim, conv = shim_for(v)
        cache_list = CacheList(shim, conv)

        def attn_piece():
            return layer.self_attn(h, h, h, cache=cache_list, conv_states=list(conv.cache), conv_mask=None)

        run_timed(label, mx.compile(attn_piece))

    # --- MoE visits ---
    nv_visit = 0    # layer 0, NVFP4
    mx_visit = 44   # layer 20, MXFP8

    for label, v in (("NVFP4 MoE (layer<=19)", nv_visit), ("MXFP8 MoE (layer>=20)", mx_visit)):
        layer = visits[v]
        mlp_bytes_total = 0
        for n in ("gate_up_proj", "down_proj"):
            lin = getattr(layer.mlp.experts, n)
            w = getattr(lin, "weight", None)
            if w is not None and isinstance(w, mx.array):
                mlp_bytes_total += w.nbytes
        # NVFP4/MXFP8 experts: weight is (num_experts, rows, cols) 2 bytes per row-tick? not exactly; keep raw note.
        def mlp_piece():
            return layer.mlp(h)

        run_timed(label, mx.compile(mlp_piece))

    # --- router ---
    layer = visits[0]
    def router_piece():
        return layer.mlp.gate(h)
    run_timed("router", mx.compile(router_piece))

    # --- lm_head + argmax ---
    text = args
    def tail_piece():
        logits = model.lm_head(h)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / text.final_logit_softcapping) * text.final_logit_softcapping
        logits = logits[..., : text.unpadded_vocab_size]
        return mx.argmax(logits[0, -1], axis=-1)
    run_timed("lm_head+argmax tail", mx.compile(tail_piece))

    # --- message gates (core visit) ---
    # Time one fused gate; the core visits run 4 gates each over
    # 12 loop-core layers x 2 non-first passes = 96 gates per step.
    from mlx_lm.models.inkling2.layers import _message_gate_fused
    core_visit = 7  # layer 7 -> in loop_core
    layer = visits[core_visit]
    messages = mx.zeros((1, 1, 2304), dtype=mx.bfloat16)
    gate_layer = layer.q_message_gate

    def gates_piece():
        return _message_gate_fused(
            h, messages,
            gate_layer.down_proj.weight,
            gate_layer.forget_gate_proj.weight,
            gate_layer.message_gate_proj.weight,
        )
    run_timed("message-gate (one)", mx.compile(gates_piece))


if __name__ == "__main__":
    main()
