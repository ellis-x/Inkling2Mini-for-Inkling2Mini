#!/Users/Shared/inkling2/py/bin/python
"""Time isolated compiled pieces with real shapes, minimal Python between calls."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"

def timeit(fn, n=30, warmup=10):
    # batch timing: run n iterations back-to-back, eval once at the end
    for _ in range(warmup):
        fn()
    mx.eval(mx.zeros([1]))
    results = []
    t = time.perf_counter()
    for _ in range(n):
        results.append(fn())
    mx.eval(results)
    return (time.perf_counter() - t) / n

def main():
    model = load_model_cached()
    tm = model.model.language_model
    args = tm.args
    hidden = args.hidden_size
    vocab = args.unpadded_vocab_size
    softcap = args.final_logit_softcapping

    sliding_layer = tm.layers[0]
    full_layer = tm.layers[5]

    hid = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)

    # ---- sliding attention visit (proj + heads + sdpa + o_proj), compiled ----
    a = sliding_layer.self_attn
    from mlx_lm.models.inkling2.layers import _heads_kernel_prepare, unweighted_rms_norm
    import mlx_lm.models.inkling2.layers as L

    def sliding_attn_one(hid):
        B, L_, _ = hid.shape
        gate = a.gate_proj(hid)
        sinks = a.sink_proj(hid)
        q = a.q_proj(hid).reshape(B, L_, a.num_heads, -1)
        k = a.k_proj(hid).reshape(B, L_, a.num_key_value_heads, -1)
        v = a.v_proj(hid).reshape(B, L_, a.num_key_value_heads, -1)
        r = a.r_proj(hid).reshape(B, L_, a.num_heads, -1)
        gate = a.gate_proj(hid)
        sinks = a.sink_proj(hid)
        return a._attend(hid, q, k, v, r, None, tau=None)

    # Note: simplified (omits attention itself) — measures projections+heads+o_proj

    t_attn_proj = timeit(mx.compile(lambda: sliding_attn_one(hid)))
    print(f"sliding attn proj+heads+o_proj (compiled): {t_attn_proj*1000:.2f} ms")

    # ---- MoE visit, compiled ----
    mlp = sliding_layer.mlp

    def moe_one(hid):
        sel, w = mlp.gate(hid)
        out = mlp.experts(hid, sel)
        out = out.astype(mx.float32) * w[..., None]
        return out.sum(axis=-2)

    t_moe = timeit(mx.compile(lambda: moe_one(hid)))
    print(f"MoE visit (router+8 experts+combine): {t_moe*1000:.2f} ms")

    # ---- router alone ----
    def router_one(hid):
        sel, w = mlp.gate(hid)
        return sel

    t_router = timeit(mx.compile(lambda: router_one(hid)))
    print(f"  router alone: {t_router*1000:.2f} ms")

    # ---- experts alone ----
    sel_fix, w_fix = mlp.gate(hid)
    def experts_one(hid, sel=sel_fix):
        return mlp.experts(hid, sel)

    t_experts = timeit(mx.compile(lambda: experts_one(hid)))
    print(f"  experts alone (gather_qmm): {t_experts*1000:.2f} ms")

    # ---- message gate (loop layer) ----
    loop_layer = tm.layers[7]
    def msg_gate_one(hid):
        msg = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
        return loop_layer.q_message_gate(hid, msg)

    t_msg = timeit(mx.compile(lambda: msg_gate_one(hid)))
    print(f"message gate: {t_msg*1000:.2f} ms")

    # ---- lm_head + softcap + argmax ----
    def tail_one(hid):
        logits = model.lm_head(hid)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :vocab]
        return mx.argmax(logits[0, -1], axis=-1)

    t_tail = timeit(mx.compile(lambda: tail_one(hid)))
    print(f"lm_head+softcap+argmax tail: {t_tail*1000:.2f} ms")

    # ---- embed + 1 norm + final norm + final_input ----
    def embed_tail():
        t = mx.array([100], dtype=mx.int32)
        h = tm.embed_tokens(t)
        h = tm.embed_norm(h)
        return h

    t_embed = timeit(mx.compile(embed_tail))
    print(f"embed+norm: {t_embed*1000:.2f} ms")

    # ---- one full sliding layer visit (attn + convs + moe + gates) ----
    # This approximates one visit. Time compiled 48-visit? No, too heavy to compile 48 visits x2.
    # Instead: time one SlidingDecoderLayer visit compiled.
    layer0 = sliding_layer
    from mlx_lm.models.inkling2.layers import SlidingDecoderLayer
    def sliding_visit_one():
        return layer0(hid, None, cache=None, conv_mask=None, messages=None)

    t_visit = timeit(mx.compile(sliding_visit_one))
    print(f"FULL sliding layer visit (attention+convs+moe+residual+norm): {t_visit*1000:.2f} ms")

    # ---- full visit skipped (crashes on block_states=None) ----
    t_full = t_visit

    # total estimate
    print()
    print("== estimates ==")
    print(f"40 sliding visits x {t_visit*1000:.2f} ms = {40*t_visit*1000:.1f} ms")
    print(f"8 global visits x {t_full*1000:.2f} ms = {8*t_full*1000:.1f} ms")
    print(f"lm_head tail: {t_tail*1000:.2f} ms")
    print(f"total: {(40*t_visit + 8*t_full + t_tail + t_embed)*1000:.1f} ms")

def load_model_cached():
    global _cached_model
    try:
        return _cached_model
    except NameError:
        pass
    model, _ = load_model(Path(MODEL))
    model.eval()
    _cached_model = model
    return model

if __name__ == "__main__":
    main()
