#!/Users/Shared/inkling2/py/bin/python
"""Time isolated decode-step pieces with real shapes/inputs, to find where the ~21 ms goes.

Usage: dev/gpu_lock.py -- python dev/time_pieces.py
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"

def load():
    model, _ = load_model(Path(MODEL))
    model.eval()
    return model

def timeit(fn, n=20, warmup=5):
    for _ in range(warmup):
        fn()
    mx.eval(mx.zeros([1]))
    t = time.perf_counter()
    for _ in range(n):
        fn()
        mx.eval(mx.zeros([1]))
    return (time.perf_counter() - t) / n

def main():
    model = load()
    tm = model.model.language_model
    args = tm.args
    hidden = args.hidden_size  # 2304
    heads = args.num_attention_heads  # 24
    kv_heads = args.num_key_value_heads  # 8
    dim = args.head_dim  # 128
    vocab = args.unpadded_vocab_size
    softcap = args.final_logit_softcapping

    sliding_layer = tm.layers[0]
    full_layer = tm.layers[5]
    loop_layer = tm.layers[7]  # loop core sliding with messages

    print("== shapes ==")
    print("hidden", hidden, "heads", heads, "kv_heads", kv_heads, "dim", dim)
    print("vocab (unpadded)", vocab, "softcap", softcap)

    # real data shapes
    hid = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)

    # ---- one sliding attention block (no conv, no message gate) ----
    a = sliding_layer.self_attn
    qh = a.q_proj(hid)  # (1,1,3072)
    k_h = a.k_proj(hid)
    v_h = a.v_proj(hid)
    r_h = a.r_proj(hid)
    gate_h = a.gate_proj(hid)
    sink_h = a.sink_proj(hid)

    def sliding_attn_block():
        q = a.q_proj(hid)
        k = a.k_proj(hid)
        v = a.v_proj(hid)
        r = a.r_proj(hid)
        g = a.gate_proj(hid)
        s = a.sink_proj(hid)
        out = a._attend(hid, q, k, v, r, None, tau=None)
        return out

    t_sliding_attn = timeit(sliding_attn_block)
    print(f"sliding attn block (proj+heads+sdpa+o_proj): {t_sliding_attn*1000:.2f} ms")

    # ---- MoE visit: router + 8-expert gate_up/act/down + combine ----
    from mlx_lm.layers.moe import SwitchLinear
    mlp = sliding_layer.mlp

    def moe_visit():
        sel, w = mlp.gate(hid)
        out = mlp.experts(hid, sel)
        out = out.astype(mx.float32) * w[..., None]
        return out.sum(axis=-2)

    t_moe = timeit(moe_visit)
    print(f"MoE visit (router + 8 experts + combine): {t_moe*1000:.2f} ms")

    # router alone
    def router_only():
        sel, w = mlp.gate(hid)
        return sel

    t_router = timeit(router_only)
    print(f"  router alone: {t_router*1000:.2f} ms")

    # experts alone (with fixed selection)
    sel, w = mlp.gate(hid)

    def experts_only():
        out = mlp.experts(hid, sel)
        return out

    t_experts = timeit(experts_only)
    print(f"  experts alone (gather_qmm): {t_experts*1000:.2f} ms")

    # ---- message gate (loop layer) ----
    mlp_messages = loop_layer
    def message_gate_visit():
        # message gate: 2*dims -> rank -> 2*dims
        return sum(
            loop_layer.q_message_gate(hid) for _ in [0]
        ) if False else loop_layer.q_message_gate(hid, mx.random.normal((1, 1, hidden)).astype(mx.bfloat16))

    # message gate uses 2x hidden -> rank(64) -> 2x dims; time it
    def message_gate_real():
        msg = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
        return loop_layer.q_message_gate(hid, msg)

    t_msg = timeit(message_gate_real)
    print(f"message gate: {t_msg*1000:.2f} ms")

    # ---- lm_head + softcap + argmax ----
    def lm_head_tail():
        logits = model.lm_head(hid)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :vocab]
        return mx.argmax(logits[0, -1], axis=-1)

    t_tail = timeit(lm_head_tail)
    print(f"lm_head+softcap+argmax tail: {t_tail*1000:.2f} ms")

    # embed
    def embed_norm():
        t = mx.array([100], dtype=mx.int32)
        h = tm.embed_tokens(t)
        h = tm.embed_norm(h)
        return h

    t_embed = timeit(embed_norm)
    print(f"embed+norm (single row): {t_embed*1000:.2f} ms")

    # ---- final norm + block attention residual tail ----
    def final_norm():
        h = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
        normed = mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6)
        return tm.norm(mx.random.normal((1, 1, hidden)).astype(mx.bfloat16))

    # totals
    print()
    print("== sum estimate ==")
    print(f"40 sliding visits x attn {t_sliding_attn*1000:.2f} = {40*t_sliding_attn*1000:.1f} ms")
    print(f"8 global visits x attn {t_sliding_attn*1000:.2f} = {8*t_sliding_attn*1000:.1f} ms")
    print(f"48 visits x MoE {t_moe*1000:.2f} = {48*t_moe*1000:.1f} ms")
    print(f"48 visits x router-ish included above; message gates: looped visits 36 x {t_msg*1000:.2f} = {36*t_msg*1000:.1f} ms")
    print(f"lm_head tail: {t_tail*1000:.2f} ms")

if __name__ == "__main__":
    main()
