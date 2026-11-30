#!/Users/Shared/inkling2/py/bin/python
"""Compute the per-step byte floor for the decode step."""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"

def bytes_of(arr):
    import mlx.core as mx
    return arr.nbytes

def main():
    model, _ = load_model(Path(MODEL))
    model.eval()
    tm = model.model.language_model
    visits = tm.layer_visits
    print("visits:", len(visits))

    from mlx_lm.models.inkling2.layers import SlidingDecoderLayer
    from mlx_lm.models.inkling2.model import TextModel

    sliding_count = sum(1 for l in visits if isinstance(l, SlidingDecoderLayer))
    global_count = len(visits) - sliding_count
    print("sliding visits:", sliding_count, "global visits:", global_count)

    # per-visit attention weights (bf16), sliding
    l0 = visits[0]
    a = l0.self_attn
    proj_bytes = {}
    for name in ["q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj", "o_proj"]:
        w = getattr(a, name).weight
        proj_bytes[name] = w.nbytes
        print(f"  {name}: {w.shape} {w.nbytes/1e6:.2f} MB")
    attn_bytes = sum(proj_bytes.values())
    print("  attention subtotal: %.2f MB" % (attn_bytes / 1e6))

    # dynamic-conv layers (full) extra: weight_proj (2304->96) x2
    layer_full = next(l for l in visits if not isinstance(l, SlidingDecoderLayer))
    a = layer_full.self_attn
    dconv_extra = (a.k_sconv.weight_proj.weight.nbytes + a.v_sconv.weight_proj.weight.nbytes)
    print("  full extra (2 dyn conv weight_proj): %.2f MB" % (dconv_extra / 1e6))

    # MoE bytes per visit (NVFP4 layers 0-19)
    def moe_bytes(mlp_experts, n_experts_used=8):
        gate_up_w = mlp_experts.gate_up_proj.weight.nbytes // 128  # per expert
        gate_up_s = mlp_experts.gate_up_proj.scales.nbytes // 128
        down_w = mlp_experts.down_proj.weight.nbytes // 128
        down_s = mlp_experts.down_proj.scales.nbytes // 128
        per = gate_up_w + gate_up_s + down_w + down_s
        return per * n_experts_used, per

    # NVFP4 layer (0)
    mlp_nv = tm.layers[0].mlp.experts
    nv_step, nv_one = moe_bytes(mlp_nv)
    print("NVFP4 MoE per visit: %.2f MB (per expert %.2f MB)" % (nv_step/1e6, nv_one/1e6))

    # MXFP8 layer (20)
    mlp_mx = tm.layers[20].mlp.experts
    mx_step, mx_one = moe_bytes(mlp_mx)
    print("MXFP8 MoE per visit: %.2f MB (per expert %.2f MB)" % (mx_step/1e6, mx_one/1e6))

    # router
    router_w = tm.layers[0].mlp.gate.weight.nbytes
    print("router weight: %.2f MB" % (router_w / 1e6))

    # KV cache per sliding visit (full ring of 1024) & per global visit (~2368 slots)
    win = 1024
    heads, dim = 8, 128
    kv_bytes_sliding = win * heads * dim * 2 * 2  # k+v, bf16
    print("sliding KV read/visit: %.2f MB" % (kv_bytes_sliding / 1e6))

    # lm_head
    lm_head_w = model.lm_head.weight.nbytes
    print("lm_head weight: %.2f MB (full), unpadded slice: %.2f MB" % (
        lm_head_w / 1e6,
        model.lm_head.weight[:model.args.text.unpadded_vocab_size].nbytes / 1e6))

    # global KV at 2368 slots
    cap = 2368
    kv_bytes_global = cap * heads * dim * 2 * 2
    print("global KV read/visit (at cap): %.2f MB" % (kv_bytes_global / 1e6))

    # count quant types per visit
    from mlx_lm.models.inkling2.layers import SlidingDecoderLayer
    nvfp4_visits = 0; mxfp8_visits = 0
    sliding_nv = 0; sliding_mx = 0
    global_nv = 0; global_mx = 0
    # layer index for each visit
    core_start, core_stop, passes = 6, 18, 3
    for i, l in enumerate(visits):
        if i < core_start:
            idx = i
        elif i < core_start + (core_stop - core_start) * passes:
            idx = core_start + (i - core_start) % (core_stop - core_start)
        else:
            idx = i - (core_stop * passes - core_stop + core_start) + core_start  # bogus; fix below
        # simpler: visit i corresponds to which physical layer?
        is_sliding = isinstance(l, SlidingDecoderLayer)
        # infer physical layer index by position
        if i < core_start:
            phys = i
        elif i < core_start + (core_stop - core_start) * passes:
            phys = core_start + (i - core_start) % (core_stop - core_start)
        else:
            phys = core_stop + (i - (core_start + (core_stop - core_start) * passes))
        is_mx = phys >= 20
        if is_sliding:
            sliding_mx += 1 if is_mx else 0
            sliding_nv += 0 if is_mx else 1
        else:
            global_mx += 1 if is_mx else 0
            global_nv += 0 if is_mx else 1

    print()
    print(f"sliding NVFP4 visits: {sliding_nv}, sliding MXFP8 visits: {sliding_mx}")
    print(f"global  NVFP4 visits: {global_nv}, global  MXFP8 visits: {global_mx}")

    sliding_attn = 53.8e6
    full_attn = 54.7e6
    sliding_kv = kv_bytes_sliding
    global_kv = kv_bytes_global

    attn_attn = (sliding_nv + sliding_mx) * sliding_attn + (global_nv + global_mx) * full_attn
    moe_bytes_total = sliding_nv * nv_step + sliding_mx * mx_step + global_nv * nv_step + global_mx * mx_step
    kv_total = (sliding_nv + sliding_mx) * sliding_kv + (global_nv + global_mx) * global_kv
    router_total = len(visits) * router_w

    total = attn_attn + moe_bytes_total + kv_total + router_total + lm_head_w

    print()
    print("=== PER-STEP BYTE FLOOR ===")
    print(f"attention projections: {attn_attn/1e9:.2f} GB")
    print(f"MoE experts:           {moe_bytes_total/1e9:.2f} GB")
    print(f"routers:               {router_total/1e9:.3f} GB")
    print(f"KV cache reads:        {kv_total/1e9:.2f} GB")
    print(f"lm_head (full):        {lm_head_w/1e9:.2f} GB")
    print(f"TOTAL:                 {total/1e9:.2f} GB")
    for bw in (500e9, 537e9, 600e9):
        print(f"  at {bw/1e9:.0f} GB/s -> {total/bw*1000:.1f} ms/step")

if __name__ == "__main__":
    main()
