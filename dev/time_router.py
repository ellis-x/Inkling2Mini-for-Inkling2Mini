#!/Users/Shared/inkling2/py/bin/python
"""Time one router visit's chain in isolation (compiled, real weights).

Chain: hidden (1,1,2304) bf16 -> fp32 cast -> matmul (2304->128) ->
expert_routing fused kernel -> (indices, weights).

Timed over N repeats with mx.eval barriers. Also times the sub-pieces:
matmul only, astype only, routing kernel only (precomputed logits).
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")
N = int(os.environ.get("N", "200"))

model, _ = load_model(Path(MODEL))
model.eval()
text_model = model.model.language_model
visits = text_model.layer_visits

p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]
cache = model.make_cache()
hidden = text_model(tokens, cache=cache)
mx.eval(hidden)
h = hidden[:, -1:, :].astype(mx.bfloat16)

# --- router at a core visit (layer 7 -> in loop_core) and a prelude visit ---
for visit in (0, 7):
    layer = visits[visit]
    gate = layer.mlp.gate

    def chain():
        logits = h.astype(mx.float32) @ gate.weight.T
        return gate(h)

    def try_sub():
        # sub-pieces: matmul only on precomputed fp32 hidden
        logits = h.astype(mx.float32) @ gate.weight.T
        return logits

    def astype_only():
        return h.astype(mx.float32)

    from mlx_lm.kernels.expert_routing import expert_routing
    logits = (h.astype(mx.float32) @ gate.weight.T)
    mx.eval(logits)

    def route_only():
        return expert_routing(
            logits,
            gate.e_score_correction_bias,
            top_k=gate.top_k,
            multiplier=1.0,
            score_eps=1e-20,
            route_scale=gate.routed_scaling_factor,
        )

    def time_fn(label, fn, iters=N, warmup=20):
        for _ in range(warmup):
            out = fn()
        mx.eval(out)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
            mx.eval(out)
        dt = (time.perf_counter() - t0) / iters
        print(f"  visit {visit:2d} {label:<55} {dt*1000:8.3f} ms", flush=True)
        return dt

    time_fn("full router chain (cast+matmul+fused kernel)", mx.compile(chain))
    try:
        time_fn("cast+matmul only", mx.compile(try_sub))
    except Exception as e:
        print(f"  visit {visit:2d} cast+matmul failed: {e}", flush=True)
    try:
        time_fn("cast only", mx.compile(astype_only))
    except Exception as e:
        print(f"  visit {visit:2d} astype failed: {e}", flush=True)
    try:
        time_fn("routing fused kernel only", mx.compile(route_only))
    except Exception as e:
        print(f"  visit {visit:2d} routing-kernel failed: {e}", flush=True)
