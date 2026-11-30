#!/Users/Shared/inkling2/py/bin/python
"""Time the router's two ops (matmul + routing kernel) separately in eager mode."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import mlx.core as mx
from mlx_lm.models.inkling2.layers import TopKRouter

model_logits_ws = {}
for k in ["a"]:
    pass
# replicate the topk router weight shape
E, H = 128, 2304
weight = mx.random.normal((E, H), dtype=mx.float32) * 0.05
bias = mx.random.normal((E,), dtype=mx.float32)
hidden = mx.random.normal((1, 1, H), dtype=mx.bfloat16)

def time_op(fn, n=200):
    for _ in range(20): r = fn()
    mx.eval(r)
    t = time.perf_counter()
    for _ in range(n): r = fn(); mx.eval(r)
    return (time.perf_counter() - t) / n * 1000

from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.kernels.common import scalar
import mlx_lm.models.inkling2.layers as L
from mlx_lm.kernels.expert_routing import expert_routing

def bench():
    logits = hidden.astype(mx.float32) @ weight.T
    t_mm = time_op(lambda: hidden.astype(mx.float32) @ weight.T)
    t_rk = time_op(lambda: expert_routing(logits, bias, top_k=8, multiplier=1.0, score_eps=1e-20, route_scale=8.0))
    t_full = time_op(lambda: expert_routing(hidden.astype(mx.float32) @ weight.T, bias, top_k=8, multiplier=1.0, score_eps=1e-20, route_scale=8.0))
    print(f"matmul {t_mm:.4f} ms  routing kernel {t_rk:.4f} ms  total {t_full:.4f} ms")

bench()
