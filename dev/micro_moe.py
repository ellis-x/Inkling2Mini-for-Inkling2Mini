#!/Users/Shared/inkling2/py/bin/python
"""Micro-benchmark: MLP section eagerly, one visit, realistic decode shapes."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import mlx.core as mx
from mlx_lm.utils import load_model

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

layer = model.model.language_model.layers[6]  # a looped NVFP4 layer
mlp = layer.mlp
experts = mlp.experts
gate = mlp.gate

hidden = mx.random.normal((1, 1, 2304), dtype=mx.bfloat16)
indices = mx.array([[[1, 2, 3, 4, 5, 6, 7, 8]]])
routing = mx.array([[[0.4, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]]], dtype=mx.float32)

def time_op(fn, n=100, name=""):
    for _ in range(5):
        fn()
    mx.eval(hidden)
    t = time.perf_counter()
    for _ in range(n):
        r = fn()
        mx.eval(r if r is not None else hidden)
    t = time.perf_counter() - t
    print(f"{name:44s} {t/n*1000:8.3f} ms")

def full_mlp():
    idx, w = gate(hidden)
    return experts(hidden, idx)

time_op(full_mlp, name="gate+experts (one visit)")

def gate_only():
    return gate(hidden)

time_op(gate_only, name="gate only")

def gate_up():
    x = mx.expand_dims(hidden, (-2, -3))
    return experts.gate_up_proj(x, mx.array([[[1,2,3,4,5,6,7,8]]]))

time_op(gate_up, name="gate_up qmm")

def act_fn():
    x = mx.random.normal((1, 1, 1, 8, 1152), dtype=mx.bfloat16)
    return experts.act_fn(x[..., 0::2] if False else x[..., 0::2], x[..., 1::2])

# note: act_fn gets gate/up slices of the gate_up output (concatenated), emulate with two tensors
def act_fn2():
    g = mx.random.normal((1, 1, 1, 8, 1152), dtype=mx.bfloat16)
    u = mx.random.normal((1, 1, 1, 8, 1152), dtype=mx.bfloat16)
    return experts.act_fn(g, u)

time_op(act_fn2, name="act_fn")

def down():
    x = mx.expand_dims(mx.random.normal((1,1,2304), dtype=mx.bfloat16), (-2,-3))
    # emulate post-act input (1,1,1,8,1152)
    x = mx.random.normal((1,1,1,8,1152), dtype=mx.bfloat16)
    return experts.down_proj(x, mx.array([[[1,2,3,4,5,6,7,8]]]))

time_op(down, name="down qmm")

def combine():
    es = mx.random.normal((1,1,8,2304), dtype=mx.bfloat16)
    return (es.astype(mx.float32) * routing[..., None]).sum(axis=-2)

time_op(combine, name="combine")
