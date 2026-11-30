#!/Users/Shared/inkling2/py/bin/python
"""Benchmark masked SDPA at decode shapes (sliding: 24 heads, 1024 slots)."""
import time, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path.insert(0, str(ROOT + "/engine/vendor") if False else str(__import__("pathlib").Path(__file__).resolve().parent.parent / "engine" / "vendor"))
import mlx.core as mx

B, H, S, D = 1, 24, 1024, 128
q = mx.random.normal((B, H, 1, D), key=mx.random.key(0)).astype(mx.bfloat16)
k = mx.random.normal((B, H, S, D), key=mx.random.key(1)).astype(mx.bfloat16)
v = mx.random.normal((B, H, S, D), key=mx.random.key(2)).astype(mx.bfloat16)
mask = mx.where(mx.ones((H, S)), 1.0, -mx.inf).astype(mx.bfloat16)
sinks = mx.random.normal((B, 1, H), key=mx.random.key(3)).astype(mx.bfloat16)

# compile
f = mx.compile(lambda q, k, v, m, s: mx.fast.scaled_dot_product_attention(
    q, k, v, scale=D**-0.5, mask=m[None, :, None, :], sinks=s[0, 0].astype(mx.bfloat16)))

for _ in range(3):
    o = f(q, k, v, mask, sinks)
t0 = time.perf_counter()
N = 50
for _ in range(N):
    o = f(q, k, v, mask, sinks)
    mx.eval(o)
dt = (time.perf_counter() - t0) / N
print(f"masked SDPA (24 heads x 1024 slots): {1000*dt:.2f} ms/call")

# width 32 for comparison
S2 = 32
k2 = mx.random.normal((B, H, S2, D), key=mx.random.key(4)).astype(mx.bfloat16)
v2 = mx.random.normal((B, H, S2, D), key=mx.random.key(5)).astype(mx.bfloat16)
mask2 = mx.where(mx.ones((H, S2)), 1.0, -mx.inf).astype(mx.bfloat16)
o2 = f(q, k2, v2, mask2, sinks)
t0 = time.perf_counter()
for _ in range(N):
    o = f(q, k2, v2, mask2, sinks)
    mx.eval(o)
dt = (time.perf_counter() - t0) / N
print(f"masked SDPA (24 heads x 32 slots): {1000*dt:.2f} ms/call")
