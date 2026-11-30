#!/Users/Shared/inkling2/py/bin/python
import sys, time
ROOT = sys.argv[1]
ROOT = __import__("pathlib").Path(ROOT)
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as layers

# weight shape (128, 2304) fp32 like TopKRouter
w32 = mx.random.normal((128, 2304)).astype(mx.float32)
wbf = w32.astype(mx.bfloat16)
hidden = mx.random.normal((1, 2224, 2304)).astype(mx.bfloat16)

# fp32 path (as in TopKRouter)
for trial in range(3):
    t0 = time.time()
    out = hidden.astype(mx.float32) @ w32.T
    mx.eval(out)
    print(f"router fp32: {(time.time()-t0)*1000:.2f} ms")

# bf16 equivalent
for trial in range(3):
    t0 = time.time()
    out = hidden @ wbf.T
    mx.eval(out)
    print(f"router bf16: {(time.time()-t0)*1000:.2f} ms")
