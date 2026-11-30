#!/Users/Shared/inkling2/py/bin/python
import sys, time
from pathlib import Path
ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.models.inkling2.kernels import short_conv

for L in [1, 64, 256, 1024, 2224]:
    C = 2304
    state = mx.zeros((1, 3, C), mx.bfloat16)
    weight = mx.full((1, C, 4), 0.25, mx.bfloat16)
    x = mx.zeros((1, L, C), mx.bfloat16)
    out, window = short_conv(state, weight, x)
    mx.eval(out)
    times = []
    for _ in range(5):
        t0 = time.time()
        out2, window2 = short_conv(state, weight, x)
        mx.eval(out2)
        times.append(time.time() - t0)
    print(f"L={L:5d} C=2304: {min(times)*1000:.2f} ms")
