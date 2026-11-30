#!/Users/Shared/inkling2/py/bin/python
"""Unit test: fused short_conv vs vanilla ShortConvolution path."""
import sys, math
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.models.inkling2.layers import ShortConvolution, _conv_input
from mlx_lm.models.inkling2.kernels import short_conv

def main():
    mx.random.seed(0)
    for B, L, C in [(1, 1, 2304), (1, 1, 1024), (1, 4, 2304), (1, 64, 2304), (1, 1024, 1024), (1, 2224, 2304), (1, 8, 1024), (1, 220, 1024), (2, 3, 1024)]:
        K = 4
        hidden = mx.random.normal((B, L, C)).astype(mx.bfloat16)
        state = mx.random.normal((B, K - 1, C)).astype(mx.bfloat16)
        weight = mx.random.normal((C, K, 1)).astype(mx.bfloat16)
        fused = short_conv(hidden, state, weight, kernel_size=K)
        assert fused is not None
        conv = ShortConvolution(C, K)
        conv.conv1d.weight = weight
        residual = hidden.astype(mx.float32)
        window = _conv_input(hidden, state, None, K)
        out_v = conv.conv1d(window.astype(conv.conv1d.weight.dtype))
        out_v = (out_v.astype(mx.float32) + residual) / math.sqrt(K + 1)
        out_v = out_v.astype(hidden.dtype)
        diff = mx.max(mx.abs(fused.astype(mx.float32) - out_v.astype(mx.float32))).item()
        print(f"B={B} L={L} C={C}: max abs diff = {diff:.6f}")
        assert diff == 0.0, "MISMATCH"

if __name__ == "__main__":
    main()
