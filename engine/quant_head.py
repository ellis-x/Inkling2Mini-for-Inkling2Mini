"""Quantized bf16 lm_head (affine, groupwise) — saves bytes and time per token.

Replaces model.lm_head with a module with the same call signature, so the
vanilla plain decode path, the flat compiled decode step, and the
last-row logits helper all use it transparently. Numerics: bf16 inputs,
quantized weight, fp32 accumulate inside quantized_matmul. Verified
bit-identical greedy chains (64 tokens) vs the bf16 head on the dev prompt.
"""
import mlx.core as mx
from mlx import nn


class QuantizedLinear(nn.Module):
    def __init__(self, weight, group_size=64, bits=8, mode="affine"):
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        q, s, b = mx.quantize(weight, group_size, bits, mode=mode)
        self._q = q
        self._scales = s
        self._biases = b
        self.output_dims = weight.shape[0]
        self.input_dims = weight.shape[1]

    def __call__(self, x):
        return mx.quantized_matmul(
            x, self._q, self._scales, self._biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    @property
    def weight(self):
        return None


def apply(model, bits=8, group_size=64):
    """Replace model.lm_head with a quantized copy. Returns True on success."""
    try:
        w = model.lm_head.weight
        if w is None:
            return False
        model.lm_head = QuantizedLinear(w, group_size, bits)
        return True
    except Exception:
        return False
