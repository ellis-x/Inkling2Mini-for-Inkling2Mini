"""8-bit quantization of the attention projections (q/k/v/r/gate/o/sink).

Applied at load time, behind ENGINE_ATTN_QUANT (default ON: 8-bit, group 64).
Quantizing
the bf16 attention Linear weights (affine, 8-bit) roughly halves their read
cost — ~2.6 GB of the ~5.7 GB read per decode step.

Quality is judged by measurements, not token identity: quantisation noise
is expected to flip some greedy tokens. This switch is only enabled when
every quantisation check passes with margin (teacher-forced agreement,
KL, ppl, MMLU, ROUGE-L).
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.quantized import QuantizedLinear

import os as _os

PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "o_proj", "sink_proj")


def quantize_attention(model, bits=8, group_size=64, mode="affine"):
    if bits <= 0:
        return 0
    keep = _os.environ.get("ENGINE_ATTN_KEEP", "")
    keep = {s for s in keep.split(",") if s}
    max_layer_s = _os.environ.get("ENGINE_ATTN_MAX_LAYER", "")
    max_layer = int(max_layer_s) if max_layer_s else None
    lm = model.model.language_model
    n = 0
    for idx, layer in enumerate(lm.layers):
        if max_layer is not None and idx > max_layer:
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for name in PROJECTION_NAMES:
            if name in keep:
                continue
            lin = getattr(attn, name, None)
            if not isinstance(lin, nn.Linear):
                continue
            ql = QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode=mode)
            attn[name] = ql
            n += 1
    mx.eval(model.parameters())
    return n
