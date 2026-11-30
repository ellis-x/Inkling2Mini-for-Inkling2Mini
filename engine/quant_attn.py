"""8-bit quantization of the attention projections (q/k/v/r/gate/o/sink).

Applied at load time, behind ENGINE_ATTN_QUANT (default off). Quantizing
the bf16 attention Linear weights (affine, group 64 by default) roughly halves
their read cost — ~2.6 GB of the ~5.7 GB read per decode step.

Quality is judged by measurements, not token identity: quantisation noise
is expected to flip some greedy tokens. This switch is only enabled when
every quantisation check passes with margin (teacher-forced agreement,
KL, ppl, MMLU, ROUGE-L).

Selective variants:
  - keep:      set of projection names to leave in bf16
  - only_names: set of projection names to quantize (None = all)
  - only_layers: iterable of physical layer indices to quantize (None = all)
The env interface (ENGINE_ATTN_KEEP, ENGINE_ATTN_MAX_LAYER) is preserved
for the engine's default switch.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.quantized import QuantizedLinear

import os as _os

PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "o_proj", "sink_proj")


def quantize_attention(model, bits=8, group_size=64, mode="affine",
                       keep=None, only_layers=None, only_names=None,
                       original_ref=None):
    """Quantize the attention projections in-place (leaving others in bf16).

    If original_ref is a dict, it is filled with {(layer_idx, name): original Linear}
    so the caller can restore the originals later.
    """
    if bits <= 0:
        return 0
    if keep is None:
        keep = set()
        keep_env = _os.environ.get("ENGINE_ATTN_KEEP", "")
        keep = {s for s in keep_env.split(",") if s}
    only_names_set = set(only_names) if only_names is not None else None
    only_layers_set = set(only_layers) if only_layers is not None else None
    # Layer-group restriction for the engine, e.g. ENGINE_ATTN_LAYERS="18-23".
    layers_env = _os.environ.get("ENGINE_ATTN_LAYERS", "")
    if layers_env:
        selected = set()
        for part in layers_env.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                selected.update(range(int(a), int(b) + 1))
            else:
                selected.add(int(part))
        only_layers_set = selected if only_layers_set is None else (only_layers_set & selected)
    max_layer_s = _os.environ.get("ENGINE_ATTN_MAX_LAYER", "")
    max_layer = int(max_layer_s) if max_layer_s else None
    lm = model.model.language_model
    n = 0
    for idx, layer in enumerate(lm.layers):
        if only_layers_set is not None and idx not in only_layers_set:
            continue
        if max_layer is not None and idx > max_layer:
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for name in PROJECTION_NAMES:
            if name in keep:
                continue
            if only_names_set is not None and name not in only_names_set:
                continue
            lin = getattr(attn, name, None)
            if not isinstance(lin, nn.Linear):
                continue
            ql = QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode=mode)
            if original_ref is not None:
                original_ref[(idx, name)] = lin
            attn[name] = ql
            n += 1
    mx.eval(model.parameters())
    return n


def restore_attention(model, original_ref):
    """Undo quantize_attention (restore original bf16 Linear layers)."""
    lm = model.model.language_model
    for (idx, name), lin in list(original_ref.items()):
        attn = getattr(lm.layers[idx], "self_attn", None)
        if attn is not None:
            attn[name] = lin
    original_ref.clear()
    mx.eval(model.parameters())
