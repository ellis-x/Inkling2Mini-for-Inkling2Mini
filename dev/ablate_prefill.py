#!/Users/Shared/inkling2/py/bin/python
"""Ablation timing for specific prefill sections (output garbage, timing only)."""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as layers
from mlx_lm.models.inkling2 import kernels as k_mod
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

def run(label):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    # warmup
    out = model.model.language_model(tokens, cache=cache)
    mx.eval(out)
    times = []
    for _ in range(3):
        cache = model.make_cache()
        tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
        t0 = time.time()
        out = model.model.language_model(tokens, cache=cache)
        mx.eval(out)
        times.append(time.time() - t0)
    print(f"  {label}: {sum(times)/len(times)*1000:.1f} ms (min {min(times)*1000:.0f})")

print("baseline:")
run("baseline")

orig_kernel = k_mod.relative_attention
def fake_kernel(*a, **k):
    B, L, Hq, D = a[0].shape[0], a[0].shape[2], a[0].shape[1], a[0].shape[3]
    # return zeros of same output shape as relative_attention: (B, L, Hq, D)
    return mx.zeros((B, L, Hq, D), dtype=a[0].dtype)
import mlx_lm.models.inkling2.layers as _l
_l.relative_attention = fake_kernel
print("attn kernel disabled (debug timing):")
run("no_attn_kernel")
_l.relative_attention = orig_kernel

orig_experts = layers.Experts.__call__
def fake_experts(self, hidden_states, indices):
    B, L, H = hidden_states.shape
    k = indices.shape[-1]
    return mx.zeros((B, L, k, H), hidden_states.dtype)
layers.Experts.__call__ = fake_experts
print("experts disabled (debug timing):")
run("no_experts")
layers.Experts.__call__ = orig_experts

orig_conv = layers.ShortConvolution.__call__
def fake_conv(self, hidden_states, conv_state, conv_mask):
    B, L, C = hidden_states.shape
    return hidden_states, mx.zeros((B, self.kernel_size - 1 + L, C), hidden_states.dtype)
layers.ShortConvolution.__call__ = fake_conv
print("conv disabled (debug timing):")
run("no_conv")
layers.ShortConvolution.__call__ = orig_conv
