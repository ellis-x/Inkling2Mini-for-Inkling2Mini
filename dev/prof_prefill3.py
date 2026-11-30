#!/Users/Shared/inkling2/py/bin/python
"""Sub-phase timing of a prefill DecoderLayer call."""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
import mlx_lm.models.inkling2.layers as layers

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
tm = model.model.language_model

times = {}
def mark(name):
    def deco(f):
        def wrapped(*a, **k):
            t = time.time()
            out = f(*a, **k)
            times[name] = times.get(name, 0.0) + (time.time() - t)
            return out
        return wrapped
    return deco

layers.SparseMoeBlock.__call__ = mark("mlp")(layers.SparseMoeBlock.__call__)
layers.ShortConvolution.__call__ = mark("short_conv")(layers.ShortConvolution.__call__)
layers.MessageGate.__call__ = mark("message_gate")(layers.MessageGate.__call__)
layers.FullDecoderLayer._self_attention = mark("full_attn_pre")(layers.FullDecoderLayer._self_attention)
layers.SlidingDecoderLayer._self_attention = mark("sliding_attn_pre")(layers.SlidingDecoderLayer._self_attention)
layers.MessageInput.__call__ = mark("message_input")(layers.MessageInput.__call__)
layers.BlockAttentionResidual.__call__ = mark("attn_residual")(layers.BlockAttentionResidual.__call__)
layers.Attention._attend = mark("attend")(layers.Attention._attend)
layers.FullAttention.__call__ = mark("full_attn")(layers.FullAttention.__call__)
layers.SlidingAttention.__call__ = mark("sliding_attn")(layers.SlidingAttention.__call__)
layers.SparseMoeBlock.gate.__call__ if False else None
layers.TopKRouter.__call__ = mark("router")(layers.TopKRouter.__call__)
layers.Experts.__call__ = mark("experts")(layers.Experts.__call__)

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
hidden = tm(tokens, cache=cache)
mx.eval(hidden)
t1 = time.time()
print(f"total: {(t1-t0)*1000:.1f} ms")
tot = 0.0
for k, v in sorted(times.items(), key=lambda x: -x[1]):
    print(f"{k:20s} {v*1000:8.1f} ms")
    tot += v
print(f"sum: {tot*1000:.1f} ms")
