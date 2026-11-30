#!/Users/Shared/inkling2/py/bin/python
"""Compare custom relative_attention vs fused NAX SDPA on ONE attention visit."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as layers
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
L = len(prompt_tokens)

# capture the final visiting attention's inputs
captured = []
orig_attention = layers.Attention._attention

def spy_attention(self, query, key, value, position_bias, sinks, cache):
    captured.append((self, query, key, value, position_bias, sinks, cache))
    return orig_attention(self, query, key, value, position_bias, sinks, cache)

layers.Attention._attention = spy_attention
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
h = model.model.language_model(tokens, cache=cache)
# capture only the LAST visit (sliding layer late)
torch_captured = captured[-1]
_, query, key, value, position_bias, sinks, cache_ = torch_captured
print("capture: sliding?", torch_captured[0].sliding_window)
print("query", query.shape, "key", key.shape, "position_bias", position_bias.shape, "sinks", sinks.shape)

# reference via the custom kernel
ref = orig_attention(torch_captured[0], query, key, value, position_bias, sinks, cache_)

# fused path on the same tensors
def fused_attention(self, query, key, value, position_bias, sinks, cache):
    B, Hq, L, D = query.shape
    Hkv, S = key.shape[1], key.shape[2]
    end = cache.offset if cache is not None else L
    R = position_bias.shape[-1]
    window = self.sliding_window
    qp = mx.arange(L) + (end - L)
    kp = mx.arange(S) + (end - S)
    distance = qp[:, None] - kp[None, :]
    visible = distance >= 0
    if window:
        visible = visible & (distance < window)
    clamped = mx.clip(distance, 0, R - 1)
    bias = mx.take_along_axis(
        position_bias.transpose(0, 2, 1, 3),
        mx.broadcast_to(clamped[None, None], (B, Hq, L, S)),
        axis=-1,
    )
    bias = mx.where((distance >= R)[None, None], 0.0, bias)
    mask = mx.where(visible[None, None], bias.astype(mx.float32), -1e30)
    mask = mask.astype(mx.bfloat16)
    sink_col = sinks.transpose(0, 2, 1)[..., None].astype(mx.bfloat16)
    mask = mx.concatenate([mask, sink_col], axis=-1)
    zeros = mx.zeros((B, Hkv, 1, D), key.dtype)
    k = mx.concatenate([key, zeros], axis=2)
    v = mx.concatenate([value, zeros], axis=2)
    out = mx.fast.scaled_dot_product_attention(query, k, v, scale=self.scaling, mask=mask)
    return out.transpose(0, 2, 1, 3)

fused = fused_attention(torch_captured[0], query, key, value, position_bias, sinks, cache_)

diff = mx.abs(ref - fused)
print("output diff: max", mx.max(diff).item(), "mean", mx.mean(diff).item())
print("ref  sample", ref[0, 0, :8, 0].tolist())
print("fused sample", fused[0, 0, :8, 0].tolist())
