#!/Users/Shared/inkling2/py/bin/python
"""A/B: vendored relative_attention vs fused NAX SDPA for prefill attention."""
import sys, time, json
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
model_path = "/Users/Shared/inkling2/model-stage"

model, _ = load_model(Path(model_path))
model.eval()
L = len(prompt_tokens)
print("prompt length:", L)

def run_steady(label, n=3):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    h = model.model.language_model(tokens, cache=cache)
    h_last = h[:, -1:, :]
    logits = model.lm_head(h_last)
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    mx.eval(logits)
    times = []
    for _ in range(n):
        cache = model.make_cache()
        tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
        t0 = time.time()
        h = model.model.language_model(tokens, cache=cache)
        h_last = h[:, -1:, :]
        logits = model.lm_head(h_last)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., : model.args.text.unpadded_vocab_size]
        mx.eval(logits)
        times.append(time.time() - t0)
    ntok = int(mx.argmax(logits[0, -1]).item())
    print(f"  {label}: steady {sum(times)/len(times)*1000:.1f} ms (min {min(times)*1000:.0f}), argmax {ntok}")
    return logits

print("baseline (relative_attention)...")
base = run_steady("baseline")

# ---- candidate: fused NAX SDPA ----
def fused_attention(self, query, key, value, position_bias, sinks, cache):
    if getattr(self, "sliding_window", 0):
        return orig_attention(self, query, key, value, position_bias, sinks, cache)
    B, Hq, L, D = query.shape
    Hkv, S = key.shape[1], key.shape[2]
    end = cache.offset if cache is not None else L
    R = position_bias.shape[-1]
    window = self.sliding_window
    # distance (L, S); absolute query position = end - L + i
    qp = mx.arange(L) + (end - L)
    kp = mx.arange(S) + (end - S)
    distance = qp[:, None] - kp[None, :]  # (L, S)
    # visible: 0 <= distance < window (or no window)
    visible = distance >= 0
    if window:
        visible = visible & (distance < window)
    # bias via lookup (B, Hq, L, R)
    clamped = mx.clip(distance, 0, R - 1)  # (L, S)
    bias = mx.take_along_axis(
        position_bias.transpose(0, 2, 1, 3),  # (B, Hq, L, R)
        mx.broadcast_to(clamped[None, None], (B, Hq, L, S)),
        axis=-1,
    )  # (B, Hq, L, S)
    bias = mx.where((distance >= R)[None, None], 0.0, bias)
    mask = mx.where(visible[None, None], bias.astype(mx.float32), -1e30)
    mask = mask.astype(mx.bfloat16)
    # sink column per-row
    sink_col = sinks.transpose(0, 2, 1)[..., None].astype(mx.bfloat16)  # (B, Hq, L, 1)
    mask = mx.concatenate([mask, sink_col], axis=-1)  # (B, Hq, L, S+1)
    zeros = mx.zeros((B, Hkv, 1, D), key.dtype)
    k = mx.concatenate([key, zeros], axis=2)
    v = mx.concatenate([value, zeros], axis=2)
    out = mx.fast.scaled_dot_product_attention(
        query, k, v, scale=self.scaling, mask=mask
    )
    return out.transpose(0, 2, 1, 3)

orig_attention = layers.Attention._attention
layers.Attention._attention = fused_attention
print("candidate (fused NAX SDPA, global layers only)...")
fused = run_steady("fused")

maxdiff = mx.max(mx.abs(fused.astype(mx.float32) - base.astype(mx.float32))).item()
print(f"max abs logit diff: {maxdiff:.6f}")
print(f"argmax match: {mx.argmax(fused[0,-1]).item() == mx.argmax(base[0,-1]).item()}")
