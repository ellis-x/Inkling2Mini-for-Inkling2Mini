#!/Users/Shared/inkling2/py/bin/python
"""Time the greedy pick (lm_head output -> softcap -> argmax) in isolation.

Replicates the exact ops/dtypes of the compiled step tail:
  lm_head(hidden) -> astype fp32 -> tanh(x/softcap)*softcap -> slice -> argmax

Timed with mx.eval barriers per repeat (200 reps), plus a precomputed-logits
variant to isolate the softcap+argmax portion.
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")
N = int(os.environ.get("N", "200"))

model, _ = load_model(Path(MODEL))
model.eval()
text = model.args.text
softcap = text.final_logit_softcapping
unpadded = text.unpadded_vocab_size
vocab = text.vocab_size
print(f"vocab={vocab} unpadded={unpadded} softcap={softcap}", file=sys.stderr)

# Real hidden state: run one real prompt + prefill, grab last hidden.
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]
cache = model.make_cache()
hidden = model.model.language_model(tokens, cache=cache)
last = hidden[:, -1:, :]
mx.eval(last)
print(f"hidden shape {last.shape} {last.dtype}", file=sys.stderr)

# Realistic pre-softmax logits (from a real step's hidden state).
logits_full = model.lm_head(last)
mx.eval(logits_full)
print(f"logits shape {logits_full.shape} {logits_full.dtype}", file=sys.stderr)


def time_fn(label, fn, iters=N, warmup=20):
    for _ in range(warmup):
        out = fn()
    mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    dt = (time.perf_counter() - t0) / iters
    print(f"{label:<55} {dt*1000:8.3f} ms", flush=True)
    return dt


# 1) full chain from hidden (what the compiled step does)
def full_chain():
    logits = model.lm_head(last)
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., :unpadded]
    return mx.argmax(logits[0, -1], axis=-1).astype(mx.int32)


# 2) tail only: softcap + argmax on precomputed bf16 lm_head output
def tail_only():
    logits = logits_full.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., :unpadded]
    return mx.argmax(logits[0, -1], axis=-1).astype(mx.int32)


# 3) lm_head only
def head_only():
    return model.lm_head(last)


# 4) fp32-cast+tanh+slice+argmax (tail on fp32 logits, precast)
logits_fp32_pre = logits_full.astype(mx.float32)
def tail_fp32_pre():
    logits = mx.tanh(logits_fp32_pre / softcap) * softcap
    logits = logits[..., :unpadded]
    return mx.argmax(logits[0, -1], axis=-1).astype(mx.int32)


# 5) argmax on raw bf16 logits (no cast/softcap) — reference shape
def argmax_raw():
    return mx.argmax(logits_full[0, -1, :unpadded], axis=-1).astype(mx.int32)


time_fn("full chain (hidden -> softcap -> argmax)", full_chain)
time_fn("tail only (precomputed logits -> softcap -> argmax)", tail_only)
time_fn("lm_head only", head_only)
time_fn("tail only, fp32 logits precast", tail_fp32_pre)
time_fn("argmax only (raw bf16)", argmax_raw)

# argmax index check for tie-break semantics
raw = logits_full.astype(mx.float32)
raw = mx.tanh(raw / softcap) * softcap
raw = raw[..., :unpadded]
a = mx.argmax(raw[0, -1], axis=-1)
print(f"argmax index = {int(a[0])}", file=sys.stderr)
# check for ties in the actual values
v = raw[0, -1]
mx_val = float(mx.max(v))
count = int((v == mx_val).sum())
print(f"max value = {mx_val}, #equal = {count}", file=sys.stderr)
