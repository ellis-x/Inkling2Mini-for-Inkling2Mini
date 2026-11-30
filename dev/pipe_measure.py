#!/Users/Shared/inkling2/py/bin/python
"""Per-step timing of the current sync flat decode loop (in-process).

For each of N decode steps, measures:
  - t_call: wall time of the compiled call (graph build/dispatch, before .item())
  - t_item: wait inside .item() on next_token (GPU wait for the step)
  - t_step: full step wall time

Run under the lock: dev/gpu_lock.py -- dev/pipe_measure.py
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

import faststep

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")
N = int(os.environ.get("N", "100"))

model, _ = load_model(Path(MODEL))
model.eval()
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]
cache = model.make_cache()
hidden = model.model.language_model(tokens, cache=cache)
last = hidden[:, -1:, :]
logits = model.lm_head(last)
softcap = model.args.text.final_logit_softcapping
logits = logits.astype(mx.float32)
logits = mx.tanh(logits / softcap) * softcap
logits = logits[..., : model.args.text.unpadded_vocab_size]
first = mx.argmax(logits[0, -1])

capacity = faststep._default_capacity(len(prompt), 128)
print("capacity", capacity, file=sys.stderr)
sess = faststep.FlatSession(model, cache, capacity=capacity, window=1024)

# warmup
tok = first.reshape(1)
for _ in range(3):
    nxt, kv, conv, off, idx = sess.compiled(
        tok, sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat
    )
    sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat = kv, conv, off, idx
    tok = nxt.reshape(1)
    tok.item()

call_ts, item_ts, step_ts = [], [], []
for _ in range(N):
    t0 = time.perf_counter()
    nxt, kv, conv, off, idx = sess.compiled(
        tok, sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat
    )
    t1 = time.perf_counter()
    tok_val = nxt.item()
    t2 = time.perf_counter()
    sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat = kv, conv, off, idx
    call_ts.append((t1 - t0) * 1000)
    item_ts.append((t2 - t1) * 1000)
    step_ts.append((t2 - t0) * 1000)
    tok = nxt.reshape(1)

def med(a):
    a = sorted(a)
    return a[len(a) // 2]

mean_step = sum(step_ts) / len(step_ts)
print(json.dumps({
    "n": N,
    "median_call_ms": round(med(call_ts), 3),
    "median_item_wait_ms": round(med(item_ts), 3),
    "median_step_ms": round(med(step_ts), 3),
    "mean_step_ms": round(mean_step, 3),
    "p90_step_ms": round(sorted(step_ts)[int(len(step_ts) * 0.9)], 3),
}))
