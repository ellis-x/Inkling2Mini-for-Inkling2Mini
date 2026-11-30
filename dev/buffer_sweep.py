#!/Users/Shared/inkling2/py/bin/python
"""Measure decode-step timing under MLX command-buffer settings (in-process).

Usage: dev/gpu_lock.py -- dev/buffer_sweep.py [N]
Reads ops/mb from environment (or uses defaults) to compare.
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
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50

model, _ = load_model(Path(MODEL))
model.eval()
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]
cache = model.make_cache()
hidden = model.model.language_model(tokens, cache=cache)
last = hidden[:, -1:, :]
softcap = model.args.text.final_logit_softcapping
logits = model.lm_head(last)
logits = logits.astype(mx.float32)
logits = mx.tanh(logits / softcap) * softcap
logits = logits[..., : model.args.text.unpadded_vocab_size]
first = int(mx.argmax(logits[0, -1]).item())

capacity = faststep._default_capacity(len(prompt), 128)
sess = faststep.FlatSession(model, cache, capacity=capacity, window=1024)

# steady-state sync timing
tok = mx.array([first], dtype=mx.int32).reshape(1)
for _ in range(3):
    nxt = sess.step_next(tok)
    tok = mx.array([nxt], dtype=mx.int32).reshape(1)

call_ts, wait_ts, step_ts = [], [], []
for _ in range(N):
    t0 = time.perf_counter()
    nxt, kv, conv, off, idx = sess.compiled(tok, sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat)
    t1 = time.perf_counter()
    sess.kv_flat, sess.conv_flat, sess.off_flat, sess.idx_flat = kv, conv, off, idx
    mx.async_eval(nxt)
    t2 = time.perf_counter()
    tok = mx.array([int(nxt.item())], dtype=mx.int32).reshape(1)
    t3 = time.perf_counter()
    call_ts.append((t2 - t0) * 1000)
    wait_ts.append((t3 - t2) * 1000)
    step_ts.append((t3 - t0) * 1000)

med = lambda xs: sorted(xs)[len(xs) // 2]
print(json.dumps({
    "ops_env": os.environ.get("MLX_MAX_OPS_PER_BUFFER"),
    "mb_env": os.environ.get("MLX_MAX_MB_PER_BUFFER"),
    "median_call_ms": round(med(call_ts), 3),
    "median_wait_ms": round(med(wait_ts), 3),
    "median_step_ms": round(med(step_ts), 3),
    "tokens_per_s_wall": round(1000 / med(step_ts), 2),
}))
