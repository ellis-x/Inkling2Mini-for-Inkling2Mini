#!/Users/Shared/inkling2/py/bin/python
"""Measure the first-token path timing of the pipelined loop (in-process)."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
_GEN_STREAM = mx.new_thread_local_stream(mx.default_device())
from mlx_lm.utils import load_model

import faststep

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")

model, _ = load_model(Path(MODEL))
model.eval()
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]

def last_row_logits(tokens, cache):
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : text.unpadded_vocab_size]

cache = model.make_cache()
with mx.stream(_GEN_STREAM):
    t0 = time.perf_counter()
    logits = last_row_logits(tokens, cache)
    t1 = time.perf_counter()
    print(f"trace: {(t1-t0)*1000:.1f} ms", file=sys.stderr)
    t0 = time.perf_counter()
    mx.async_eval(logits)
    t1 = time.perf_counter()
    print(f"async_eval(logits): {(t1-t0)*1000:.1f} ms", file=sys.stderr)

    first_token = mx.argmax(logits[0, -1]).astype(mx.int32)

    t0 = time.perf_counter()
    capacity = faststep._default_capacity(len(prompt), 128)
    session = faststep.FlatSession(model, cache, capacity=capacity, window=1024)
    t1 = time.perf_counter()
    print(f"session build: {(t1-t0)*1000:.1f} ms (capacity={capacity})", file=sys.stderr)

    t0 = time.perf_counter()
    next_token = session.step_next_lazy(first_token.reshape(1))
    t1 = time.perf_counter()
    print(f"step build+async: {(t1-t0)*1000:.1f} ms", file=sys.stderr)

    t0 = time.perf_counter()
    t = int(first_token.item())
    t1 = time.perf_counter()
    print(f"first token item: {(t1-t0)*1000:.1f} ms  tok={t}", file=sys.stderr)
    # steady decode: correct pipelined pattern (build next, read prev)
    tok = first_token
    call_ts, wait_ts = [], []
    for _ in range(50):
        t0 = time.perf_counter()
        nxt = session.step_next_lazy(tok.reshape(1))
        t1 = time.perf_counter()
        t2 = int(tok.item())
        t3 = time.perf_counter()
        call_ts.append((t1 - t0) * 1000)
        wait_ts.append((t3 - t1) * 1000)
        tok = nxt
    call = sorted(call_ts)[len(call_ts) // 2]
    wait = sorted(wait_ts)[len(wait_ts) // 2]
    print(f"steady: median step-call {call:.2f} ms, prev-token wait {wait:.2f} ms", file=sys.stderr)
