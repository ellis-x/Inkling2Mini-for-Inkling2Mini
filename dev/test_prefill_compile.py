#!/Users/Shared/inkling2/py/bin/python
"""Test: can the prefill forward be compiled with the cache captured via closure?"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

def last_row(m, tokens, cache):
    h = m.model.language_model(tokens, cache=cache)
    h_last = h[:, -1:, :]
    logits = m.lm_head(h_last)
    softcap = m.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : m.args.text.unpadded_vocab_size]

# 1) vanilla reference
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
base = last_row(model, tokens, cache)
mx.eval(base)
print(f"vanilla prefill: {(time.time()-t0)*1000:.0f}ms, argmax {mx.argmax(base[0,-1]).item()}")

# 2) compiled via closure capture of the cache
def prefill_fn(m, tokens, cache, _base=base):
    return last_row(m, tokens, cache)

try:
    comp = mx.compile(prefill_fn)
    cache2 = model.make_cache()
    t0 = time.time()
    out = comp(model, tokens, cache2)
    mx.eval(out)
    print(f"compiled prefill: warmup {(time.time()-t0)*1000:.0f}ms, argmax {mx.argmax(out[0,-1]).item()}")
    # steady state
    for i in range(3):
        cache3 = model.make_cache()
        t0 = time.time()
        out = comp(model, tokens, cache3)
        mx.eval(out)
        print(f"  run {i}: {(time.time()-t0)*1000:.0f}ms")
    print(f"  max abs logit diff vs vanilla: {mx.max(mx.abs(out.astype(mx.float32) - base.astype(mx.float32))).item():.6f}")
except Exception as exc:
    print(f"compiled prefill FAILED: {exc}")
