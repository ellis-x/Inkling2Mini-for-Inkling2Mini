#!/Users/Shared/inkling2/py/bin/python
"""Whole-prefill compilation test (single graph, fresh caches inside)."""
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
L = len(prompt_tokens)
print("prompt length:", L)
text_model = model.model.language_model

def last_row(tokens, cache):
    h = text_model(tokens, cache=cache)
    h_last = h[:, -1:, :]
    logits = model.lm_head(h_last)
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : model.args.text.unpadded_vocab_size]

# eager baseline
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
base = last_row(tokens, cache)
mx.eval(base)
print(f"eager prefill: {(time.time()-t0)*1000:.1f}ms, argmax {mx.argmax(base[0,-1]).item()}")
times = []
for _ in range(3):
    cache = model.make_cache()
    t0 = time.time()
    out = last_row(tokens, cache)
    mx.eval(out)
    times.append(time.time() - t0)
print(f"  eager steady: {sum(times)/len(times)*1000:.1f} ms (min {min(times)*1000:.0f})")

def prefill_fn(tokens):
    cache = model.make_cache()
    h = last_row(tokens, cache)
    return h

try:
    comp = mx.compile(prefill_fn)
    t0 = time.time()
    out = comp(mx.array(prompt_tokens, dtype=mx.int32)[None])
    mx.eval(out)
    t_warm = time.time() - t0
    print(f"compiled prefill warmup: {t_warm*1000:.0f}ms, argmax {mx.argmax(out[0,-1]).item()}")
    times = []
    for _ in range(3):
        t0 = time.time()
        out = comp(mx.array(prompt_tokens, dtype=mx.int32)[None])
        mx.eval(out)
        times.append(time.time() - t0)
    print(f"  compiled steady: {sum(times)/len(times)*1000:.1f} ms (min {min(times)*1000:.0f})")
    maxdiff = mx.max(mx.abs(out.astype(mx.float32) - base.astype(mx.float32))).item()
    print(f"  max abs logit diff vs eager: {maxdiff:.6f}")
    print(f"  argmax match: {mx.argmax(out[0,-1]).item() == mx.argmax(base[0,-1]).item()}")
except Exception as exc:
    import traceback; traceback.print_exc()
    print("compiled prefill FAILED:", exc)
