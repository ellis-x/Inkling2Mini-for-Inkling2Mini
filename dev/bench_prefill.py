#!/Users/Shared/inkling2/py/bin/python
"""Measure raw prefill forward time (last-row logits), with/without shapeless compile."""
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

def last_row(m, tokens, cache):
    h = m.model.language_model(tokens, cache=cache)
    h_last = h[:, -1:, :]
    logits = m.lm_head(h_last)
    softcap = m.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : m.args.text.unpadded_vocab_size]

def run(path, label, compile_fn=None):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    fn = compile_fn if compile_fn is not None else last_row
    # warmup / compile
    t0 = time.time()
    logits = fn(model, tokens, cache)
    mx.eval(logits)
    t_warm = time.time() - t0
    # steady-state (reuse fresh cache each timed run for fairness)
    times = []
    ntok = mx.argmax(logits[0, -1]).item()
    for _ in range(3):
        cache = model.make_cache()
        tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
        t0 = time.time()
        logits = fn(model, tokens, cache)
        mx.eval(logits)
        times.append(time.time() - t0)
    print(f"  {label}: warmup {t_warm*1000:.0f}ms, steady {sum(times)/len(times)*1000:.1f}ms "
          f"(min {min(times)*1000:.0f}ms), first argmax {mx.argmax(logits[0,-1]).item()}", flush=True)
    return logits

print("vanilla prefill...", flush=True)
base = run("vanilla", "vanilla")

print("compiled prefill (shapeless)...", flush=True)
try:
    comp = mx.compile(last_row, shapeless=True)
    out = run("compiled", "shapeless", comp)
    maxdiff = mx.max(mx.abs(out.astype(mx.float32) - base.astype(mx.float32))).item()
    print(f"  max abs logit diff vs vanilla: {maxdiff:.6f}")
    print(f"  argmax match: {mx.argmax(out[0,-1]).item() == mx.argmax(base[0,-1]).item()}")
except Exception as exc:
    print(f"  shapeless compile FAILED: {exc}")
