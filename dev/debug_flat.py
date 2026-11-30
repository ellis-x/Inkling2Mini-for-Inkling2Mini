#!/Users/Shared/inkling2/py/bin/python
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "dev"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
from client import jl, ROOT as _ROOT

prompt_tokens = jl(ROOT / "dev/speed_prompts.jsonl")[0]["tokens"]

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_token = mx.argmax(logits[0, -1]).item()
print("next token after prefill:", next_token)

from compiled_decode import FlatRuntime
fr = FlatRuntime(model, cache, capacity=4096, window=1024)

# First decode step on both paths, compare hidden and logits
vanilla_next = None
cur = mx.array([next_token], dtype=mx.int32)[None]
ref_logits = model(cur, cache=cache)
mx.eval(ref_logits)
flat_logits = fr.step(mx.array([next_token], dtype=mx.int32))
mx.eval(flat_logits)
print("vanilla step1 logits[0,-1,:5]:", ref_logits[0, -1, :5].tolist())
print("flat    step1 logits[0,-1,:5]:", flat_logits[0, -1, :5].tolist())
print("max abs diff:", mx.abs(ref_logits[0, -1].astype(mx.float32) - flat_logits[0, -1].astype(mx.float32)).max().item())
print("vanilla argmax:", mx.argmax(ref_logits[0, -1]).item(), "flat argmax:", mx.argmax(flat_logits[0, -1]).item())

# second decode step
cur2 = mx.array([mx.argmax(ref_logits[0, -1]).item()], dtype=mx.int32)[None]
ref_logits2 = model(cur2, cache=cache)
mx.eval(ref_logits2)
flat2_token = mx.argmax(flat_logits[0, -1]).item()
flat_logits2 = fr.step(mx.array([flat2_token], dtype=mx.int32))
mx.eval(flat_logits2)
print("step2 vanilla argmax:", mx.argmax(ref_logits2[0, -1]).item(), "flat argmax:", mx.argmax(flat_logits2[0, -1]).item())
print("step2 max abs diff:", mx.abs(ref_logits2[0, -1].astype(mx.float32) - flat_logits2[0, -1].astype(mx.float32)).max().item())
