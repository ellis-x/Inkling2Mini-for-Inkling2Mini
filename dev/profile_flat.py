#!/Users/Shared/inkling2/py/bin/python
"""Time the flat compiled step over ~60 steps."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"
import json
prompt = json.load(open(str(ROOT / "dev/speed_prompts.jsonl")))["tokens"] if False else None
# read the real prompt
from client import Engine
# simpler: load the jsonl prompt directly
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]

model, _ = load_model(Path(MODEL))
model.eval()
tokens = mx.array(prompt, dtype=mx.int32)[None]

# plain prefill on a vanilla cache
cache = model.make_cache()
hidden = model.model.language_model(tokens, cache=cache)
last = hidden[:, -1:, :]
logits = model.lm_head(last)
softcap = model.args.text.final_logit_softcapping
logits = logits.astype(mx.float32)
logits = mx.tanh(logits / softcap) * softcap
logits = logits[..., : model.args.text.unpadded_vocab_size]
first = int(mx.argmax(logits[0, -1]).item())

from faststep import FlatSession, _default_capacity
capacity = _default_capacity(len(prompt), 128)
print("capacity:", capacity)
session = FlatSession(model, cache, capacity=capacity, window=1024)
print("max_offset:", session.max_offset)

# warm
for _ in range(2):
    t = time.perf_counter()
    nxt = session.step_next(mx.array([first], dtype=mx.int32))
    print("warm step", nxt, f"{1000*(time.perf_counter()-t):.1f} ms")

for step in range(40):
    t = time.perf_counter()
    nxt = session.step_next(mx.array([nxt], dtype=mx.int32))
    print(f"step {step}: tok={nxt} {1000*(time.perf_counter()-t):.1f} ms")
