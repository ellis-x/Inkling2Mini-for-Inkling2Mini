#!/Users/Shared/inkling2/py/bin/python
"""Check whether the fused head kernel actually fires inside the compiled step graph."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

import faststep
from mlx_lm.models.inkling2 import lm_head_kernel as lmk

orig_fn = lmk.lm_head_softcap
calls = []
def wrapped(*a, **kw):
    calls.append(len(a))
    return orig_fn(*a, **kw)
faststep._lm_head_fused_kernel = wrapped

MODEL = "/Users/Shared/inkling2/model-stage"
model, _ = load_model(Path(MODEL))
model.eval()

import json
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
first = int(mx.argmax(logits[0, -1]).item())

from faststep import FlatSession, _default_capacity
cap = _default_capacity(2224, 128)
print("building session...")
session = FlatSession(model, cache, capacity=cap, window=1024)
print("fused kernel calls during build:", len(calls))
nxt = session.step_next(mx.array([first], dtype=mx.int32))
print("fused kernel calls after 1 step:", len(calls), "tok:", nxt)
