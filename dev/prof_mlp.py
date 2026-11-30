#!/Users/Shared/inkling2/py/bin/python
"""Isolate MLP sub-section costs within the flat compiled step."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"

import mlx_lm.models.inkling2.layers as L

def load():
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
    first = int(mx.argmax(logits[0, -1]).item())
    return model, cache, first

def time_step(session, n_steps=30):
    for _ in range(3):
        nxt = session.step_next(mx.array([session._tmp_token], dtype=mx.int32))
    session._tmp_token = nxt
    ts = []
    tok = nxt
    for i in range(n_steps):
        t = time.perf_counter()
        tok = session.step_next(mx.array([tok], dtype=mx.int32))
        ts.append(time.perf_counter() - t)
    return sum(ts) / len(ts), sum(ts)

variants = sys.argv[1:] or ["full"]

model, cache, first = load()
from faststep import FlatSession, _default_capacity
capacity = _default_capacity(2224, 128)
import faststep

def run_variant(name, patch_fn):
    session = None
    try:
        faststep._SRC_CACHE.clear()
        patch_fn()
        session = FlatSession(model, cache, capacity=capacity, window=1024)
        session._tmp_token = first
        mean_ms, total = time_step(session)
        print(f"{name:24s} {mean_ms*1000:8.2f} ms/step")
        return mean_ms
    finally:
        patch_fn(restore=True)
    return None

patches = {}

def patched(fn):
    def wrapper(restore=False):
        if restore:
            for name, (obj, attr, orig) in list(patches.items()):
                setattr(obj, attr, orig)
            patches.clear()
        else:
            fn()
    return wrapper

def skip_gate():
    orig = L.TopKRouter.__call__
    patches["g"] = (L.TopKRouter, "__call__", orig)
    L.TopKRouter.__call__ = lambda self, hidden_states: (
        mx.array([[[1, 2, 3, 4, 5, 6, 7, 8]]], dtype=mx.uint32),
        mx.ones((1, 1, 8), dtype=mx.float32),
    )

def skip_gate_up():
    orig = L.Experts.__call__
    patches["gu"] = (L.Experts, "__call__", orig)
    def fake(self, x, indices):
        # return zero experts (keeps shapes)
        idx = indices
        b, l, *_ = x.shape
        return mx.zeros((b, l, 1, 8, 2304), dtype=mx.bfloat16)
    L.Experts.__call__ = fake

def skip_act():
    orig = L.SoftcappedSwiGLU.__call__
    patches["act"] = (L.SoftcappedSwiGLU, "__call__", orig)
    L.SoftcappedSwiGLU.__call__ = lambda self, g, u: mx.array([1.0], dtype=mx.bfloat16).reshape(1,1,1,1,1) + g * 0

def skip_combine():
    orig = L.SparseMoeBlock.__call__
    patches["comb"] = (L.SparseMoeBlock, "__call__", orig)
    def fake(self, hidden_states):
        selected_experts, routing_weights = self.gate(hidden_states)
        st = self.experts(hidden_states, selected_experts)
        return st.astype(mx.float32).sum(axis=-2).astype(hidden_states.dtype)
    L.SparseMoeBlock.__call__ = fake

builders = {
    "full": patched(lambda: None),
    "gate": patched(skip_gate),
    "experts": patched(skip_gate_up),
    "combine": patched(skip_combine),
}

for v in variants:
    if v == "full":
        run_variant("full", lambda restore=False: None)
    elif v in builders:
        run_variant(v, builders[v])
