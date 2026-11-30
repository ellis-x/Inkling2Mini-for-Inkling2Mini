#!/Users/Shared/inkling2/py/bin/python
"""Time the flat compiled step, with sections patched out, to find where ms go.

Usage:
  dev/gpu_lock.py -- dev/prof_sections.py [variant ...]
Variants: full, lm_head, attention, sliding_attn, global_attn, mlp, convs, argmax, norms
If no variant given, runs all.
"""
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


def main():
    import faststep
    variants = sys.argv[1:] or ["full", "lm_head", "attention", "mlp", "convs", "norms", "argmax"]

    model, cache, first = load()
    from faststep import FlatSession, _default_capacity
    capacity = _default_capacity(2224, 128)

    patches = {}

    def run_variant(name, patch_fn):
        import importlib
        session = None
        try:
            faststep._SRC_CACHE.clear()
            patch_fn()
            session = FlatSession(model, cache, capacity=capacity, window=1024)
            # allocate tmp token holder
            session._tmp_token = first
            mean_ms, total = time_step(session)
            print(f"{name:16s} {mean_ms*1000:8.2f} ms/step  (total {total:.1f}s)")
            return mean_ms
        finally:
            patch_fn(restore=True)
        return None

    # baseline (no patches)
    patch_fn_full = lambda: None

    def patched(patch_fn):
        def wrapper(restore=False):
            if restore:
                for name, orig in patches.items():
                    setattr(orig[0], orig[1], orig[2])
                patches.clear()
            else:
                patch_fn()
        return wrapper

    # The runner above does restore in finally — only use once per variant.

    def skip_lm_head():
        orig = model.lm_head
        patches["lm_head"] = (model, "lm_head", orig)
        class FakeHead:
            def __call__(self, x):
                return mx.zeros((1, 1, 201024), dtype=mx.bfloat16)
        model.lm_head = FakeHead()

    def skip_attention():
        orig = L.Attention._attention
        patches["attn"] = (L.Attention, "_attention", orig)
        L.Attention._attention = lambda self, q, k, v, pb, s, cache: q.transpose(0, 2, 1, 3)

    def skip_mlp():
        orig = L.SparseMoeBlock.__call__
        patches["mlp"] = (L.SparseMoeBlock, "__call__", orig)
        def fake(self, hidden_states):
            return hidden_states
        L.SparseMoeBlock.__call__ = fake

    def skip_convs():
        orig = L.ShortConvolution.__call__
        patches["conv"] = (L.ShortConvolution, "__call__", orig)
        def fake(self, hidden_states, conv_state, conv_mask):
            out = hidden_states + 0.0
            window = mx.broadcast_to(hidden_states, (hidden_states.shape[0], 3, hidden_states.shape[-1]))
            return out, window
        L.ShortConvolution.__call__ = fake

    def skip_norms():
        orig_wn = L.unweighted_rms_norm
        patches["norm"] = (L, "unweighted_rms_norm", orig_wn)
        L.unweighted_rms_norm = lambda x, eps=1e-6: x

    def skip_argmax():
        orig = mx.argmax
        patches["argmax"] = (mx, "argmax", orig)
        mx.argmax = lambda x, **kw: mx.array(0, dtype=mx.int32)

    builders = {
        "lm_head": patched(skip_lm_head),
        "attention": patched(skip_attention),
        "mlp": patched(skip_mlp),
        "convs": patched(skip_convs),
        "norms": patched(skip_norms),
        "argmax": patched(skip_argmax),
    }

    for v in variants:
        if v == "full":
            t = run_variant("full", lambda restore=False: None)
        elif v in builders:
            t = run_variant(v, builders[v])


if __name__ == "__main__":
    main()
