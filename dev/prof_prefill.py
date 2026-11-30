#!/Users/Shared/inkling2/py/bin/python
"""Prefill breakdown on the dev prompt (one prefill), section-by-section.

Times embedding, per-visit total, sub-sections, lm_head, via mx.eval barriers.
Run: dev/gpu_lock.py -- dev/prof_prefill.py
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx import nn
from mlx_lm.utils import load_model
import mlx_lm.models.inkling2.layers as L

MODEL = "/Users/Shared/inkling2/model-stage"


def main():
    model, _ = load_model(Path(MODEL))
    model.eval()
    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    prompt = p["tokens"]
    n_prompt = len(prompt)
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    text_model = model.model.language_model

    timings = {}
    visit_type_time = {}
    visit_counter = {"n": 0}

    def _record(key, dt):
        timings[key] = timings.get(key, 0.0) + dt

    def timed_call(key, fn):
        def wrapper(*a, **kw):
            t = time.perf_counter()
            out = fn(*a, **kw)
            try:
                if isinstance(out, tuple):
                    mx.eval([o for o in out if isinstance(o, mx.array)])
                elif isinstance(out, mx.array):
                    mx.eval(out)
            except Exception:
                pass
            _record(key, time.perf_counter() - t)
            return out
        return wrapper

    def patch_class(cls, name, key):
        orig = getattr(cls, name)
        setattr(cls, name, timed_call(key, orig))
        return orig

    # --- embedding ---
    orig_embed = text_model.embed
    def embed_wrapper(inputs):
        t = time.perf_counter()
        out = orig_embed(inputs)
        mx.eval(out)
        _record("embed", time.perf_counter() - t)
        return out
    text_model.embed = embed_wrapper

    # --- one wrapper per visit ---
    orig_layer_call = L.DecoderLayer.__call__
    def layer_call(self, hidden_states, block_states, **kwargs):
        idx = visit_counter["n"]
        t = time.perf_counter()
        out = orig_layer_call(self, hidden_states, block_states, **kwargs)
        mx.eval([o for o in out if isinstance(o, mx.array)])
        _record("visit", time.perf_counter() - t)
        vt = type(self).__name__
        visit_type_time[vt] = visit_type_time.get(vt, 0.0) + (time.perf_counter() - t)
        visit_counter["n"] = idx + 1
        return out
    L.DecoderLayer.__call__ = layer_call

    # --- sub-section patches ---
    patch_class(L.SlidingDecoderLayer, "_self_attention", "self_attn")
    patch_class(L.FullDecoderLayer, "_self_attention", "self_attn")
    patch_class(L.Attention, "_attend", "attend")
    patch_class(L.Attention, "_attention", "sdpa")
    patch_class(L.TopKRouter, "__call__", "router")
    patch_class(L.Experts, "__call__", "experts")
    patch_class(L.ShortConvolution, "__call__", "convs")
    patch_class(L.DynamicShortConvolution, "__call__", "convs")
    patch_class(L.MessageGate, "__call__", "msggate")
    patch_class(L.BlockAttentionResidual, "__call__", "block_attn_res")
    patch_class(L, "unweighted_rms_norm", "norms")

    # RMSNorm modules used by the model
    orig_rms_call = nn.RMSNorm.__call__
    def rms_wrapper(self, x):
        t = time.perf_counter()
        out = orig_rms_call(self, x)
        mx.eval(out)
        _record("norms", time.perf_counter() - t)
        return out
    nn.RMSNorm.__call__ = rms_wrapper

    # --- final input + norm + lm_head ---
    orig_final = text_model.final_input
    def final_wrapper(block_states, partial):
        t = time.perf_counter()
        out = orig_final(block_states, partial)
        mx.eval(out)
        _record("final", time.perf_counter() - t)
        return out
    text_model.final_input = final_wrapper

    orig_norm = text_model.norm
    def norm_wrapper(x):
        t = time.perf_counter()
        out = orig_norm(x)
        mx.eval(out)
        _record("norms", time.perf_counter() - t)
        return out
    text_model.norm = norm_wrapper

    orig_lm = model.lm_head
    def lm_wrapper(x):
        t = time.perf_counter()
        out = orig_lm(x)
        mx.eval(out)
        _record("lm_head", time.perf_counter() - t)
        return out
    model.lm_head = lm_wrapper

    def prefill():
        cache = model.make_cache()
        hidden = text_model(tokens, cache=cache)
        return hidden, cache

    # warm-up
    hidden, cache = prefill()
    mx.eval(hidden)

    # reset
    timings = {}
    visit_type_time = {}
    visit_counter["n"] = 0
    total_start = time.perf_counter()
    hidden, cache = prefill()
    total = time.perf_counter() - total_start

    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    softcap = text_model.args.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : text_model.args.unpadded_vocab_size]
    mx.eval(logits)
    first = int(mx.argmax(logits[0, -1]).item())

    total_all = total
    print(json.dumps({
        "prompt_tokens": n_prompt,
        "visits": visit_counter["n"],
        "total_s": round(total_all, 3),
        "sections": {k: round(v, 4) for k, v in timings.items()},
        "visits_by_type": {k: round(v, 4) for k, v in visit_type_time.items()},
        "decode_first_token": first,
    }, indent=2))


if __name__ == "__main__":
    main()
