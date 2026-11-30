#!/Users/Shared/inkling2/py/bin/python
"""Median-of-N timing for the flat compiled decode step: default vs vendored kernel.

Usage: dev/gpu_lock.py -- dev/bench_m1.py [--expert-part]
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
import mlx_lm.models.inkling2.layers as L
import faststep
from faststep import _RingKVShim, _GlobalKVShim, _FlatConvShim, _extract_flat_state, _default_capacity
from mlx_lm.models.cache import CacheList

MODEL = "/Users/Shared/inkling2/model-stage"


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


def build_step(model, capacity, window, skip_mlp=False):
    text_model = model.model.language_model
    visits = text_model.layer_visits
    n_visits = len(visits)
    plans, sliding_idx = faststep._visit_plans(text_model)
    sliding_set = set(sliding_idx)
    sliding_ids = {i: j for j, i in enumerate(sliding_idx)}
    unpadded = model.args.text.unpadded_vocab_size
    softcap = model.args.text.final_logit_softcapping
    lm_head = model.lm_head

    def step_fn(token, kv_flat, conv_flat, off_flat, idx_flat):
        distance = None
        if sliding_idx:
            win = plans[sliding_idx[0]][3]
            first_idx = idx_flat[sliding_ids[sliding_idx[0]]]
            post = mx.where(first_idx >= win, mx.zeros_like(first_idx), first_idx) + 1
            distance = win - 1 - ((mx.arange(win) - post) % win)
        caches = []
        for i in range(n_visits):
            kind, heads, dim, size = plans[i]
            off = off_flat[i]
            if kind == "ring":
                shim = _RingKVShim(size, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, idx_flat[sliding_ids[i]])
                shim._flat_kv = True
                shim._shared_distance = distance
            else:
                shim = _GlobalKVShim(capacity, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
                shim._flat_kv = True
                shim._flat_layout = True
            conv = _FlatConvShim([conv_flat[4 * i + j] for j in range(4)])
            caches.append(CacheList(shim, conv))
        hidden = text_model(token[None], cache=caches)
        logits = lm_head(hidden)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :unpadded]
        next_token = mx.argmax(logits[0, -1], axis=-1).astype(mx.int32)
        new_kv, new_conv, new_off, new_idx = [], [], [], []
        for i in range(n_visits):
            kv = caches[i][0]
            conv = caches[i][1]
            new_kv.append(kv.keys)
            new_kv.append(kv.values)
            new_off.append(kv.offset)
            if i in sliding_set:
                new_idx.append(kv._idx)
            for s in conv.cache:
                new_conv.append(s)
        return next_token, new_kv, new_conv, new_off, new_idx

    return mx.compile(step_fn)


def time_step(model, cache, first, capacity, skip_mlp=False, steps=30, warmup=5):
    kv_flat, conv_flat, off_flat, idx_flat, _ = _extract_flat_state(
        model.model.language_model, cache, capacity, 1024
    )
    if skip_mlp:
        orig = L.SparseMoeBlock.__call__
        L.SparseMoeBlock.__call__ = lambda self, hs: hs + 0.0
    try:
        compiled = build_step(model, capacity, 1024, skip_mlp)
        tok = mx.array([first], dtype=mx.int32)
        for _ in range(warmup):
            raw = compiled(tok, kv_flat, conv_flat, off_flat, idx_flat)
            tok = mx.array([int(raw[0].item())], dtype=mx.int32)
        ts = []
        for _ in range(steps):
            t = time.perf_counter()
            raw = compiled(tok, kv_flat, conv_flat, off_flat, idx_flat)
            mx.eval(raw)
            ts.append(time.perf_counter() - t)
            tok = mx.array([int(raw[0].item())], dtype=mx.int32)
        return sorted(ts)[len(ts) // 2] * 1000
    finally:
        if skip_mlp:
            L.SparseMoeBlock.__call__ = orig


def main():
    model, cache, first = load()
    capacity = _default_capacity(2224, 128)

    default_ms = time_step(model, cache, first, capacity)
    default_mlp_ms = time_step(model, cache, first, capacity, skip_mlp=True)
    print(f"default        full step : {default_ms:7.2f} ms")
    print(f"default        no-mlp    : {default_mlp_ms:7.2f} ms")
    print(f"default        mlp est   : {default_ms - default_mlp_ms:7.2f} ms")

    os.environ['ENGINE_MOE_M1'] = '1'
    import moe_m1
    armed = moe_m1.patch()
    print(f'patch armed: {armed}')
    try:
        k_ms = time_step(model, cache, first, capacity)
        k_mlp_ms = time_step(model, cache, first, capacity, skip_mlp=True)
        print(f"kernel         full step : {k_ms:7.2f} ms")
        print(f"kernel         no-mlp    : {k_mlp_ms:7.2f} ms")
        print(f"kernel         mlp est   : {k_ms - k_mlp_ms:7.2f} ms")
        print(f"delta full: {(k_ms - default_ms):+7.2f} ms/step ({100 * (default_ms - k_ms) / default_ms:+.1f}%)")
    finally:
        moe_m1.unpatch()


if __name__ == "__main__":
    main()
