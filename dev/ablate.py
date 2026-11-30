#!/Users/Shared/inkling2/py/bin/python
"""Ablate compiled L-row step components (timing probes, non-semantic)."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "dev"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model

import quant_attn
import faststep
from faststep import _FlatConvShim, _extract_flat_state, _visit_plans, FlatSession
from bench_lrows import _RingKVShimL, _GlobalKVShimL
from mlx_lm.models.cache import CacheList

MODEL = "/Users/Shared/inkling2/model-stage"


def load_once():
    model, _ = load_model(Path(MODEL))
    model.eval()
    faststep._SRC_CACHE.clear()
    quant_attn.quantize_attention(model, bits=8, group_size=64)
    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    tokens = mx.array(p["tokens"], dtype=mx.int32)[None]
    cache = model.make_cache()
    hidden = model.model.language_model(tokens, cache=cache)
    return model, cache


def main():
    model, cache = load_once()
    text_model = model.model.language_model
    capacity, window = 2304, 1024
    ring_full = True
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
        text_model, cache, capacity, window)
    sliding_set = set(sliding_idx)
    sliding_ids = {i: j for j, i in enumerate(sliding_idx)}
    plans, _ = _visit_plans(text_model)
    n_visits = len(plans)

    def build(L, ablation):
        unpadded = model.args.text.unpadded_vocab_size
        softcap = model.args.text.final_logit_softcapping
        lm_head = model.lm_head

        def step_fn(tokens, kv_flat, conv_flat, off_flat, idx_flat):
            distance = None
            if sliding_idx:
                win = plans[sliding_idx[0]][3]
                first_idx = idx_flat[sliding_ids[sliding_idx[0]]]
                post = mx.where(first_idx >= win, mx.zeros_like(first_idx), first_idx) + L
                distance = win - 1 - ((mx.arange(win) - post) % win)
            caches = []
            for i in range(n_visits):
                kind, heads, dim, size = plans[i]
                off = off_flat[i]
                if kind == "ring":
                    shim = _RingKVShimL(size, heads, dim, kv_flat[2*i], kv_flat[2*i+1], off, idx_flat[sliding_ids[i]])
                    shim._flat_kv = True
                    shim._shared_distance = distance
                    shim._ring_full = ring_full
                else:
                    shim = _GlobalKVShimL(capacity, heads, dim, kv_flat[2*i], kv_flat[2*i+1], off, off)
                    shim._flat_kv = True
                    shim._flat_layout = True
                conv = _FlatConvShim([conv_flat[4*i+j] for j in range(4)])
                caches.append(CacheList(shim, conv))
            hidden = text_model(tokens, cache=caches)
            if ablation == "nolmhead":
                logits = mx.zeros((1, L, unpadded), hidden.dtype)
            else:
                logits = lm_head(hidden)
                logits = logits.astype(mx.float32)
                logits = mx.tanh(logits / softcap) * softcap
                logits = logits[..., :unpadded]
            next_token = mx.argmax(logits[0], axis=-1).astype(mx.int32)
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

    L_list = [2, 4]
    for L in L_list:
        for ablation in ["none", "nolmhead"]:
            compiled = build(L, ablation)
            tokens = mx.zeros((1, L), dtype=mx.int32)
            state = dict(kv=kv_flat, conv=conv_flat, off=off_flat, idx=idx_flat)
            def step():
                nonlocal state
                next_token, kv, conv, off, idx = compiled(tokens, state["kv"], state["conv"], state["off"], state["idx"])
                state = dict(kv=kv, conv=conv, off=off, idx=idx)
                return next_token
            for _ in range(8):
                t = step()
            mx.eval(t)
            iters = 30
            t0 = time.perf_counter()
            next_token = None
            next_token = None
            for _ in range(iters):
                next_token, kv, conv, off, idx = compiled(tokens, state["kv"], state["conv"], state["off"], state["idx"])
                state = dict(kv=kv, conv=conv, off=off, idx=idx)
            mx.eval(next_token, kv, conv, off, idx)
            elapsed = (time.perf_counter() - t0) / iters * 1000
            print(f"L={L} ablation={ablation}: {elapsed:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
