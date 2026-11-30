#!/Users/Shared/inkling2/py/bin/python
"""Time a compiled flat decode step over L = 1..8 rows (speculative verify cost).

Proves the per-row cost curve for the verify step of an L-row speculative path.
Same machinery as engine/faststep.py, but the input token block is (1, L) and
the shims write L slots.

Usage: dev/gpu_lock.py -- dev/bench_lrows.py [L1 L2 ...]
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model

import quant_attn
import faststep
from faststep import (
    _RingKVShim, _GlobalKVShim, _FlatConvShim, _extract_flat_state, _default_capacity,
    _visit_plans,
)
from mlx_lm.models.cache import CacheList

MODEL = "/Users/Shared/inkling2/model-stage"


class _RingKVShimL(_RingKVShim):
    def update_and_fetch(self, keys, values):
        L = keys.shape[2]
        cursor = mx.where(self._idx >= self.max_size, mx.zeros_like(self._idx), self._idx)
        pos = (cursor + mx.arange(L)) % self.max_size
        cidx = mx.broadcast_to(pos.reshape(1, 1, L, 1), (1, self.heads, L, 1))
        self.keys = mx.put_along_axis(self.keys, cidx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, cidx, values, axis=2)
        self.offset = self.offset + L
        self._idx = cursor + L
        return self.keys, self.values


class _GlobalKVShimL(_GlobalKVShim):
    def update_and_fetch(self, keys, values):
        L = keys.shape[2]
        cursor = mx.where(self._idx >= self.capacity, mx.zeros_like(self._idx), self._idx)
        pos = cursor + mx.arange(L)
        cidx = mx.broadcast_to(pos.reshape(1, 1, L, 1), (1, self.heads, L, 1))
        self.keys = mx.put_along_axis(self.keys, cidx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, cidx, values, axis=2)
        self.offset = self.offset + L
        self._idx = cursor + L
        return self.keys, self.values


def build_step_l(model, capacity, window, ring_full, L):
    text_model = model.model.language_model
    visits = text_model.layer_visits
    n_visits = len(visits)
    plans, sliding_idx = _visit_plans(text_model)
    sliding_set = set(sliding_idx)
    sliding_ids = {i: j for j, i in enumerate(sliding_idx)}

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
                shim = _RingKVShimL(size, heads, dim,
                                    kv_flat[2 * i], kv_flat[2 * i + 1],
                                    off, idx_flat[sliding_ids[i]])
                shim._flat_kv = True
                shim._shared_distance = distance
                shim._ring_full = ring_full
            else:
                shim = _GlobalKVShimL(capacity, heads, dim,
                                      kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
                shim._flat_kv = True
                shim._flat_layout = True
            conv = _FlatConvShim([conv_flat[4 * i + j] for j in range(4)])
            caches.append(CacheList(shim, conv))

        hidden = text_model(tokens, cache=caches)

        logits = lm_head(hidden)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :unpadded]
        next_token = mx.argmax(logits[0], axis=-1).astype(mx.int32)

        new_kv = []
        new_conv = []
        new_off = []
        new_idx = []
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


def load_once():
    model, _ = load_model(Path(MODEL))
    model.eval()
    faststep._SRC_CACHE.clear()
    quant_attn.quantize_attention(model, bits=8, group_size=64)
    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    prompt = p["tokens"]
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    cache = model.make_cache()
    hidden = model.model.language_model(tokens, cache=cache)
    logits = model.lm_head(hidden[:, -1:, :])
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    return model, cache


def median_ms(fn, iters):
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


def main():
    L_list = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 6, 8]
    model, cache = load_once()
    text_model = model.model.language_model
    capacity = 2304  # prompt(2224) + slack, fine
    window = 1024
    ring_full = True
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
        text_model, cache, capacity, window
    )
    first_idx = sliding_idx[0]

    for L in L_list:
        tokens = mx.zeros((1, L), dtype=mx.int32)
        iters = 30
        compiled = build_step_l(model, capacity, window, ring_full, L)
        state = dict(kv=kv_flat, conv=conv_flat, off=off_flat, idx=idx_flat)

        def step():
            nonlocal state
            next_token, kv_new, conv_new, off_new, idx_new = compiled(
                tokens, state["kv"], state["conv"], state["off"], state["idx"]
            )
            state = dict(kv=kv_new, conv=conv_new, off=off_new, idx=idx_new)
            return next_token

        # warmup
        for _ in range(5):
            t = step()
        mx.eval(t)
        # pipelined timing: enqueue N steps, sync once, divide.
        t0 = time.perf_counter()
        for _ in range(iters):
            next_token, kv_new, conv_new, off_new, idx_new = compiled(
                tokens, state["kv"], state["conv"], state["off"], state["idx"]
            )
            state = dict(kv=kv_new, conv=conv_new, off=off_new, idx=idx_new)
        mx.eval(next_token)
        elapsed = time.perf_counter() - t0
        med = elapsed / iters * 1000
        print(f"L={L}: median(pipe) {med:.1f} ms  ({med / max(1, L):.1f} ms/row)", flush=True)


if __name__ == "__main__":
    main()
