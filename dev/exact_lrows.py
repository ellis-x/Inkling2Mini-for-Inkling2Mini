#!/Users/Shared/inkling2/py/bin/python
"""Check per-row exactness of the L-row flat step vs the L=1 chain.

For N blocks: clone flat state, run the L=1 chain (4 steps) and the L=4 step
(1 call) over the same block of tokens from the same starting state. Compare,
per row r: max abs logit diff, argmax agreement, KV/conv state agreement.

Usage: dev/gpu_lock.py -- dev/exact_lrows.py [N] [L]
"""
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
from faststep import (
    _RingKVShim, _GlobalKVShim, _FlatConvShim, _extract_flat_state, _visit_plans,
)
from bench_lrows import _RingKVShimL, _GlobalKVShimL
from mlx_lm.models.cache import CacheList

MODEL = "/Users/Shared/inkling2/model-stage"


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
    first = int(mx.argmax(logits[0, -1]).item())
    return model, cache, first


def build_step(model, capacity, window, ring_full, L, with_logits=True):
    """Compiled flat step for L rows; returns next_tokens (L,), kv/conv/off/idx, logits (1,L,vocab)."""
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
                if L == 1:
                    shim = _RingKVShim(size, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, idx_flat[sliding_ids[i]])
                else:
                    shim = _RingKVShimL(size, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, idx_flat[sliding_ids[i]])
                shim._flat_kv = True
                shim._shared_distance = distance
                shim._ring_full = ring_full
            else:
                if L == 1:
                    shim = _GlobalKVShim(capacity, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
                else:
                    shim = _GlobalKVShimL(capacity, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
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
        return next_token, new_kv, new_conv, new_off, new_idx, logits

    return mx.compile(step_fn)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    model, cache, first_token = load_once()
    text_model = model.model.language_model
    capacity, window = 2304, 1024
    ring_full = True
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
        text_model, cache, capacity, window
    )
    L1 = build_step(model, capacity, window, ring_full, 1)
    LL = build_step(model, capacity, window, ring_full, L)

    state = dict(kv=kv_flat, conv=conv_flat, off=off_flat, idx=idx_flat)
    cur_tok = first_token
    rows = 0
    max_logit_diff = 0.0
    max_state_diff = 0.0
    arg_agree = 0
    kv_agree_tokens = 0
    t0 = time.time()

    def clone(s):
        return dict(kv=list(s["kv"]), conv=list(s["conv"]), off=list(s["off"]), idx=list(s["idx"]))

    for it in range(N):
        state_L4 = clone(state)
        # L=1 chain over the block
        s = clone(state)
        chain_logits, chain_toks = [], [cur_tok]
        tok = cur_tok
        for r in range(L):
            tok_arr = mx.array([tok], dtype=mx.int32)[None]
            next_token, kv, conv, off, idx, logits = L1(tok_arr, s["kv"], s["conv"], s["off"], s["idx"])
            mx.eval(next_token, logits)
            chain_logits.append(logits)
            tok = int(next_token[0].item())
            s = dict(kv=kv, conv=conv, off=off, idx=idx)
            chain_toks.append(tok)
        block = chain_toks[:L]  # the greedy chain: block = [t1, t2, t3, t4]
        # L=4 step
        tokens_arr = mx.array(block, dtype=mx.int32)[None]
        next_token4, kv4, conv4, off4, idx4, logits4 = LL(tokens_arr, state_L4["kv"], state_L4["conv"], state_L4["off"], state_L4["idx"])
        mx.eval(next_token4, logits4)
        for r in range(L):
            logit_diff = mx.max(mx.abs(logits4[0, r].astype(mx.float32) - chain_logits[r][0, -1].astype(mx.float32))).item()
            max_logit_diff = max(max_logit_diff, logit_diff)
            if int(next_token4[r].item()) == chain_toks[r + 1]:
                arg_agree += 1
            if logit_diff == 0.0:
                kv_agree_tokens += 1
        # state agreement (kv final)
        for a, b in zip(s["kv"], kv4):
            d = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
            max_state_diff = max(max_state_diff, d)
        state = s
        cur_tok = chain_toks[L]
        rows += L
        if it % 100 == 0:
            print(f"  it={it} elapsed={time.time()-t0:.0f}s max_logit_diff={max_logit_diff:.3e}", flush=True)

    total = N * L
    print(f"\nrows={rows} blocks={N}")
    print(f"max abs logit diff per row: {max_logit_diff:.6f}")
    print(f"argmax agreement: {arg_agree}/{N*L} = {arg_agree/(N*L):.6f}")
    print(f"max abs kv state diff after block: {max_state_diff:.6f}")
    print(f"total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
