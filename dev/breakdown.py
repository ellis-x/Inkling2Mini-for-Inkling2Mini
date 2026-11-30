#!/Users/Shared/inkling2/py/bin/python
"""Break down one flat L-row step into components (eager timing)."""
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
from faststep import _FlatConvShim, _extract_flat_state, _visit_plans
from bench_lrows import _RingKVShimL, _GlobalKVShimL
from mlx_lm.models.cache import CacheList
import mlx_lm.models.inkling2.layers as L_mod
from mlx_lm.models.inkling2.kernels import relative_attention

MODEL = "/Users/Shared/inkling2/model-stage"
TIMES = {}
COUNTS = {}

def _bump(name, dt):
    TIMES[name] = TIMES.get(name, 0.0) + dt
    COUNTS[name] = COUNTS.get(name, 0) + 1

# -- attention dispatch timer (per call) ----------------------------------
_orig_attn = L_mod.Attention._attention
def _timed_attn(self, q, k, v, position_bias, sinks, cache):
    t0 = time.perf_counter()
    out = _orig_attn(self, q, k, v, position_bias, sinks, cache)
    mx.eval(out)
    _bump("attn", time.perf_counter() - t0)
    return out
L_mod.Attention._attention = _timed_attn

# -- relative_attention timer (the L>1 dispatch) ---------------------------
_orig_rel = relative_attention
def _timed_rel(*a, **k):
    t0 = time.perf_counter()
    out = _orig_rel(*a, **k)
    mx.eval(out)
    _bump("relative_attention", time.perf_counter() - t0)
    return out
L_mod.relative_attention = _timed_rel

# -- MLP timer --------------------------------------------------------------
_orig_mlp = L_mod.SparseMoeBlock.__call__
def _timed_mlp(self, hidden_states):
    t0 = time.perf_counter()
    out = _orig_mlp(self, hidden_states)
    mx.eval(out)
    _bump("mlp", time.perf_counter() - t0)
    return out
L_mod.SparseMoeBlock.__call__ = _timed_mlp

# -- short conv timer --------------------------------------------------------
_orig_conv = L_mod.ShortConvolution.__call__
def _timed_conv(self, hidden_states, conv_state, conv_mask):
    t0 = time.perf_counter()
    out = _orig_conv(self, hidden_states, conv_state, conv_mask)
    mx.eval(out[0])
    _bump("conv", time.perf_counter() - t0)
    return out
L_mod.ShortConvolution.__call__ = _timed_conv

# -- heads kernel prepare timer ---------------------------------------------
_orig_prep = L_mod._heads_kernel_prepare
def _timed_prep(*a, **k):
    t0 = time.perf_counter()
    out = _orig_prep(*a, **k)
    if out is not None:
        mx.eval(out[0])
    _bump("heads_prepare", time.perf_counter() - t0)
    return out
L_mod._heads_kernel_prepare = _timed_prep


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
    L_list = [int(x) for x in sys.argv[1:]] or [1, 2, 4]
    model, cache = load_once()
    text_model = model.model.language_model
    capacity, window = 2304, 1024
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
        text_model, cache, capacity, window
    )
    for L in L_list:
        TIMES.clear(); COUNTS.clear()
        first_idx = idx_flat[sliding_idx[0]]
        plans, sliding_set = _visit_plans(text_model)
        n_visits = len(plans)
        sliding_ids = {i: j for j, i in enumerate(sliding_idx)}
        win = plans[sliding_idx[0]][3]
        post = mx.where(first_idx >= win, mx.zeros_like(first_idx), first_idx) + L
        distance = win - 1 - ((mx.arange(win) - post) % win)
        tokens = mx.zeros((1, L), dtype=mx.int32)

        def assemble():
            caches = []
            for i in range(n_visits):
                kind, heads, dim, size = plans[i]
                off = off_flat[i]
                if kind == "ring":
                    shim = _RingKVShimL(size, heads, dim, kv_flat[2*i], kv_flat[2*i+1], off, idx_flat[sliding_ids[i]])
                    shim._flat_kv = True
                    shim._shared_distance = distance
                    shim._ring_full = True
                else:
                    shim = _GlobalKVShimL(capacity, heads, dim, kv_flat[2*i], kv_flat[2*i+1], off, off)
                    shim._flat_kv = True
                    shim._flat_layout = True
                conv = _FlatConvShim([conv_flat[4*i+j] for j in range(4)])
                caches.append(CacheList(shim, conv))
            return caches

        # warmup once
        caches = assemble()
        t = text_model(tokens, cache=caches)
        mx.eval(t)

        t0 = time.perf_counter()
        caches = assemble()
        t = text_model(tokens, cache=caches)
        logits = model.lm_head(t)
        softcap = model.args.text.final_logit_softcapping
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., : model.args.text.unpadded_vocab_size]
        next_token = mx.argmax(logits[0], axis=-1)
        mx.eval(next_token)
        total = time.perf_counter() - t0
        print(f"\n=== L={L}  eager total {total*1000:.1f} ms ===", flush=True)
        for name, t_ms in sorted(TIMES.items(), key=lambda x: -x[1]):
            print(f"  {name:20s} {t_ms*1000:8.1f} ms  x{COUNTS[name]}", flush=True)


if __name__ == "__main__":
    main()
