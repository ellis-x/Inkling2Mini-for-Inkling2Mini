#!/Users/Shared/inkling2/py/bin/python
"""Unit-test the NAX prefill attention paths against the default path.

Runs one real prefill of the dev prompt, captures every visit's inputs, then
re-derives them (same clips/RMS/tau) and compares:
  - default   (engine's simdgroup relative_attention, bf16)
  - python    (vendored inkling-mlx relative_attention_nax, NAX SDPA)
  - native    (vendored libinkling_flash_attn.dylib zero-mask NAX flash)

Usage: dev/gpu_lock.py -- dev/test_prefill_attn_nax.py [--window-offset N]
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
from mlx_lm.models.inkling2.kernels import relative_attention

from inkling_mlx.attention_nax import relative_attention_nax
from inkling_mlx.flash_attn_native import relative_attention_nax_native, _get_flash_attn_lib

MODEL = "/Users/Shared/inkling2/model-stage"


def main():
    model, _ = load_model(Path(MODEL))
    model.eval()

    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    prompt = p["tokens"]
    n_prompt = len(prompt)
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    text_model = model.model.language_model

    captured = []

    _orig_attend = L.Attention._attend

    def _capture(self, hidden_states, query_states, key_states, value_states,
                 relative_states, cache, tau=None):
        captured.append(
            dict(
                self=self,
                hidden_states=hidden_states,
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                relative_states=relative_states,
                tau=tau,
            )
        )
        return _orig_attend(self, hidden_states, query_states, key_states,
                            value_states, relative_states, cache, tau)

    L.Attention._attend = _capture

    # Warm up + one full real prefill with captures.
    try:
        hidden = text_model(tokens, cache=model.make_cache())
        mx.eval(hidden)
        captured.clear()
        hidden = text_model(tokens, cache=model.make_cache())
        mx.eval(hidden)
    finally:
        L.Attention._attend = _orig_attend

    print(f"prompt tokens: {n_prompt}  visits captured: {len(captured)}")

    rel_proj_t_cache = {}
    rel_proj_cache = {}

    def rel_proj_t_of(self):
        key = id(self)
        t = rel_proj_t_cache.get(key)
        if t is None:
            t = mx.contiguous(self.rel_logits_proj.proj.T.astype(mx.bfloat16))
            rel_proj_t_cache[key] = t
        return t

    def rel_proj_of(self):
        key = id(self)
        t = rel_proj_cache.get(key)
        if t is None:
            t = mx.contiguous(self.rel_logits_proj.proj.astype(mx.bfloat16))
            rel_proj_cache[key] = t
        return t

    rows = []
    for i, c in enumerate(captured):
        self = c["self"]
        hs = c["hidden_states"]
        B, L_, _ = hs.shape
        sinks = self.sink_proj(hs)

        q = c["query_states"].reshape(B, L_, self.num_heads, -1)
        k = c["key_states"].reshape(B, L_, self.num_key_value_heads, -1)
        v = c["value_states"].reshape(B, L_, self.num_key_value_heads, -1)
        r = c["relative_states"].reshape(B, L_, self.num_heads, -1)

        q = self.q_l2_clip(q)
        k = self.k_l2_clip(k)
        v = L.unweighted_rms_norm(v.astype(mx.float32), self.eps).astype(v.dtype)
        r = self.rel_l2_clip(r)
        tau = c["tau"]
        if tau is not None:
            q = (q.astype(mx.float32) * tau).astype(q.dtype)
            r = (r.astype(mx.float32) * tau).astype(r.dtype)

        qs = mx.contiguous(q.transpose(0, 2, 1, 3))
        ks = mx.contiguous(k.transpose(0, 2, 1, 3))
        vs = mx.contiguous(v.transpose(0, 2, 1, 3))
        r_vec = mx.contiguous(r)
        sinks_c = mx.contiguous(sinks)

        window = self.sliding_window
        S = L_
        key_start = mx.zeros((B,), dtype=mx.int32)

        # --- default path (engine simdgroup kernel, bf16) ---
        rel_tbl = self.rel_logits_proj(r)  # (B, L, Hq, R)
        out_default = relative_attention(
            qs, ks, vs, rel_tbl, sinks_c,
            scale=self.scaling, window=window, key_start=key_start,
        )
        # --- pure-Python NAX ---
        out_python = relative_attention_nax(
            qs, ks, vs, r_vec, rel_proj_t_of(self), sinks_c,
            scale=self.scaling, window=window, key_start=key_start,
            rel_proj=rel_proj_of(self),
        )
        # --- native NAX ---
        out_native = relative_attention_nax_native(
            qs, ks, vs, r_vec, rel_proj_t_of(self), sinks_c,
            scale=self.scaling, window=window, key_start=key_start,
        )
        mx.eval(out_default, out_python, out_native)

        def _err(a, b):
            if a is None or b is None:
                return None
            d = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
            return float(mx.max(d).item()), float(mx.mean(d).item())

        e = _err(out_python, out_default)
        mn_py_max, mn_py_mean = (e[0], e[1]) if e else (None, None)
        e2 = _err(out_native, out_default)
        mn_na_max, mn_na_mean = (e2[0], e2[1]) if e2 else (None, None)

        rows.append(dict(
            visit=i,
            layer_type="sliding" if window else "full",
            sliding=bool(window),
            n_heads=self.num_heads,
            head_dim=self.head_dim,
            sliding_window=window,
            l=L_, s=S,
            py_max=mn_py_max, py_mean=mn_py_mean,
            na_max=mn_na_max, na_mean=mn_na_mean,
            native_out=out_native is not None,
        ))

        if i % 12 == 0 or i == len(captured) - 1:
            print(f"visit {i:2d} ({rows[-1]['layer_type']}) py_max={mn_py_max} nat_max={mn_na_max}")

    print("\n=== per-visit max-diff vs default (bf16) ===")
    print(f"{'vis':>3} {'type':>8} {'py_max':>10} {'py_mean':>10} {'na_max':>10} {'na_mean':>10}")
    py_maxs, na_maxs = [], []
    for r in rows:
        print(f"{r['visit']:>3} {r['layer_type']:>8} "
              f"{r['py_max']!s:>10} {r['py_mean']!s:>10} "
              f"{r['na_max']!s:>10} {r['na_mean']!s:>10}")
        if r["py_max"] is not None:
            py_maxs.append(r["py_max"])
        if r["na_max"] is not None:
            na_maxs.append(r["na_max"])

    def fmt(vals):
        if not vals:
            return "n/a"
        return f"max={max(vals):.4f} mean={sum(vals)/len(vals):.4f}"

    print(f"\npython NAX: {fmt(py_maxs)}   native NAX: {fmt(na_maxs)}")
    native_ok = sum(1 for r in rows if r["native_out"])
    print(f"native succeeded on {native_ok}/{len(rows)} visits")

    print("\n=== sliding vs full ===")
    for kind in ("sliding", "full"):
        sel = [r for r in rows if r["layer_type"] == kind]
        pm = [r["py_max"] for r in sel if r["py_max"] is not None]
        nm = [r["na_max"] for r in sel if r["na_max"] is not None]
        print(f"{kind:>8}: py max_diff={max(pm) if pm else 'n/a'} "
              f"native max_diff={max(nm) if nm else 'n/a'}")


if __name__ == "__main__":
    main()
