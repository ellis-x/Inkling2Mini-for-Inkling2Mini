#!/Users/Shared/inkling2/py/bin/python
"""Time default vs python-NAX vs native-NAX prefill attention on real visits."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model
import mlx_lm.models.inkling2.layers as L
from mlx_lm.models.inkling2.kernels import relative_attention
from inkling_mlx.attention_nax import relative_attention_nax
from inkling_mlx.flash_attn_native import relative_attention_nax_native

MODEL = "/Users/Shared/inkling2/model-stage"


def time_call(fn, iters=30, warmup=5):
    for _ in range(warmup):
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    return (time.perf_counter() - t0) / iters * 1000


def main():
    model, _ = load_model(Path(MODEL))
    model.eval()
    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    prompt = p["tokens"]
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    text_model = model.model.language_model

    captured = []
    _orig_attend = L.Attention._attend

    def _capture(self, hidden_states, query_states, key_states, value_states,
                 relative_states, cache, tau=None):
        captured.append(dict(self=self, hidden_states=hidden_states,
                             query_states=query_states, key_states=key_states,
                             value_states=value_states, relative_states=relative_states, tau=tau))
        return _orig_attend(self, hidden_states, query_states, key_states,
                            value_states, relative_states, cache, tau)

    L.Attention._attend = _capture
    hidden = text_model(tokens, cache=model.make_cache())
    mx.eval(hidden)
    L.Attention._attend = _orig_attend

    rel_t, rel_p = {}, {}
    def rt(self):
        key = id(self)
        if key not in rel_t:
            rel_t[key] = mx.contiguous(self.rel_logits_proj.proj.T.astype(mx.bfloat16))
        return rel_t[key]
    def rp(self):
        key = id(self)
        if key not in rel_p:
            rel_p[key] = mx.contiguous(self.rel_logits_proj.proj.astype(mx.bfloat16))
        return rel_p[key]

    results = []
    for i, c in enumerate(captured):
        self = c["self"]
        hs = c["hidden_states"]
        B, Lvl, _ = hs.shape
        sinks = mx.contiguous(self.sink_proj(hs))
        q = c["query_states"].reshape(B, Lvl, self.num_heads, -1)
        k = c["key_states"].reshape(B, Lvl, self.num_key_value_heads, -1)
        v = c["value_states"].reshape(B, Lvl, self.num_key_value_heads, -1)
        r = c["relative_states"].reshape(B, Lvl, self.num_heads, -1)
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
        window = self.sliding_window
        S = Lvl
        key_start = mx.zeros((B,), dtype=mx.int32)
        sinks_c = mx.contiguous(sinks)
        rel_tbl = self.rel_logits_proj(r)

        def default_call():
            return relative_attention(qs, ks, vs, rel_tbl, sinks_c,
                                      scale=self.scaling, window=window, key_start=key_start)

        def python_call():
            return relative_attention_nax(qs, ks, vs, r_vec, rt(self), sinks_c,
                                          scale=self.scaling, window=window,
                                          key_start=key_start, rel_proj=rp(self))

        def native_call():
            return relative_attention_nax_native(qs, ks, vs, r_vec, rt(self), sinks_c,
                                                 scale=self.scaling, window=window,
                                                 key_start=key_start)

        mx.eval(default_call(), python_call(), native_call())
        d = time_call(default_call)
        py = time_call(python_call)
        nat = time_call(native_call)
        results.append(dict(visit=i, sliding=bool(window), default=d, python=py, native=nat))
        print(f"vis {i:2d} {'sliding' if window else 'full':>7} default={d:.3f}ms python={py:.3f}ms native={nat:.3f}ms")

    tot = {}
    for kind in ("sliding", "full"):
        sel = [r for r in results if (bool(r["sliding"]) == (kind == "sliding"))]
        d = sum(r["default"] for r in sel) / len(sel)
        py = sum(r["python"] for r in sel) / len(sel)
        nat = sum(r["native"] for r in sel) / len(sel)
        tot[kind] = (d, py, nat)
        print(f"\n{kind}: default={d:.3f}ms python={py:.3f}ms native={nat:.3f}ms  n={len(sel)}")

    overall_d = sum(r["default"] for r in results)
    overall_py = sum(r["python"] for r in results)
    overall_nat = sum(r["native"] for r in results)
    print(f"\nTOTAL 48 visits: default={overall_d:.1f}ms python={overall_py:.1f}ms native={overall_nat:.1f}ms")

if __name__ == "__main__":
    main()
