#!/Users/Shared/inkling2/py/bin/python
"""Per-section timing of the flat compiled decode step (in-process).

Builds the same traced graph as engine/faststep.py with optional sections skipped.
To keep the rest of the graph alive even when lm_head is skipped, the hidden state
is added as an extra output (sum). Timing is synchrony-timed per step.

Usage: dev/gpu_lock.py -- dev/prof_steps.py [variant ...]
Variants: full, lm_head, attention, mlp, convs, norms, argmax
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
    import os
    if os.environ.get("ENGINE_ATTN_QUANT", "1") != "0":
        import quant_attn
        quant_attn.quantize_attention(model, bits=int(os.environ.get("ENGINE_ATTN_BITS","8")), group_size=int(os.environ.get("ENGINE_ATTN_GROUP","64")))
        print("  quantized for profiling", flush=True)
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


def build_step(model, capacity, window, skip=set()):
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
        caches = []
        for i in range(n_visits):
            kind, heads, dim, size = plans[i]
            off = off_flat[i]
            if kind == "ring":
                shim = _RingKVShim(size, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, idx_flat[sliding_ids[i]])
            else:
                shim = _GlobalKVShim(capacity, heads, dim, kv_flat[2 * i], kv_flat[2 * i + 1], off, off)
            conv = _FlatConvShim([conv_flat[4 * i + j] for j in range(4)])
            caches.append(CacheList(shim, conv))

        hidden = text_model(token[None], cache=caches)

        if "lm_head" in skip:
            logits = mx.zeros((1, 1, unpadded), dtype=mx.bfloat16)
        else:
            logits = lm_head(hidden)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :unpadded]
        if "argmax" in skip:
            next_token = mx.array(0, dtype=mx.int32)
        else:
            next_token = mx.argmax(logits[0, -1], axis=-1)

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
        return next_token, new_kv, new_conv, new_off, new_idx, hidden.sum()

    return mx.compile(step_fn)


def main():
    variants = sys.argv[1:] or ["full", "lm_head", "attention", "mlp", "convs", "norms", "argmax"]
    skip_map = {
        "full": set(),
        "lm_head": {"lm_head"},
        "argmax": {"argmax"},
        "attention": {"attention"},
        "mlp": {"mlp"},
        "convs": {"convs"},
        "norms": {"norms"},
        "router": {"router"},
        "embed": {"embed"},
        "msggate": {"message_gates"},
        "skeleton": {"attention", "mlp", "convs", "norms", "router", "embed", "message_gates"},
        "final_input": {"final_input"},
        "l2clip": {"l2clip"},
        "all_linears": {"all_linears"},
        "no_qmat": {"no_qmat"},
    }

    model, cache, first = load()
    capacity = _default_capacity(2224, 128)
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
        model.model.language_model, cache, capacity, 1024
    )

    patches_to_restore = []

    for v in variants:
        # apply patches BEFORE tracing
        orig_attn = L.Attention._attention
        orig_mlp = L.SparseMoeBlock.__call__
        orig_conv = L.ShortConvolution.__call__
        orig_wn = L.unweighted_rms_norm
        orig_router = L.TopKRouter.__call__
        orig_bar = L.BlockAttentionResidual.__call__
        orig_l2 = L._l2_clip
        orig_msggate = L.MessageGate.__call__
        orig_matrix = mx.matmul
        orig_mm = mx.matmul
        if "attention" in skip_map[v]:
            def fake_attn(self, q, k, v2, pb, sinks, cache):
                return q.transpose(0, 2, 1, 3) + 0.0
            L.Attention._attention = fake_attn
        if "mlp" in skip_map[v]:
            L.SparseMoeBlock.__call__ = lambda self, hidden_states: hidden_states + 0.0
        if "convs" in skip_map[v]:
            def fake_conv(self, hidden_states, conv_state, conv_mask):
                out = hidden_states + 0.0
                window = mx.concatenate([hidden_states, hidden_states, hidden_states], axis=1)
                return out, window
            L.ShortConvolution.__call__ = fake_conv
        if "norms" in skip_map[v]:
            L.unweighted_rms_norm = lambda x, eps=1e-6: x
        if "router" in skip_map[v]:
            L.TopKRouter.__call__ = lambda self, hidden_states: (
                mx.zeros((1, 1, self.top_k), dtype=mx.int32),
                mx.ones((1, 1, self.top_k), dtype=mx.float32),
            )
        if "embed" in skip_map[v]:
            # patch the TextModel embed with a cheap one (keeps the path alive)
            class _FakeEmbed:
                def __init__(self, real_embed):
                    self._real_embed = real_embed
                def __call__(self, inputs):
                    return mx.ones((1, 1, 2304), dtype=mx.bfloat16)
            orig_embed = model.model.language_model.embed
            model.model.language_model.embed = _FakeEmbed(orig_embed)
            patches_to_restore.append((model.model.language_model, "embed", orig_embed))
        if "final_input" in skip_map[v]:
            def _bar_identity(self, block, partial):
                q = self.query.shape[0] if self.query is not None else 1
                return mx.broadcast_to(partial[None], (1, 1, q, partial.shape[-1]))
            L.BlockAttentionResidual.__call__ = _bar_identity
        if "l2clip" in skip_map[v]:
            L._l2_clip = lambda hidden_states, scale, threshold: hidden_states
        if "message_gates" in skip_map[v]:
            L.MessageGate.__call__ = lambda self, hidden_states, message: hidden_states + message + 0.0
        if "all_linears" in skip_map[v]:
            # Skip only lm_head, keeping the model path intact
            model.lm_head.__call__ = lambda x: mx.zeros((1, 1, model.args.text.unpadded_vocab_size), dtype=mx.bfloat16)
        if "no_qmat" in skip_map[v]:
            orig_mm = mx.matmul
            def fake_mm(a, b):
                if a.shape[:-1] == (1, 1, 2304) and b.shape[-1] == 2304 and b.shape[0] > 5000:
                    return mx.zeros((1, 1, b.shape[0]), dtype=mx.bfloat16)
                return orig_mm(a, b)
            mx.matmul = fake_mm
        try:
            compiled = build_step(model, capacity, 1024, skip_map[v])
            tok = mx.array([first], dtype=mx.int32)
            # warm
            for _ in range(3):
                raw = compiled(tok, kv_flat, conv_flat, off_flat, idx_flat)
                tok = mx.array([int(raw[0].item())], dtype=mx.int32)
            ts = []
            for i in range(25):
                t = time.perf_counter()
                raw = compiled(tok, kv_flat, conv_flat, off_flat, idx_flat)
                mx.eval(raw)
                tok = mx.array([int(raw[0].item())], dtype=mx.int32)
                ts.append(time.perf_counter() - t)
            mean_ms = sum(ts) / len(ts) * 1000
            print(f"{v:12s} {mean_ms:8.2f} ms/step")
        finally:
            L.Attention._attention = orig_attn
            L.SparseMoeBlock.__call__ = orig_mlp
            L.ShortConvolution.__call__ = orig_conv
            L.unweighted_rms_norm = orig_wn
            for o, name, orig in patches_to_restore:
                setattr(o, name, orig)
            patches_to_restore.clear()
            if "router" in skip_map[v]:
                L.TopKRouter.__call__ = orig_router
            if "final_input" in skip_map[v]:
                L.BlockAttentionResidual.__call__ = orig_bar
            if "l2clip" in skip_map[v]:
                L._l2_clip = orig_l2
            if "all_linears" in skip_map[v] or "no_qmat" in skip_map[v]:
                mx.matmul = orig_matrix if "all_linears" in skip_map[v] else orig_mm
            L.TopKRouter.__call__ = orig_router
            L.BlockAttentionResidual.__call__ = orig_bar
            L.MessageGate.__call__ = orig_msggate


if __name__ == "__main__":
    main()
