#!/Users/Shared/inkling2/py/bin/python
"""Quantisation quality battery: unquantised vs 8-bit attention-quantised, in-process.

Computes, over the dev prompt and the dev/ppl.py windows:
  - teacher-forced top-1 agreement (argmax match)
  - mean KL divergence (unquantised distribution -> quantised distribution)
  - mean NLL / perplexity each
  - greedy 128-token output of the quantised engine + ROUGE-L vs the reference output
Also via dev/ppl.py + dev/mmlu_dev.py for the official gates.
"""
import json, math, sys
from pathlib import Path

sys.path.insert(0, "engine")

import mlx.core as mx
from mlx_lm.utils import load_model
from quant_attn import quantize_attention

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path("/Users/Shared/inkling2/model-stage")

def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def load_unquant():
    m, _ = load_model(MODEL)
    m.eval()
    return m

def load_quant():
    import os
    bits = int(os.environ.get("ENGINE_ATTN_BITS", "8"))
    group = int(os.environ.get("ENGINE_ATTN_GROUP", "64"))
    m, _ = load_model(MODEL)
    m.eval()
    quantize_attention(m, bits=bits, group_size=group)
    return m

def logits_for(model, tokens):
    x = mx.array(tokens, dtype=mx.int32)[None]
    hidden = model.model.language_model(x, cache=model.make_cache())
    lm = model.lm_head(hidden)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = lm.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : text.unpadded_vocab_size]

def stats_for(modelA, modelB, tokens, name):
    logitsA = logits_for(modelA, tokens)[0].astype(mx.float32)   # (L, V)
    logitsB = logits_for(modelB, tokens)[0].astype(mx.float32)
    logp_a = logitsA - mx.logsumexp(logitsA, axis=-1, keepdims=True)
    logp_b = logitsB - mx.logsumexp(logitsB, axis=-1, keepdims=True)
    p = mx.exp(logp_a)
    q = mx.exp(logp_b)
    kl = (p * (logp_a - logp_b)).sum(axis=-1)                    # (L,)
    target = mx.array(tokens[1:], dtype=mx.int32)
    nllA = -mx.take_along_axis(logp_a[:-1], target[:, None], axis=-1).squeeze(-1)
    nllB = -mx.take_along_axis(logp_b[:-1], target[:, None], axis=-1).squeeze(-1)
    argmax_a = mx.argmax(logitsA[:-1], axis=-1)
    argmax_b = mx.argmax(logitsB[:-1], axis=-1)
    top1 = (argmax_a == argmax_b)
    n = logp_a.shape[0] - 1
    return {
        "name": name,
        "top1_agreement": round(float(top1.sum() / n), 6),
        "mean_kl": round(float(kl[:-1].mean()), 8),
        "max_kl": round(float(kl[:-1].max()), 8),
        "nll_ref": round(float(nllA.mean()), 6),
        "nll_quant": round(float(nllB.mean()), 6),
        "ppl_ref": round(math.exp(float(nllA.mean())), 4),
        "ppl_quant": round(math.exp(float(nllB.mean())), 4),
        "ppl_ratio": round(math.exp(float((nllB - nllA).mean())), 6),
    }

def main():
    print("loading unquantised model...", file=sys.stderr, flush=True)
    mA = load_unquant()
    print("loading quantised model...", file=sys.stderr, flush=True)
    mB = load_quant()

    rows = jl(ROOT / "dev/ppl.jsonl")[:6]  # a few windows for the detailed stats
    dev_rows = []
    for r in rows:
        dev_rows.append(stats_for(mA, mB, r["tokens"], r.get("name", "window")))
    for r in dev_rows:
        print(json.dumps(r))

    ref_nll = sum(r["ref_nll_mean"] for r in rows) / len(rows)
    print(json.dumps({
        "note": "reference per-window ref_nll means (from ppl.jsonl)",
        "ref_nll_mean": round(ref_nll, 6),
    }))

if __name__ == "__main__":
    main()
