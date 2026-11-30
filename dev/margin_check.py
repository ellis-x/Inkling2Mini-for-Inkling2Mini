#!/Users/Shared/inkling2/py/bin/python
"""Per-question MMLU margin analysis: unquantised vs 8-bit attention-quantised.

For each of the 100 dev questions:
  - lp of each of the 4 candidates (log-softmax at the last position), unquantised vs quantised
  - margin above the best other candidate, for the correct answer
  - accuracy under both models
Reports per-question deltas and the aggregate statistics the ship/no-ship decision needs.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, "engine")

import mlx.core as mx
from mlx_lm.utils import load_model
from quant_attn import quantize_attention

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path("/Users/Shared/inkling2/model-stage")

def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def logits_for(model, tokens):
    x = mx.array(tokens, dtype=mx.int32)[None]
    hidden = model.model.language_model(x, cache=model.make_cache())
    lm = model.lm_head(hidden)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = lm.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[0, -1][: text.unpadded_vocab_size]

def choice_lps(model, tokens, candidates):
    lp = logits_for(model, tokens).astype(mx.float32)
    lse = mx.logsumexp(lp)
    lp_c = lp[mx.array(candidates)] - lse
    return [float(x) for x in lp_c.tolist()]

def main():
    import os
    bits = int(os.environ.get("ENGINE_ATTN_BITS", "8"))
    group = int(os.environ.get("ENGINE_ATTN_GROUP", "64"))
    print("loading unquantised model...", file=sys.stderr, flush=True)
    mA, _ = load_model(MODEL)
    mA.eval()
    print("loading quantised model...", file=sys.stderr, flush=True)
    mB, _ = load_model(MODEL)
    mB.eval()
    quantize_attention(mB, bits=bits, group_size=group)

    rows = jl(ROOT / "dev/mmlu_dev.jsonl")
    results = []
    for r in rows:
        lpA = choice_lps(mA, r["tokens"], r["candidates"])
        lpB = choice_lps(mB, r["tokens"], r["candidates"])
        ans = r["answer"]
        bestA = max(range(4), key=lambda i: lpA[i])
        bestB = max(range(4), key=lambda i: lpB[i])
        marginA = lpA[ans] - max(lpA[i] for i in range(4) if i != ans)
        marginB = lpB[ans] - max(lpB[i] for i in range(4) if i != ans)
        lpA_ans = lpA[ans]
        lpB_ans = lpB[ans]
        results.append({
            "id": r["id"], "answer": ans,
            "lpA": lpA, "lpB": lpB,
            "argmaxA": bestA, "argmaxB": bestB,
            "correctA": bestA == ans, "correctB": bestB == ans,
            "marginA": marginA, "marginB": marginB,
            "lpA_ans": lpA_ans, "lpB_ans": lpB_ans,
            "dlp_ans": lpB_ans - lpA_ans,
            "flip": bestB != bestA,
        })

    accA = sum(1 for r in results if r["correctA"]) / len(results)
    accB = sum(1 for r in results if r["correctB"]) / len(results)
    flipped = [r for r in results if r["flip"]]
    changed_correctness = [r for r in results if r["correctA"] != r["correctB"]]
    for r in changed_correctness:
        print("FLIP/CHANGED:", r["id"], "ans", r["answer"],
              "A argmax", r["argmaxA"], "(correct:", r["correctA"], ") margin", round(r["marginA"],4),
              ", B argmax", r["argmaxB"], "(correct:", r["correctB"], ") margin", round(r["marginB"],4),
              ", dlp_ans", round(r["dlp_ans"],4), flush=True)

    print()
    print(json.dumps({
        "questions": len(results),
        "accuracyA": round(accA, 4),
        "accuracyB": round(accB, 4),
        "n_flipped_argmax": len(flipped),
        "n_correctness_changed": len(changed_correctness),
        "flips": [{"id": r["id"], "marginA": round(r["marginA"],4), "marginB": round(r["marginB"],4),
                    "dlp_ans": round(r["dlp_ans"],4), "lpA_ans": round(r["lpA_ans"],4),
                    "lpB_ans": round(r["lpB_ans"],4)} for r in flipped],
        "mean_dlp_ans_all": round(sum(r["dlp_ans"] for r in results)/len(results), 6),
        "median_dlp_ans_all": round(sorted(r["dlp_ans"] for r in results)[len(results)//2], 6),
        "mean_dlp_ans_correctA": round(sum(r["dlp_ans"] for r in results if r["correctA"])/max(1,sum(1 for r in results if r["correctA"])), 6),
        "frac_flipped_near_tie_05": round(sum(1 for r in flipped if abs(r["marginA"]) < 0.5)/max(1,len(flipped)), 4),
        "frac_flipped_near_tie_02": round(sum(1 for r in flipped if abs(r["marginA"]) < 0.2)/max(1,len(flipped)), 4),
        "mean_abs_margin_A_of_flips": round(sum(abs(r["marginA"]) for r in flipped)/max(1,len(flipped)), 4),
    }, indent=2))

if __name__ == "__main__":
    main()
