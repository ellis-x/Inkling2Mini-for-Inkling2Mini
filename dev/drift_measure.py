#!/Users/Shared/inkling2/py/bin/python
"""Drift measure for 8-bit attention-quant configs vs the unquantised engine.

For each config: generate 128 greedy tokens per dev/ppl.py window (~2K tokens,
NEVER benchmark content) through the shipped flat compiled decode path, and
compare with the unquantised baseline:
  - first-divergence position (median + distribution)
  - ROUGE-L (quantised vs unquantised)
  - teacher-forced top-1 agreement over the same prompt

The unquantised baseline is computed once and reused for every config.

Configs (--only comma list; default "full"):
  full          all names, all layers, group 64 (s023 yardstick)
  q|k|v|r|gate|o|sink   only that name quantized (g64)
  l0-5|l6-17|l18-23     only that layer group, all names (g64)
  xworst        all names except EXCLUDE_NAMES (g64)
  g32           full set, group 32
  x32-<target>  <target> with group 32, optionally keeping EXCLUDE_NAMES bf16
                (<target> = q,k,v,r,gate,o,sink,l0-5,l6-17,l18-23)
  keep-<list>   all names except the comma list in bf16, group 64 (same as xworst)
"""
import argparse, json, math, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model
from transformers import AutoTokenizer

import faststep
from faststep import FlatSession, _default_capacity
import quant_attn


def moe_m1_enabled():
    """Whether the shipped default enables the moe_m1 kernel path."""
    try:
        import moe_m1
        return moe_m1._enabled()
    except Exception:
        return False

MODEL = Path("/Users/Shared/inkling2/model-stage")
WINDOWS = int(os.environ.get("DRIFT_WINDOWS", "24"))
MAX_NEW = int(os.environ.get("DRIFT_MAX_NEW", "128"))


def last_row_logits(model, tokens, cache):
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : text.unpadded_vocab_size]


def teacher_forced_argmax(model, prompt_ids):
    """Teacher-forced argmax at every position (positions 0..L-2 predict tokens 1..L-1)."""
    tokens = mx.array(prompt_ids, dtype=mx.int32)[None]
    hidden = model.model.language_model(tokens, cache=None)
    logits = model.lm_head(hidden)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : text.unpadded_vocab_size]
    return mx.argmax(logits[0][:-1], axis=-1).astype(mx.int32)


def generate_flat(model, cache, prompt, max_new, first_token, patch_m1=False):
    _m1_patched = False
    if patch_m1:
        import moe_m1
        _m1_patched = moe_m1.patch()
    try:
        out = [first_token]
        capacity = _default_capacity(len(prompt), max_new)
        session = FlatSession(model, cache, capacity=capacity, window=1024)
        tok = first_token
        for _ in range(max_new - 1):
            tok = session.step_next(mx.array([tok], dtype=mx.int32))
            out.append(tok)
        return out
    finally:
        if _m1_patched:
            import moe_m1
            moe_m1.unpatch()


def quantize_and_generate(model, prompts, tok_scorer, scorer, name):
    """Apply config for this name, return per-prompt metrics."""
    t0 = time.time()
    faststep._SRC_CACHE.clear()
    originals = {}
    bits, group = 8, 64
    keep = set(s for s in os.environ.get("EXCLUDE_NAMES", "").split(",") if s)
    only_layers, only_names = None, None
    label = name
    if name == "full":
        pass
    elif name in ("q", "k", "v", "r", "gate", "o", "sink"):
        only_names = {f"{name}_proj"}
    elif name == "l0-5":
        only_layers = set(range(0, 6))
    elif name == "l6-17":
        only_layers = set(range(6, 18))
    elif name == "l18-23":
        only_layers = set(range(18, 24))
    elif name.startswith("x32-"):
        bits, group = 8, 32
        tok_target = name[4:]
        if tok_target.startswith("l") and "-" in tok_target:
            a, b = tok_target[1:].split("-")
            only_layers = set(range(int(a), int(b) + 1))
        elif tok_target in ("q", "k", "v", "r", "gate", "o", "sink"):
            only_names = {f"{tok_target}_proj"}
        label = f"{tok_target} g32 keep={sorted(keep)}"
    elif name == "g32":
        bits, group = 8, 32
        label = "full g32"
    elif name.startswith("keep-") or name == "xworst":
        # keep=<list of names to leave bf16>
        keep = {s + "_proj" for s in name.split("-", 1)[1].split(",") if s.strip()} if name.startswith("keep-") else set(
            s + "_proj" for s in os.environ.get("EXCLUDE_NAMES", "").split(",") if s.strip()
        )
        label = f"excl {sorted(keep)} g64"
    else:
        raise ValueError(f"unknown config {name}")

    if keep:
        # names to keep in bf16: drop them from the quantized set
        pass  # handled by quant_attn keep=

    n_q = quant_attn.quantize_attention(
        model, bits=bits, group_size=group, keep=keep,
        only_layers=only_layers, only_names=only_names,
        original_ref=originals,
    )
    print(f"  [{name}] quantized {n_q} projections (bits={bits}, group={group}, keep={sorted(keep)})", file=sys.stderr, flush=True)

    per_prompt = []
    for i, prompt in enumerate(prompts):
        cache = model.make_cache()
        tokens = mx.array(prompt, dtype=mx.int32)[None]
        logits = last_row_logits(model, tokens, cache)
        mx.eval(logits)
        first = int(mx.argmax(logits[0, -1]).item())
        flat_tokens = generate_flat(model, cache, prompt, MAX_NEW, first, patch_m1=moe_m1_enabled())
        quant_argmax = teacher_forced_argmax(model, prompt)
        ref = BASELINE["tokens"][i]
        first_div = next((j for j, (a, b) in enumerate(zip(flat_tokens, ref)) if a != b), MAX_NEW)
        text_a = tok_scorer.decode(ref, skip_special_tokens=True)
        text_b = tok_scorer.decode(flat_tokens, skip_special_tokens=True)
        rouge = scorer.score(text_a, text_b)["rougeL"].fmeasure
        top1 = float((quant_argmax == BASELINE["argmax"][i]).mean())
        per_prompt.append({
            "first_div": first_div,
            "rouge_l": rouge,
            "top1": top1,
        })
        print(f"    [{name}] {i+1}/{len(prompts)} div={first_div:3d} rL={rouge:.4f} top1={top1:.4f} ({time.time()-t0:.0f}s)", file=sys.stderr, flush=True)

    quant_attn.restore_attention(model, originals)
    faststep._SRC_CACHE.clear()
    return per_prompt, label


BASELINE = {}


def aggregate(per_prompt):
    divs = sorted(p["first_div"] for p in per_prompt)
    rouges = [p["rouge_l"] for p in per_prompt]
    top1s = [p["top1"] for p in per_prompt]
    return {
        "n_divergent": sum(1 for d in divs if d < MAX_NEW),
        "median_first_divergence": divs[len(divs) // 2],
        "min_first_divergence": divs[0],
        "max_first_divergence": divs[-1],
        "mean_rouge_l": round(sum(rouges) / len(rouges), 4),
        "min_rouge_l": round(min(rouges), 4),
        "mean_top1": round(sum(top1s) / len(top1s), 6),
        "min_top1": round(min(top1s), 6),
        "first_div_distribution": divs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="full")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / "dev/ppl.jsonl").read_text().splitlines() if l.strip()][:WINDOWS]
    prompts = [r["tokens"] for r in rows]
    tok_scorer = AutoTokenizer.from_pretrained(MODEL)
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    print("loading unquantised model...", file=sys.stderr, flush=True)
    model, _ = load_model(MODEL)
    model.eval()

    t0 = time.time()
    BASELINE["tokens"] = []
    BASELINE["argmax"] = []
    for i, prompt in enumerate(prompts):
        cache = model.make_cache()
        tokens = mx.array(prompt, dtype=mx.int32)[None]
        logits = last_row_logits(model, tokens, cache)
        first = int(mx.argmax(logits[0, -1]).item())
        toks_out = generate_flat(model, cache, prompt, MAX_NEW, first, patch_m1=False)
        BASELINE["tokens"].append(toks_out)
        BASELINE["argmax"].append(teacher_forced_argmax(model, prompt))
        print(f"  baseline {i+1}/{len(prompts)} ({time.time()-t0:.0f}s)", file=sys.stderr, flush=True)

    out_results = {}
    for name in args.only.split(","):
        name = name.strip()
        if not name:
            continue
        per_prompt, label = quantize_and_generate(model, prompts, tok_scorer, scorer, name)
        agg = aggregate(per_prompt)
        out_results[name] = {"label": label, **agg}
        print(json.dumps({"config": label, **agg}), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out_results, indent=1))


if __name__ == "__main__":
    main()
