#!/Users/Shared/inkling2/py/bin/python
"""DSpark drafter acceptance probe (greedy, default-engine path).

For each prompt (the dev prompt + the first 8 dev/ppl.py windows):
  1. Generate the default engine's greedy reference tokens (flat path, 128).
  2. For each (capture_mode, block_size): prefill through the facade with
     the target's capture ids, then drive the vLLM-derived _dflash_rounds
     loop and count how many of the drafter's block tokens match the
     target's greedy tokens (accept_lens, recorded by the drafter).
  3. Report mean accepted drafts per round, divergence vs the reference.

Usage: dev/dspark_accept.py [--only pre|post] [--block-sizes 2,3,4,6,8]
       [--prompts N] [--max-new 128]
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model

import quant_attn
import faststep
from faststep import FlatSession, _default_capacity

MODEL = Path(os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage"))


def jl(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def last_row_logits(model, tokens, cache):
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : text.unpadded_vocab_size]


def reference_tokens(model, prompt, max_new):
    cache = model.make_cache()
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    logits = last_row_logits(model, tokens, cache)
    mx.eval(logits)
    first = int(mx.argmax(logits[0, -1]).item())
    out = [first]
    if max_new > 1:
        capacity = _default_capacity(len(prompt), max_new)
        session = FlatSession(model, cache, capacity=capacity, window=1024)
        tok = first
        for _ in range(max_new - 1):
            tok = session.step_next(mx.array([tok], dtype=mx.int32))
            out.append(tok)
    return out


def rouge_l(a, b):
    import difflib
    sm = difflib.SequenceMatcher(None, a, b)
    return 2 * sum(m.size for m in sm.get_matching_blocks()) / (len(a) + len(b))


def spec_run(facade, draft, model, prompt, mode, block_size, max_new):
    """One speculative generation. Returns (tokens, accept_lens, draft_lens)."""
    cache = model.make_cache()
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    out = facade(
        tokens,
        cache=cache,
        capture_layer_ids=list(draft.config.target_layer_ids),
        logits_last=True,
    )
    mx.eval(out.logits)
    bonus = int(mx.argmax(out.logits[0, -1]).item())
    hidden = mx.concatenate(out.hidden_states, axis=-1)
    mx.eval(hidden)

    from mlx_vlm.speculative.dflash import _dflash_rounds
    sampler = lambda logits: mx.argmax(logits, axis=-1)
    gen = _dflash_rounds(
        facade,
        draft,
        cache,
        hidden,
        first_bonus=bonus,
        max_tokens=max_new,
        sampler=sampler,
        draft_block_size=block_size,
        greedy_sampling=True,
        token_dtype=mx.int32,
    )
    emitted = [bonus]
    for tok, _ in gen:
        emitted.append(int(tok))
    return emitted, list(draft.accept_lens), list(draft.draft_lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list: post,pre")
    ap.add_argument("--block-sizes", default="2,3,4,6,8")
    ap.add_argument("--prompts", type=int, default=9,
                    help="1 dev prompt + (N-1) ppl windows")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    modes = (args.only.split(",") if args.only else ["post", "pre"])
    block_sizes = [int(s) for s in args.block_sizes.split(",") if s]

    speed_rows = jl(ROOT / "dev/speed_prompts.jsonl")
    ppl_rows = jl(ROOT / "dev/ppl.jsonl")[: max(0, args.prompts - 1)]
    prompts = [r["tokens"] for r in speed_rows[:1]] + [r["tokens"] for r in ppl_rows]

    t0 = time.time()
    model, _config = load_model(MODEL)
    model.eval()
    faststep._SRC_CACHE.clear()
    n_q = quant_attn.quantize_attention(model, bits=8, group_size=64)
    print(f"model loaded + quantized {n_q} projections", file=sys.stderr, flush=True)

    from mlx_vlm.speculative.drafters import load_drafter
    from dspark import DSparkTarget
    draft, kind = load_drafter(MODEL)
    print(f"drafter loaded (kind={kind}, block_size={draft.config.block_size}, "
          f"target_layer_ids={draft.config.target_layer_ids})",
          file=sys.stderr, flush=True)

    results = []
    for pidx, prompt in enumerate(prompts):
        kind_name = "dev" if pidx == 0 else f"ppl{pidx-1}"
        print(f"\n=== prompt {kind_name} (len {len(prompt)}) ===", flush=True)
        t = time.time()
        ref = reference_tokens(model, prompt, args.max_new)
        print(f"  reference: {len(ref)} tokens (first {ref[:8]}) ({time.time()-t:.1f}s)",
              flush=True)

        for mode in modes:
            facade = DSparkTarget(model, capture_mode=mode)
            for bs in block_sizes:
                t = time.time()
                try:
                    spec, acc, dr = spec_run(facade, draft, model, prompt, mode, bs,
                                             args.max_new)
                except Exception as e:
                    print(f"  {mode} bs={bs}: FAILED {type(e).__name__}: {e}", flush=True)
                    results.append(dict(
                        prompt=kind_name, mode=mode, block_size=bs,
                        error=f"{type(e).__name__}: {e}",
                    ))
                    continue
                mean_acc = sum(acc) / len(acc) if acc else 0.0
                mean_dr = sum(dr) / len(dr) if dr else 0.0
                rate = (sum(acc) / sum(dr)) if sum(dr) else 0.0
                n = len(ref)
                div = next((i for i, (a, b) in enumerate(zip(spec, ref))
                            if a != b), None)
                rouge = rouge_l(ref, spec[:n]) if spec else 0.0
                print(
                    f"  {mode} bs={bs}: rounds={len(acc)} mean_acc={mean_acc:.3f} "
                    f"mean_draft={mean_dr:.2f} rate={rate:.3f} "
                    f"first_div={div} rouge={rouge:.4f} tokens={len(spec)} ({time.time()-t:.1f}s)",
                    flush=True,
                )
                results.append(dict(
                    prompt=kind_name, mode=mode, block_size=bs,
                    rounds=len(acc), mean_accepted=mean_acc,
                    mean_draft=mean_dr, acceptance_rate=rate,
                    total_accepted=sum(acc), total_draft=sum(dr),
                    reference_tokens=len(ref), spec_tokens=len(spec),
                    first_divergence=div, rouge=rouge,
                    emitted=spec,
                ))

    print("\n=== summary (mean over prompts) ===")
    by_key = {}
    for r in results:
        if "error" in r:
            print(f"  {r['prompt']} {r['mode']} bs={r['block_size']}: ERROR {r['error']}")
            continue
        key = (r["mode"], r["block_size"])
        by_key.setdefault(key, []).append(r)
    for key in sorted(by_key):
        rs = by_key[key]
        acc = [x["mean_accepted"] for x in rs]
        rou = [x["rouge"] for x in rs]
        div = [x["first_divergence"] for x in rs]
        div_n = [d for d in div if d is not None]
        print(f"  {key[0]} bs={key[1]}: mean_accepted={sum(acc)/len(acc):.3f} "
              f"(prompts: {len(acc)}) mean_rouge={sum(rou)/len(rou):.4f} "
              f"diverged={len(div_n)}/{len(div)}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
