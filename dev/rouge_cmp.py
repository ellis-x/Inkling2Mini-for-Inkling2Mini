#!/Users/Shared/inkling2/py/bin/python
"""ROUGE-L of the 128 greedy tokens on the dev prompt vs the reference output.

Runs the engine under a given env (default vs ENGINE_ATTN_QUANT=1) and reports
ROUGE-L (rouge_score, rougeLF) against the reference output text. Also reports
the common prefix with the reference greedy tokens.

Usage: dev/gpu_lock.py -- dev/rouge_cmp.py [env assignment ...]
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, "engine")
from client import Engine, jl, ROOT

ref_rows = jl(ROOT / "dev/speed_prompts.jsonl")

def main():
    env_assign = {}
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            env_assign[k] = v
    ref = ref_rows[0]
    from transformers import AutoTokenizer
    from rouge_score import rouge_scorer
    tok = AutoTokenizer.from_pretrained("/Users/Shared/inkling2/model-stage")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    ref_text = tok.decode(ref["ref_output"], skip_special_tokens=True)
    e = Engine(extra_env=env_assign)
    start, toks, ts = e.generate(ref["tokens"], max_new_tokens=128)
    e.close()
    out_text = tok.decode(toks, skip_special_tokens=True)
    scores = scorer.score(ref_text, out_text)
    rougeL = scores["rougeL"].fmeasure
    prefix = next((i for i, (a, b) in enumerate(zip(toks, ref["ref_output"])) if a != b),
                  min(len(toks), len(ref["ref_output"])))
    print(json.dumps({
        "rouge_l": round(rougeL, 6),
        "prefix_with_ref": prefix,
        "n_tokens": len(toks),
        "tokens_match": toks == ref["ref_output"],
        "ref_tokens": len(ref["ref_output"]),
        "env": env_assign,
    }))

if __name__ == "__main__":
    main()
