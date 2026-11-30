#!/Users/Shared/inkling2/py/bin/python
"""Smoke the default engine over arbitrary prompt lengths + prose/non-English.

Usage: dev/gpu_lock.py -- dev/smoke_lengths.py [--n N]
"""
import json, sys
from client import Engine, ROOT
from pathlib import Path

def main():
    n_declared = 4
    if "--n" in sys.argv:
        n_declared = int(sys.argv[sys.argv.index("--n") + 1])
    eng = Engine()
    src = json.loads(open(ROOT / "dev/speed_prompts.jsonl").read())["tokens"]
    print(f"speed prompt ({len(src)} tokens)")

    for L in (1, 7, 300, 1024, 1025, 2300, 4000):
        if L <= len(src):
            toks = src[:L]
        else:
            toks = (src * (L // len(src) + 1))[:L]
        start, out, ts = eng.generate(toks, max_new_tokens=n_declared, eos=200006)
        ttft = (ts[0] - start) * 1000
        tot = (ts[-1] - start) * 1000
        print(f"L={L:5d}  TTFT={ttft:8.1f} ms  total{n_declared}={tot:8.1f} ms  emitted={len(out)}  first={out[:6]}")

    # Prose + non-English (tokenized on the fly)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("/Users/Shared/inkling2/model-stage")
        texts = {
            "prose": "The wandering mathematician paused by the river and watched the autumn leaves drift downstream. He had once ridden a bicycle through the hills of the countryside, and now he thought about the speed of grief, the slowness of thought, and the way a single sentence can travel from one person to another and arrive intact, or not.",
            "fr": "Le matin, je lisais la lettre que mon grand-père m'avait envoyée depuis la côte. Il parlait de la mer, des sables dorés, et de ces histoires qu'on ne cesse jamais de raconter. Nous avions convenu que nous étions restés proches, malgré la distance.",
        }
        for name, text in texts.items():
            toks = tok(text)["input_ids"]
            start, out, ts = eng.generate(toks, max_new_tokens=n_declared, eos=200006)
            ttft = (ts[0] - start) * 1000
            tot = (ts[-1] - start) * 1000
            print(f"prose[{name}] L={len(toks):5d}  TTFT={ttft:8.1f} ms  total{n_declared}={tot:8.1f} ms  emitted={len(out)}  first={out[:6]}")
    except Exception as exc:
        print(f"prose/non-English skipped: {exc}")

    eng.close()

if __name__ == "__main__":
    main()
