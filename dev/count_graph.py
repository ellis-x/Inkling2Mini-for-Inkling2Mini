#!/Users/Shared/inkling2/py/bin/python
"""Count kernels/primitives in one flat compiled decode step (real weights).

Exports the compiled step's graph as DOT and tallies the primitives.
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

import faststep
from faststep import FlatSession, _default_capacity

MODEL = "/Users/Shared/inkling2/model-stage"


def main():
    model, _ = load_model(Path(MODEL))
    model.eval()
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

    capacity = _default_capacity(len(prompt), 128)
    session = FlatSession(model, cache, capacity=capacity, window=1024)

    # Do NOT eval: get unevaluated outputs out of the compiled graph.
    token_idx = mx.array([first], dtype=mx.int32)
    out = session.compiled(token_idx, session.kv_flat, session.conv_flat, session.off_flat, session.idx_flat)
    next_token = out[0]
    print("graph nodes...", flush=True)
    mx.export_to_dot("dev/graph.dot", next_token)
    print("exported dev/graph.dot", flush=True)


if __name__ == "__main__":
    main()
