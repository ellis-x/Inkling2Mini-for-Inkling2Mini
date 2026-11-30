#!/Users/Shared/inkling2/py/bin/python
"""Split prefill time: language_model vs lm_head, on the real prompt."""
import sys, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

tm = model.model.language_model

def run(do_lm_head):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    t0 = time.time()
    hidden = tm(tokens, cache=cache)
    mx.eval(hidden)
    t1 = time.time()
    if do_lm_head:
        last = hidden[:, -1:, :]
        logits = model.lm_head(last)
        logits = logits.astype(mx.float32)
        softcap = model.args.text.final_logit_softcapping
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., : model.args.text.unpadded_vocab_size]
        mx.eval(logits)
    t2 = time.time()
    return (t1 - t0) * 1000, (t2 - t1) * 1000

run(True)  # warmup/compile
for trial in range(3):
    t_lang, t_head = run(True)
    print(f"trial {trial}: language_model {t_lang:.1f} ms, lm_head {t_head:.1f} ms, total {t_lang + t_head:.1f} ms", flush=True)
