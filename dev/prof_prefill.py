#!/Users/Shared/inkling2/py/bin/python
"""Profile the prefill of the real prompt: language_model vs head vs sections."""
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
for trial in range(2):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    t0 = time.time()
    hidden = tm(tokens, cache=cache)
    mx.eval(hidden)
    t1 = time.time()
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    mx.eval(logits)
    t2 = time.time()
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    mx.eval(logits)
    t3 = time.time()
    print(f"trial {trial}: loop {t1-t0:.3f}s  lm_head {t2-t1:.3f}s  softcap+slice {t3-t2:.3f}s", flush=True)
