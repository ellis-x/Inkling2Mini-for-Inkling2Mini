#!/Users/Shared/inkling2/py/bin/python
"""Profile the prefill step: time the full forward, then per-section via event timing."""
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
print("prompt len:", len(prompt_tokens))

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

# warmup
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)

# stage-wise timing: time the whole call and count
for trial in range(3):
    cache = model.make_cache()
    t0 = time.time()
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    t_total = time.time() - t0
    print(f"trial {trial}: full prefill {t_total*1000:.1f} ms", flush=True)

# time with only argmax of last row
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
logits = model(tokens, cache=cache)
mx.eval(logits)
t_eval = time.time() - t0
print(f"eval of logits: {t_eval*1000:.1f} ms")
