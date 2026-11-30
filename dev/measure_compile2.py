import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from mlx_lm.utils import load_model
import mlx.core as mx
import compiled_decode
import json
from compiled_decode import FlatRuntime

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
logits = model(tokens, cache=cache)
mx.eval(logits)
print(f"prefill: {time.time()-t0:.1f}s", flush=True)
next_tok = mx.argmax(logits[0, -1]).item()

t0 = time.time()
fr = FlatRuntime(model, cache, capacity=((len(prompt_tokens) + 128 + 63) // 64) * 64, window=1024)
print(f"FlatRuntime init: {time.time()-t0:.2f}s", flush=True)

t0 = time.time()
next_tok = int(fr.step(mx.array([next_tok], dtype=mx.int32)).item())
print(f"flat step 1 (compile): {time.time()-t0:.2f}s", flush=True)

for i in range(4):
    t0 = time.time()
    next_tok = int(fr.step(mx.array([next_tok], dtype=mx.int32)).item())
    print(f"flat step {i+2}: {(time.time()-t0)*1000:.1f}ms", flush=True)
