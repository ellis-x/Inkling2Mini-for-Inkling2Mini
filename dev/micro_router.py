#!/Users/Shared/inkling2/py/bin/python
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
import mlx_lm.models.inkling2.layers as layers

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
L = len(prompt_tokens)

# Grab one looped-layer router module instance
tm = model.model.language_model
found = None
for visit in tm.layer_visits:
    if hasattr(visit, "mlp") and visit.mlp.gate is not None:
        found = visit.mlp.gate
        break
print("router module:", type(found).__name__)

from mlx_lm.kernels.expert_routing import expert_routing
import mlx_lm.models.inkling2.layers as L2

def router_timed(x):
    t0 = time.time()
    out = found(x)
    mx.eval(out[0])
    return time.time() - t0, out

# warmup
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
out = found(mx.zeros((1, L, 2304), mx.bfloat16))
mx.eval(out[0])
for trial in range(4):
    dt, _ = router_timed(mx.zeros((1, L, 2304), mx.bfloat16))
    print(f"router: {dt*1000:.2f} ms")
