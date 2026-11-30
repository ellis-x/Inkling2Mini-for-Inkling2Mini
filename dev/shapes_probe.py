#!/Users/Shared/inkling2/py/bin/python
"""Record the exact mx.gather_qmm call shapes/dtypes in one prefill + decode step."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.utils as U
import mlx_lm.layers.moe as moe

orig_gather_qmm = mx.gather_qmm
calls = []
def wrapped(x, w, scales, *a, **kw):
    calls.append((
        x.shape, x.dtype,
        w.shape, w.dtype,
        scales.shape, scales.dtype,
        kw.get("biases").shape if kw.get("biases") is not None else None,
        kw.get("global_scale").shape if kw.get("global_scale") is not None else None,
        kw.get("rhs_indices").shape if kw.get("rhs_indices") is not None else None,
        kw.get("transpose"), kw.get("group_size"), kw.get("bits"), kw.get("mode"), kw.get("sorted_indices"),
    ))
    return orig_gather_qmm(x, w, scales, *a, **kw)

mx.gather_qmm = wrapped

model, _ = U.load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]
cache = model.make_cache()
hidden = model.model.language_model(tokens, cache=cache)
calls.clear()
first = int(mx.argmax(model.lm_head(hidden[:, -1:, :])[..., :200058].astype(mx.float32).sum(axis=-1)).item()) if False else 0

# a decode step
hidden_next = model.model.language_model(mx.array([[0]], dtype=mx.int32), cache=cache)
for i, c in enumerate(calls):
    print(i, c)
