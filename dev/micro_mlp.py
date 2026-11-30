#!/Users/Shared/inkling2/py/bin/python
"""Break down SparseMoeBlock internals per visit (prefill, L=2224)."""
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
from mlx_lm.layers.moe import SwitchLinear

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
L = len(prompt_tokens)

times = {}
def tic(name, orig):
    def inner(*a, **k):
        t0 = time.time()
        out = orig(*a, **k)
        mx.eval(out if isinstance(out, mx.array) else out[0])
        times[name] = times.get(name, 0.0) + (time.time() - t0)
        return out
    return inner

# time router (TopKRouter.__call__)
orig_router = layers.TopKRouter.__call__
layers.TopKRouter.__call__ = tic("router", orig_router)
# time experts (Experts.__call__)
orig_experts = layers.Experts.__call__
layers.Experts.__call__ = tic("experts", orig_experts)
# time act_fn
orig_act = layers.SoftcappedSwiGLU.__call__
layers.SoftcappedSwiGLU.__call__ = tic("act", orig_act)
# time gather_sort/scatter
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
nom = {}
def timed_gather(x, idx):
    t0 = time.time()
    out = _gather_sort(x, idx)
    mx.eval(out[0])
    times["gather_sort"] = times.get("gather_sort", 0.0) + (time.time() - t0)
    return out
def timed_scatter(x, inv_order, shape):
    t0 = time.time()
    out = _scatter_unsort(x, inv_order, shape)
    mx.eval(out)
    times["scatter_unsort"] = times.get("scatter_unsort", 0.0) + (time.time() - t0)
    return out
import mlx_lm.models.inkling2.layers as L2
L2._gather_sort = timed_gather
L2._scatter_unsort = timed_scatter

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
h = model.model.language_model(tokens, cache=cache)
mx.eval(h)
print(f"full: {(time.time()-t0)*1000:.1f} ms")
for k, v in sorted(times.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v*1000:.1f} ms")
