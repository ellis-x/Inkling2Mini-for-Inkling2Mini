#!/Users/Shared/inkling2/py/bin/python
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
from mlx_lm.models.inkling2.layers import SparseMoeBlock, Experts
blk = None
for lyr in model.model.language_model.layers:
    if isinstance(lyr.mlp, SparseMoeBlock):
        blk = lyr.mlp
        break

B, L, H = 1, len(prompt_tokens), model.args.text.hidden_size
hidden = mx.random.normal(shape=(B, L, H)).astype(mx.bfloat16)
selected, w = blk.gate(hidden)
mx.eval(selected, w)

# replicate Experts.__call__ step by step
import mlx_lm.models.inkling2.layers as layers
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort

def timeit(label, fn, n=5):
    for _ in range(2): fn()
    times = []
    for _ in range(n):
        t0 = time.time()
        out = fn()
        mx.eval(out)
        times.append(time.time() - t0)
    print(f"  {label}: {sum(times)/len(times)*1000:.2f} ms")

def full_experts():
    return blk.experts(hidden, selected)
timeit("experts full", full_experts)

def step_sort():
    x = mx.expand_dims(hidden, (-2, -3))
    return _gather_sort(x, selected)
timeit("gather_sort", step_sort)

# full call including everything
def full_call():
    return blk.experts(hidden, selected)
