#!/Users/Shared/inkling2/py/bin/python
"""Fine-grained timing inside the attention section of the prefill."""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as layers
from mlx_lm.models.inkling2 import kernels as k_mod
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
L = len(prompt_tokens)

section = {}
def tick(name):
    section[name] = section.get(name, 0.0)
    return None

orig_attend = layers.Attention._attend
def timed_attend(self, hidden_states, *a, **k):
    t0 = time.time()
    out = orig_attend(self, hidden_states, *a, **k)
    mx.eval(out)
    section["attend_total"] = section.get("attend_total", 0.0) + time.time() - t0
    return out
layers.Attention._attend = timed_attend

orig_kernel_call = k_mod.relative_attention
def timed_kernel(*args, **k2):
    t0 = time.time()
    out = orig_kernel_call(*args, **k2)
    mx.eval(out)
    section["rel_kernel"] = section.get("rel_kernel", 0.0) + time.time() - t0
    return out
layers.relative_attention = timed_kernel

# projections inside _attend (q/k/v/r/gate/sink/rel_logits)
orig_rel_logits = layers.RelativeLogits.__call__
def timed_rel(self, x):
    t0 = time.time()
    out = orig_rel_logits(self, x)
    mx.eval(out)
    section["rel_proj"] = section.get("rel_proj", 0.0) + time.time() - t0
    return out
layers.RelativeLogits.__call__ = timed_rel

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
h = model.model.language_model(tokens, cache=cache)
mx.eval(h)
t_full = time.time() - t0
print(f"full prefill: {t_full*1000:.1f} ms")
for k, v in sorted(section.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v*1000:.1f} ms ({100*v/t_full:.1f}%)")
