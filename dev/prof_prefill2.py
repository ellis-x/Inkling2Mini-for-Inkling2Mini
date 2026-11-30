#!/Users/Shared/inkling2/py/bin/python
"""Time each DecoderLayer visit inside prefill."""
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
tm = model.model.language_model

visit_times = {}
visit_calls = {}
orig_call = layers.DecoderLayer.__call__
def timed_call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
    t = time.time()
    out = orig_call(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
    idx = id(self)
    visit_calls[idx] = visit_calls.get(idx, 0) + 1
    mx.eval(out[0])
    visit_times[idx] = visit_times.get(idx, 0.0) + (time.time() - t)
    return out

layers.DecoderLayer.__call__ = timed_call

# run prefill
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
hidden = tm(tokens, cache=cache)
mx.eval(hidden)
t1 = time.time()
print(f"total prefill (python+eval): {(t1-t0)*1000:.1f} ms")

visits = tm.layer_visits
total = 0.0
agg = {}
for v, layer in enumerate(visits):
    cid = id(layer)
    agg[v] = (visit_times.get(cid, 0.0), visit_calls.get(cid, 0))
    total += agg[v][0]
for v in range(len(visits)):
    t, c = agg[v]
    print(f"visit {v:2d} (layer {v}): {t*1000:7.1f} ms  x{c}")
print(f"sum of visits: {total*1000:.1f} ms")
