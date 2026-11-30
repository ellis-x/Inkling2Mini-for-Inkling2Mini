#!/Users/Shared/inkling2/py/bin/python
"""Per-visit-group prefill GPU timing (eval after each visit)."""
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

# Replicate the vanilla _run_loop but time each visit.
core = tm.args.loop_core
passes = tm.args.loop_config["num_passes"]
num_passes_index = core.stop - core.start

cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
hidden = tm.embed(tokens)
caches = iter(cache)
conv_mask = cache[0][1].make_mask(hidden.shape[1])
caches_list = list(cache)

visits = tm.layer_visits
times = [0.0] * len(visits)

x = hidden
blocks = None
bank = None
prelude_x = None
prelude_blocks = None
for visit, layer in enumerate(visits):
    index = visit if visit < core.start else (core.start + (visit - core.start) % num_passes_index)
    t = time.time()
    if index == core.start and (visit - core.start) % num_passes_index == 0:
        if visit == core.start:
            prelude_x, prelude_blocks = x, blocks
            bank = None
        else:
            bank = (blocks[prelude_blocks.shape[0] + 1:], mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6))
            x, blocks = prelude_x, prelude_blocks
    messages = None
    if bank is not None and index < core.stop:
        messages = tm.message_input(bank, (visit - core.start) % num_passes_index)
    x, blocks = layer(x, blocks, cache=next(caches), conv_mask=conv_mask, messages=messages)
    mx.eval(x)
    times[visit] = time.time() - t

total = sum(times)
print(f"total loop: {total*1000:.1f} ms")
import collections
by_group = collections.defaultdict(float)
for v, t in enumerate(times):
    layer = visits[v]
    kind = "sliding" if layer.__class__.__name__ == "SlidingDecoderLayer" else "global"
    is_core = core.start <= index_of(v) < core.stop if False else None
    by_group[kind] += t
for kind, v in by_group.items():
    print(f"{kind}: {v*1000:.1f} ms")
# also print first prelude visit and a core visit for the breakdown
for v in (0, 5, 6, 42, 47):
    print(f"visit {v}: {times[v]*1000:.1f} ms")

def index_of(v):
    return v if v < core.start else (core.start + (v - core.start) % num_passes_index)
