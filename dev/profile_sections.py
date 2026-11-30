#!/Users/Shared/inkling2/py/bin/python
"""Per-visit-section timing of a vanilla decode step."""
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

# vanilla prefill
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
logits = model(tokens, cache=cache)
mx.eval(logits)
next_tok = mx.argmax(logits[0, -1]).item()

# instrument: time each phase of one decode step
visits = tm.layer_visits
import mlx.core as mxcore

conv_mask = cache[0][1].make_mask(1)

def step():
    hidden = tm.embed(mx.array([next_tok], dtype=mx.int32)[None])
    mask = cache[0][1].make_mask(1)
    t = {"embed": time.time()}
    block_states = None
    # manually replicate _run_loop with per-section timing
    core = tm.args.loop_core
    passes = tm.args.loop_config["num_passes"]
    num_passes_index = core.stop - core.start
    caches = iter(cache)

    x = hidden
    blocks = None
    bank = None
    prelude_x = None
    prelude_blocks = None
    for visit, layer in enumerate(visits):
        index = visit if visit < core.start else (core.start + (visit - core.start) % num_passes_index)
        if visit < core.start:
            pass
        elif visit < core.start + num_passes_index * passes:
            pass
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
        x, blocks = layer(x, blocks, cache=next(caches), conv_mask=mask, messages=messages)
    h = tm.final_input(blocks, mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6))[..., 0, :]
    normalized = tm.norm(h).astype(x.dtype)
    t["end"] = time.time()
    mx.eval(normalized)
    t["end2"] = time.time()
    return normalized, t

for trial in range(3):
    out, t = step()
    logits = model.lm_head(out[..., 0, :])
    print(f"trial {trial}: loop python {(t['end']-t['embed'])*1000:.1f} ms, eval {(t['end2']-t['embed'])*1000:.1f} ms", flush=True)
