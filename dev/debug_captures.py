#!/Users/Shared/inkling2/py/bin/python
"""A/B: post-layer (SGLang) vs pre-layer (mlx_vlm DSpark) captures for the DFlash2 draft."""
import json, os, sys
from pathlib import Path
import mlx.core as mx

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "engine" / "vendor"))
sys.path.insert(0, str(HERE / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mlx_lm.utils import load_model
from mlx_lm.models.inkling2.layers import unweighted_rms_norm
MODEL = "/Users/Shared/inkling2/model-stage"
model, _config = load_model(Path(MODEL))
model.eval()

from mlx_vlm.speculative.drafters import load_drafter
from dflash2 import DFlash2Target
draft, _kind = load_drafter("/Users/Shared/inkling2/dflash2")

# Monkeypatch the facade: capture x BEFORE the layer (pre-layer variant)
text_model = model.model.language_model

real_run_loop_captured = text_model._run_loop_captured

def pre_layer_captures(hidden_states, cache, conv_mask, capture_layer_ids=None, speculative_verify=False):
    core = text_model.args.loop_core
    passes = text_model.args.loop_config["num_passes"]
    num_passes_index = core.stop - core.start
    requested = set(capture_layer_ids or [])
    captures = {}
    caches = iter(cache)
    x = hidden_states
    blocks = None
    bank = None
    prelude_x = None
    prelude_blocks = None
    for visit, layer in enumerate(text_model.layer_visits):
        if visit < core.start:
            index = visit
        elif visit < core.start + num_passes_index * passes:
            index = core.start + (visit - core.start) % num_passes_index
        else:
            index = visit
        if index == core.start and (visit - core.start) % num_passes_index == 0:
            if visit == core.start:
                prelude_x, prelude_blocks = x, blocks
                bank = None
            else:
                bank = (blocks[prelude_blocks.shape[0] + 1:], unweighted_rms_norm(x.astype(mx.float32)))
                x, blocks = prelude_x, prelude_blocks
        if visit in requested and visit < len(text_model.layer_visits):
            captures[visit] = x  # PRE-layer state
        messages = None
        if bank is not None and index < core.stop:
            messages = text_model.message_input(bank, (visit - core.start) % num_passes_index)
        x, blocks = layer(x, blocks, cache=next(caches), conv_mask=conv_mask, messages=messages)
    h = text_model.final_input(blocks, unweighted_rms_norm(x.astype(mx.float32)))[..., 0, :]
    normalized = text_model.norm(h).astype(x.dtype)
    if len(text_model.layer_visits) in requested:
        captures[len(text_model.layer_visits)] = normalized
    return h, captures, normalized


def run_capture(post_layer: bool):
    cache = model.make_cache()
    if not post_layer:
        text_model._run_loop_captured = pre_layer_captures
    else:
        text_model._run_loop_captured = real_run_loop_captured
    facade = DFlash2Target(model)
    out = facade(tokens, cache=cache, capture_layer_ids=ids, logits_last=True)
    hidden = mx.concatenate(out.hidden_states, axis=-1)
    bonus = int(mx.argmax(out.logits[0, -1]).item())
    return facade, out, hidden, bonus

from client import jl, ROOT
p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
tokens = mx.array(p["tokens"], dtype=mx.int32)[None]
ids = list(draft.config.target_layer_ids)

for post in [True, False]:
    facade, out, hidden, bonus = run_capture(post)
    print(f"\n=== post_layer={post} bonus={bonus} hidden_shape={hidden.shape}")
    # quick draft proposal check: first draft round
    draft_cache = draft.reset(facade)
    sampler = lambda logits: mx.argmax(logits, axis=-1)
    masks = mx.full((1, 3), int(draft.config.mask_token_id), dtype=mx.int32)
    anchor = mx.array([bonus], dtype=mx.int32)
    block = mx.concatenate([anchor[:, None], masks], axis=1)
    draft_hidden = draft._hidden(block, hidden, draft_cache)[:, 1:]
    sel_path = draft.candidate_selector.select(draft_hidden, draft._logits(draft_hidden), anchor, sampler)
    print("  selector path:", sel_path.reshape(-1).tolist())
