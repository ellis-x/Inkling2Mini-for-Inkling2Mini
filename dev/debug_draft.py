#!/Users/Shared/inkling2/py/bin/python
"""Debug the DFlash2 integration: captures, fc projection, first draft round."""
import json, os, sys
from pathlib import Path
import mlx.core as mx

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "engine" / "vendor"))
sys.path.insert(0, str(HERE / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mlx_lm.utils import load_model
MODEL = "/Users/Shared/inkling2/model-stage"
model, _config = load_model(Path(MODEL))
model.eval()

from mlx_vlm.speculative.drafters import load_drafter
from dflash2 import DFlash2Target
draft, _kind = load_drafter("/Users/Shared/inkling2/dflash2")
print("draft config:", draft.config.model_type, "layers:", draft.config.num_hidden_layers, "hidden:", draft.config.hidden_size, flush=True)

facade = DFlash2Target(model)
draft.valid_vocab_size = model.args.text.vocab_size

from client import jl, ROOT
p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
tokens = mx.array(p["tokens"], dtype=mx.int32)[None]
cache = model.make_cache()

ids = list(draft.config.target_layer_ids)
out = facade(tokens, cache=cache, capture_layer_ids=ids, logits_last=True)
print("logits shape:", out.logits.shape, flush=True)
bonus = int(mx.argmax(out.logits[0, -1]).item())
print("first greedy bonus token:", bonus, flush=True)

hidden = mx.concatenate(out.hidden_states, axis=-1)
print("hidden shape:", hidden.shape, flush=True)

from mlx_vlm.speculative.dflash import _dflash_rounds
draft_cache = draft.reset(facade)

# h_ctx path
h_ctx = draft.hidden_norm(draft.fc(hidden))
print("h_ctx rms:", float(mx.sqrt(mx.mean(h_ctx.astype(mx.float32) ** 2)).item()), "shape:", h_ctx.shape, flush=True)

# Check the captures themselves
for i, cap in zip(ids, out.hidden_states):
    print(f"capture[{i}] shape {cap.shape} rms {float(mx.sqrt(mx.mean(cap.astype(mx.float32) ** 2)).item()):.3f} last_token: {cap[0, -1, :].reshape(-1)[:5].tolist()}", flush=True)

# draft round 1 with introspection
sampler = lambda logits: mx.argmax(logits, axis=-1)
draft_cache2 = draft.reset(facade)
masks = mx.full((1, 3), int(draft.config.mask_token_id), dtype=mx.int32)
anchor = mx.array([bonus], dtype=mx.int32)
block = mx.concatenate([anchor[:, None], masks], axis=1)
draft_hidden = draft._hidden(block, hidden, draft_cache2)[:, 1:]
draft_logits = draft._logits(draft_hidden)
print("draft_logits shape:", draft_logits.shape, "dtype:", draft_logits.dtype, flush=True)
top = mx.argpartition(draft_logits[0, 0], -8)[-8:]
print("draft top-8 logits at pos 0:", [(int(t), float(draft_logits[0, 0, t])) for t in mx.sort(draft_logits[0, 0, top])[-8:][::-1].tolist()] if False else "", flush=True)
for pos in range(draft_hidden.shape[1]):
    row = draft_logits[0, pos]
    topids = mx.argsort(row)[::-1][:8]
    print(f"pos {pos}: top8 ids={topids.tolist()}", flush=True)
    print(f"  rms row={float(mx.sqrt(mx.mean(row.astype(mx.float32)**2)).item()):.3f}", flush=True)

# candidate selector
sel = draft.candidate_selector
print("selector top_k:", sel.top_k, "softcap mode:", draft.selector_softcap_mode, flush=True)
sel_path = sel.select(draft_hidden, draft_logits, anchor, sampler)
print("selector path:", sel_path.reshape(-1).tolist(), flush=True)

# draft round 1
sampler = lambda logits: mx.argmax(logits, axis=-1)
gen = _dflash_rounds(
    facade, draft, cache, hidden, first_bonus=bonus, max_tokens=8,
    sampler=sampler, greedy_sampling=True, token_dtype=mx.int32,
)
toks = []
for tok, _ in gen:
    toks.append(tok)
    print("round token:", tok, flush=True)
print("acc:", list(getattr(draft, "accept_lens", [])), "drafted:", list(getattr(draft, "draft_lens", [])), flush=True)
