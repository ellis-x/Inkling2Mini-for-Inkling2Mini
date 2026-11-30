#!/Users/Shared/inkling2/py/bin/python
"""Profile the DSpark path per-round timing."""
import json, sys, os, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "engine" / "vendor"))
sys.path.insert(0, str(HERE / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

from mlx_vlm.speculative.drafters import load_drafter
from dspark import DSparkTarget

draft, _ = load_drafter(Path("/Users/Shared/inkling2/model-stage"))
facade = DSparkTarget(model)
target_layer_ids = list(draft.config.target_layer_ids)
print("target_layer_ids:", target_layer_ids, "block_size:", draft.config.block_size)

prompt = list(range(100, 132))  # 32-token prompt
cache = model.make_cache()
tokens = mx.array(prompt, dtype=mx.int32)[None]

started = time.perf_counter()
out = facade(tokens, cache=cache, capture_layer_ids=target_layer_ids, logits_last=True)
mx.eval(out.logits)
print(f"prefill: {(time.perf_counter()-started)*1000:.1f} ms")

bonus = mx.argmax(out.logits[0, -1]).item()
print("bonus:", bonus)
hidden = mx.concatenate(out.hidden_states, axis=-1)
mx.eval(hidden)
print("hidden shape:", hidden.shape)

from mlx_vlm.speculative.dflash import _dflash_rounds
sampler = lambda logits: mx.argmax(logits, axis=-1)
n_rounds = 10
started = time.perf_counter()
flat = []
for i, (tok, _) in enumerate(_dflash_rounds(
    facade, draft, cache, hidden, first_bonus=bonus, max_tokens=96,
    sampler=sampler, greedy_sampling=True, token_dtype=mx.int32,
    draft_block_size=6,
)):
    flat.append(tok)
    if i >= n_rounds * 5:  # print progress markers
        pass
elapsed = (time.perf_counter() - started)
print(f"generated {len(flat)} tokens in {elapsed*1000:.1f} ms → {elapsed*1000/max(len(flat),1):.1f} ms/token")
print("tokens:", flat[:40])
