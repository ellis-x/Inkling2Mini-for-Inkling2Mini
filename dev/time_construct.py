#!/Users/Shared/inkling2/py/bin/python
"""Profile the per-request FlatSession construction (in-process)."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")

model, _ = load_model(Path(MODEL))
model.eval()
text_model = model.model.language_model

p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]
tokens = mx.array(prompt, dtype=mx.int32)[None]

import faststep

for trial in range(2):
    cache = model.make_cache()
    t0 = time.perf_counter()
    hidden = text_model(tokens, cache=cache)
    mx.eval(hidden)
    t1 = time.perf_counter()
    print(f"trial {trial}: prefill+eval {(t1-t0)*1000:.1f} ms", file=sys.stderr)

    capacity = faststep._default_capacity(len(prompt), 128)
    t0 = time.perf_counter()
    session = faststep.FlatSession(model, cache, capacity=capacity, window=1024)
    t1 = time.perf_counter()
    print(f"trial {trial}: FlatSession {(t1-t0)*1000:.1f} ms (capacity={capacity}, ring_full={session.compiled and None})", file=sys.stderr)

    # time the extraction separately (same state, re-extract)
    visits = text_model.layer_visits
    sliding_set_marker = None
    t0 = time.perf_counter()
    kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = faststep._extract_flat_state(
        text_model, cache, capacity, 1024
    )
    t1 = time.perf_counter()
    print(f"trial {trial}:   _extract_flat_state {(t1-t0)*1000:.1f} ms", file=sys.stderr)

    t0 = time.perf_counter()
    session.compiled(
        mx.array([1], dtype=mx.int32).reshape(1),
        session.kv_flat, session.conv_flat, session.off_flat, session.idx_flat,
    )
    t1 = time.perf_counter()
    print(f"trial {trial}:   first step call (build+enqueue) {(t1-t0)*1000:.1f} ms", file=sys.stderr)

    # steady step call
    tok_val = session.step_next_lazy(mx.array([1], dtype=mx.int32).reshape(1))
    t0 = time.perf_counter()
    tok_val = session.step_next_lazy(tok_val.reshape(1))
    t1 = time.perf_counter()
    print(f"trial {trial}:   steady step call {(t1-t0)*1000:.1f} ms", file=sys.stderr)
