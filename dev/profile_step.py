#!/Users/Shared/inkling2/py/bin/python
"""Capture a Metal trace of a few decode steps and report kernel timings."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = "/Users/Shared/inkling2/model-stage"

def main():
    import faststep
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/step_trace.gputrace"
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    model, _ = load_model(Path(MODEL))
    model.eval()
    p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
    prompt = p["tokens"]
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    cache = model.make_cache()
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    first = int(mx.argmax(logits[0, -1]).item())

    from faststep import FlatSession, _default_capacity
    capacity = _default_capacity(len(prompt), 128)
    session = FlatSession(model, cache, capacity=capacity, window=1024)

    # steady-state steps
    tok = first
    for _ in range(3):
        tok = session.step_next(mx.array([tok], dtype=mx.int32))
    mx.eval(mx.zeros([1]))
    t0 = time.perf_counter()
    for _ in range(n_steps):
        tok = session.step_next(mx.array([tok], dtype=mx.int32))
    dt = (time.perf_counter() - t0) / n_steps
    print(f"step time: {dt*1000:.2f} ms (untraced)")

    # Now trace n_steps
    tok = first
    mx.metal.start_capture(out_path)
    for _ in range(n_steps):
        tok = session.step_next(mx.array([tok], dtype=mx.int32))
    mx.metal.stop_capture()
    print("trace written:", out_path)

if __name__ == "__main__":
    main()
