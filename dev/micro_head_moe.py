#!/Users/Shared/inkling2/py/bin/python
"""Micro-benchmark: lm_head+softcap+argmax and the MLP section, eager-timed."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import mlx.core as mx
from mlx_lm.utils import load_model

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

hidden_size = 2304
vocab = model.args.text.vocab_size
unpadded = model.args.text.unpadded_vocab_size
softcap = model.args.text.final_logit_softcapping
print("vocab", vocab, "unpadded", unpadded, "softcap", softcap)

hidden = mx.random.normal((1, 1, hidden_size), dtype=mx.bfloat16)

def time_op(fn, n=50, name=""):
    for _ in range(5):
        fn()
    mx.eval(hidden)
    t = time.perf_counter()
    for _ in range(n):
        r = fn()
        mx.eval(r if r is not None else hidden)
    t = time.perf_counter() - t
    print(f"{name:44s} {t/n*1000:8.3f} ms")

def head():
    logits = model.lm_head(hidden)
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., :unpadded]
    return mx.argmax(logits[0, -1], axis=-1)

time_op(head, name="lm_head+softcap+argmax (as in engine)")

def head_no_softcap():
    logits = model.lm_head(hidden)
    return mx.argmax(logits[0, -1].astype(mx.float32)[..., :unpadded], axis=-1)

time_op(head_no_softcap, name="lm_head+argmax (no softcap)")

def head_matmul_only():
    return model.lm_head(hidden)

time_op(head_matmul_only, name="lm_head matmul only")

def head_cast_argmax():
    logits = model.lm_head(hidden)
    return mx.argmax(logits[0, -1].astype(mx.float32)[..., :unpadded], axis=-1)

time_op(head_cast_argmax, name="matmul+cast+argmax")
