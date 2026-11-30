#!/Users/Shared/inkling2/py/bin/python
"""In-process prefill timing: lazy build vs async dispatch vs drain, + fixed GPU work.

Usage: dev/gpu_lock.py -- dev/prefill_probe.py [--matmul SIZE]
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")
p = json.loads(open(str(ROOT / "dev/speed_prompts.jsonl")).readline())
prompt = p["tokens"]

matmul_size = int(sys.argv[sys.argv.index("--matmul") + 1]) if "--matmul" in sys.argv else 0

model, _ = load_model(Path(MODEL))
model.eval()
t_load0 = time.perf_counter()

def build(prompt):
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    cache = model.make_cache()
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    return tokens, cache, logits

def tiny_build():
    tokens = mx.array([p["tokens"][0], p["tokens"][1], p["tokens"][2], p["tokens"][3]], dtype=mx.int32)[None]
    cache = model.make_cache()
    hidden = model.model.language_model(tokens, cache=cache)
    last = hidden[:, -1:, :]
    logits = model.lm_head(last)
    softcap = model.args.text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    logits = logits[..., : model.args.text.unpadded_vocab_size]
    return tokens, cache, logits

def run(prompt, matmul_size, tag):
    # warmup
    t = build(prompt)
    mx.eval(t[2])
    mx.eval(t[0])
    # timed runs: lazy build (no eval), then async_eval, then wait
    build_ts, async_ts, wait_ts, total_ts = [], [], [], []
    for _ in range(5):
        t0 = time.perf_counter()
        tokens, cache, logits = build(prompt)
        t1 = time.perf_counter()
        m_out = None
        if matmul_size:
            a = mx.random.normal((matmul_size, matmul_size), dtype=mx.bfloat16)
            b = mx.random.normal((matmul_size, matmul_size), dtype=mx.bfloat16)
            m_out = mx.matmul(a, b)
            mx.async_eval(m_out)
        t2 = time.perf_counter()
        mx.async_eval(logits)
        t3 = time.perf_counter()
        mx.eval(logits)
        t4 = time.perf_counter()
        build_ts.append((t1 - t0) * 1000)
        async_ts.append((t3 - t2) * 1000)
        wait_ts.append((t4 - t3) * 1000)
        total_ts.append((t4 - t0) * 1000)
        if m_out is not None:
            mx.eval(m_out)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    print(json.dumps({
        "tag": tag,
        "lazy_build_ms": round(med(build_ts), 2),
        "async_dispatch_ms": round(med(async_ts), 2),
        "wait_after_dispatch_ms": round(med(wait_ts), 2),
        "total_abs_ms": round(med(total_ts), 2),
        "spread_total_ms": [round(x, 1) for x in total_ts],
    }))

run(prompt, 0, "real_prefill_default")
if matmul_size:
    # also time the matmul alone, to attribute its GPU cost
    a = mx.random.normal((matmul_size, matmul_size), dtype=mx.bfloat16)
    b = mx.random.normal((matmul_size, matmul_size), dtype=mx.bfloat16)
    t0 = time.perf_counter()
    out = mx.matmul(a, b)
    mx.async_eval(out)
    mx.eval(out)
    print(json.dumps({"matmul_size": matmul_size, "matmul_gpu_ms": round((time.perf_counter() - t0) * 1000, 1)}))
    run(prompt, matmul_size, f"real_prefill_+{matmul_size}")
run([p["tokens"][0], p["tokens"][1], p["tokens"][2], p["tokens"][3]], 0, "tiny_prefill_4tok")
