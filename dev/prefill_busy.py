#!/Users/Shared/inkling2/py/bin/python
"""Sample GPU utilization (ioreg AGXAccelerator) while the engine prefills and decodes.

Usage: dev/gpu_lock.py -- dev/prefill_busy.py [--runs N]

Prints a JSON summary: prefill-phase and decode-phase utilisation traces,
together with engine-level timings (TTFT, per-token latencies).
"""
import json, re, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))

from client import Engine, jl

samples = []          # (abs_time, device_util_pct)
stop = threading.Event()

def sample():
    while not stop.is_set():
        t0 = time.perf_counter()
        try:
            out = subprocess.check_output(
                ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
                stderr=subprocess.DEVNULL,
            ).decode()
            m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
            samples.append((time.perf_counter(), int(m.group(1)) if m else None))
        except Exception:
            samples.append((time.perf_counter(), None))
        dt = time.perf_counter() - t0
        if dt < 0.02:
            time.sleep(0.02 - dt)

t = threading.Thread(target=sample, daemon=True)
t.start()

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
e = Engine()
print("engine ready", flush=True)
runs = []
for i in range(3):
    start, toks, ts = e.generate(p["tokens"])
    runs.append((start, ts, toks))
    print(f"run {i}: TTFT={(ts[0]-start)*1000:.1f} ms total={(ts[-1]-start)*1000:.1f} ms tokens={len(toks)}", flush=True)
stop.set()
t.join(timeout=5)
e.close()

import statistics

def slice_stats(a, b):
    pts = [u for tt, u in samples if u is not None and a <= tt <= b]
    if not pts:
        return None
    return {
        "mean": round(statistics.mean(pts), 1),
        "median": round(statistics.median(pts), 1),
        "max": max(pts),
        "min": min(pts),
        "n": len(pts),
    }

trace = [(round(tt - runs[0][0], 3), u) for tt, u in samples if u is not None]
report = {"runs": [], "trace_sample_count": len(trace)}
for i, (start, ts, toks) in enumerate(runs):
    prefill = slice_stats(start, ts[0])
    decode = slice_stats(ts[0], ts[-1])
    report["runs"].append({
        "run": i,
        "ttft_ms": round(1000 * (ts[0] - start), 1),
        "total_ms": round(1000 * (ts[-1] - start), 1),
        "tokens": len(toks),
        "prefill_util": prefill,
        "decode_util": decode,
    })

print(json.dumps(report, indent=1))
