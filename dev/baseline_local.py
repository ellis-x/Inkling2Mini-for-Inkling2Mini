#!/Users/Shared/inkling2/py/bin/python
"""Measure llama-server baseline TTFT/TPS like the hidden eval, on the dev speed prompt."""
import json, time, sys
from pathlib import Path
from transformers import AutoTokenizer
import urllib.request
import threading

ROOT = Path(__file__).resolve().parent.parent
MODEL = "/Users/Shared/inkling2/model-stage"
tok = AutoTokenizer.from_pretrained(MODEL)
p = [json.loads(l) for l in (ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()][0]
text = tok.decode(p["tokens"])

def timed_run():
    body = json.dumps({"prompt": text, "stream": True, "n_predict": 128, "temperature": 0,
                       "stop": ["<|end_of_turn|>"]}).encode()
    req = urllib.request.Request("http://127.0.0.1:18099/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    last = None
    n = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            content = d.get("content")
            if content is None and "choices" in d:
                content = d["choices"][0].get("text")
            if content is None:
                continue
            t = time.perf_counter()
            if first is None:
                first = t
            last = t
            n += 1
    ttft = first - start if first else None
    tps = (n - 1) / (last - first) if first and last and n > 1 else None
    return ttft, tps, n

json.dump({}, open("dev/.tmp", "w")) if False else None
for i in range(4):
    ttft, tps, n = timed_run()
    print(json.dumps({"run": i, "ttft_ms": round(1000 * ttft, 1), "tps": round(tps, 2), "tokens": n}), flush=True)
