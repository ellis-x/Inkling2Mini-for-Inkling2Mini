#!/Users/Shared/inkling2/py/bin/python
"""A/B: default flat tail vs ENGINE_RAW_ARGMAX=1, same prompt, 128 tokens."""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")
PROMPT_FILE = ROOT / "dev/speed_prompts.jsonl"
p = [json.loads(l) for l in PROMPT_FILE.read_text().splitlines() if l.strip()][0]
PROMPT = p["tokens"]
MAX_NEW = int(sys.argv[1]) if len(sys.argv) > 1 else 128


def run_engine(env_override):
    env = {**os.environ, "ENGINE_MODEL": MODEL, "ENGINE_CACHE": os.environ.get("ENGINE_CACHE", str(ROOT / ".engine-cache")),
           "PYTHON": "/Users/Shared/inkling2/py/bin/python"}
    env.update(env_override)
    p2 = subprocess.Popen([str(ROOT / "engine/run"), "--model", MODEL], cwd=ROOT, env=env,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    assert json.loads(p2.stdout.readline()).get("ready")
    t0 = time.perf_counter()
    p2.stdin.write((json.dumps({"op": "generate", "tokens": PROMPT, "max_new_tokens": MAX_NEW, "eos": 200006}) + "\n").encode())
    p2.stdin.flush()
    toks = []
    while True:
        raw = p2.stdout.readline()
        assert raw, "engine exited"
        d = json.loads(raw)
        if d.get("done"):
            break
        if "t" in d:
            toks.append(d["t"])
    p2.stdin.close()
    p2.wait(timeout=60)
    return toks


default_toks = run_engine({"ENGINE_RAW_ARGMAX": "0"})
print(f"default: {len(default_toks)} tokens")
raw_toks = run_engine({"ENGINE_RAW_ARGMAX": "1"})
print(f"raw_argmax: {len(raw_toks)} tokens")

if default_toks == raw_toks:
    print("TOKENS IDENTICAL")
else:
    n = min(len(default_toks), len(raw_toks))
    n_diff = sum(1 for i in range(n) if default_toks[i] != raw_toks[i])
    print(f"DIVERGENCE: {n_diff} differing tokens over {n}")
    for i in range(n):
        if default_toks[i] != raw_toks[i]:
            print(f"  token {i}: default={default_toks[i]} raw={raw_toks[i]}")
    if len(default_toks) != len(raw_toks):
        print(f"  length: default={len(default_toks)} raw={len(raw_toks)}")
