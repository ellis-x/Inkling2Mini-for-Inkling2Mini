import json, subprocess, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
env = {**os.environ, "ENGINE_MODEL": "/Users/Shared/inkling2/model-stage",
       "ENGINE_CACHE": str(ROOT / ".engine-cache"), "PYTHON": "/Users/Shared/inkling2/py/bin/python",
       "ENGINE_BACKEND": os.environ.get("ENGINE_BACKEND", "mlx_lm")}
p = subprocess.Popen([str(ROOT / "engine/run"), "--model", "/Users/Shared/inkling2/model-stage"],
                     cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, bufsize=0)
ready = json.loads(p.stdout.readline())
print("ready", ready, flush=True)
row = json.loads(open(ROOT / "dev/mmlu_dev.jsonl").readline())
print("prompt len", len(row["tokens"]), "candidates", row["candidates"])
p.stdin.write((json.dumps({"op": "choice_logprobs", "tokens": row["tokens"], "candidates": row["candidates"]}) + "\n").encode())
p.stdin.flush()
print(p.stdout.readline().decode(), flush=True)
p.stdin.close()
err = p.stderr.read()
print("STDERR:", err.decode()[-3000:], flush=True)
print("exit", p.wait(timeout=60))
