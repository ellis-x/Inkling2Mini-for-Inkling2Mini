"""A small client for the engine protocol (see ENGINE_CONTRACT.md), timing lines the way the hidden harness does."""
import json, os, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("ENGINE_MODEL", "/Users/Shared/inkling2/model-stage")


class Engine:
    def __init__(self, extra_env=None):
        env = {**os.environ, "ENGINE_MODEL": MODEL, "ENGINE_CACHE": os.environ.get("ENGINE_CACHE", str(ROOT / ".engine-cache")),
               "PYTHON": "/Users/Shared/inkling2/py/bin/python", **(extra_env or {})}
        Path(env["ENGINE_CACHE"]).mkdir(exist_ok=True)
        t = time.perf_counter()
        self.p = subprocess.Popen([str(ROOT / "engine/run"), "--model", MODEL], cwd=ROOT, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        assert json.loads(self.p.stdout.readline()).get("ready"), "engine did not report ready"
        self.load_seconds = time.perf_counter() - t

    def _send(self, obj):
        t = time.perf_counter()
        self.p.stdin.write((json.dumps(obj) + "\n").encode())
        self.p.stdin.flush()
        return t

    def _read(self):
        raw = self.p.stdout.readline()
        if not raw:
            raise RuntimeError(f"engine exited ({self.p.poll()})")
        return time.perf_counter(), json.loads(raw)

    def generate(self, tokens, max_new_tokens=128, eos=200006):
        start = self._send({"op": "generate", "tokens": tokens, "max_new_tokens": max_new_tokens, "eos": eos})
        toks, ts = [], []
        while True:
            t, d = self._read()
            if d.get("done"):
                return start, toks, ts
            toks.append(d["t"])
            ts.append(t)

    def choice_logprobs(self, tokens, candidates):
        self._send({"op": "choice_logprobs", "tokens": tokens, "candidates": candidates})
        return self._read()[1]["lp"]

    def logprobs(self, tokens, start):
        self._send({"op": "logprobs", "tokens": tokens, "from": start})
        return self._read()[1]["lp"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
