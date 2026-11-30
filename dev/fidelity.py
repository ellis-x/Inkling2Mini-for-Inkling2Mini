#!/Users/Shared/inkling2/py/bin/python
"""Compute ROUGE-L (token-level F1 on LCS) of engine output vs reference for the dev speed prompts."""
import json, sys
from client import Engine, jl, ROOT

def rouge_l(ref, hyp):
    # token-level LCS based F1: recall = LCS/len(ref), precision = LCS/len(hyp)
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return 0.0
    # LCS DP (memory-heavy but n,m small)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[n][m]
    if lcs == 0:
        return 0.0
    recall = lcs / n
    precision = lcs / m
    return 2 * precision * recall / (precision + recall)

rows = jl(ROOT / "dev/speed_prompts.jsonl")
e = Engine()
for i, p in enumerate(rows):
    start, toks, ts = e.generate(p["tokens"], 128)
    ref = p.get("ref_output")
    if ref is None:
        print(json.dumps({"prompt": i, "note": "no reference output in dev prompt file; skipped"}), flush=True)
        continue
    r = rouge_l(ref, toks)
    print(json.dumps({"prompt": i, "ref_len": len(ref), "out_len": len(toks), "rouge_l": round(r, 4)}), flush=True)
e.close()
