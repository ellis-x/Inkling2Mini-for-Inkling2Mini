#!/Users/Shared/inkling2/py/bin/python
"""Interleaved A/B/C TTFT measurement at engine level.

Usage: dev/gpu_lock.py -- python dev/ab_ttft.py VARIANT_SPEC... ROUNDS
  VARIANT_SPEC = name=env k=v,env k=v ...
  Example: off=ENGINE_PREFILL_ATTN_NAX=off python=ENGINE_PREFILL_ATTN_NAX=python

Prints per-variant TTFT/total medians, spreads, first-token identity and
greedy-token identity vs the first variant (the default).
"""
import json, statistics, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from client import Engine, jl

specs = sys.argv[1].split(";")
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 8

# spec format: name=KEY=VAL,KEY2=VAL2...
variants = []
for spec in specs:
    name, env = spec.split("=", 1)
    kv = {}
    for part in env.split(","):
        if not part.strip():
            continue
        k, v = part.split("=", 1)
        kv[k] = v
    variants.append((name, kv))

p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
toks = p["tokens"]

engines = {}
for name, kv in variants:
    engines[name] = Engine(extra_env=kv)

# warm up each engine once so its compile happens outside the measurement
for name, _ in variants:
    start, toks_, ts = engines[name].generate(toks, max_new_tokens=16)

print(f"prompt tokens={len(toks)}  rounds={rounds}", flush=True)
results = {name: [] for name, _ in variants}
first_tokens = {name: [] for name, _ in variants}
for r in range(rounds):
    for name, _ in variants:
        start, toks_, ts = engines[name].generate(toks, max_new_tokens=16)
        results[name].append({
            "ttft_ms": round((ts[0] - start) * 1000, 1),
            "total_ms": round((ts[-1] - start) * 1000, 1),
            "n_tok": len(toks_),
            "head": toks_[:12],
        })
        first_tokens[name].append(toks_[0])
        print(f"  round {r} {name}: TTFT={results[name][-1]['ttft_ms']:.1f} ms  total={results[name][-1]['total_ms']:.1f} ms  head={toks_[:6]}", flush=True)

for name in engines:
    engines[name].close()

ref = variants[0][0]
print("\n=== summary ===")
for name, _ in variants:
    rs = results[name]
    ttfts = [r["ttft_ms"] for r in rs]
    tots = [r["total_ms"] for r in rs]
    med_ttft = statistics.median(ttfts)
    med_tot = statistics.median(tots)
    same_heads = all(r["head"] == results[ref][i]["head"] for i, r in enumerate(rs)) if ref != name else True
    identical_within = len({tuple(r["head"]) for r in rs}) == 1
    print(json.dumps({
        "variant": name,
        "n": len(rs),
        "ttft_median_ms": round(med_ttft, 1),
        "ttft_spread_ms": [round(x, 1) for x in ttfts],
        "ttft_min_max_ms": [round(min(ttfts), 1), round(max(ttfts), 1)],
        "total_median_ms": round(med_tot, 1),
        "greedy_head_matches_default_per_round": same_heads,
        "greedy_head_identical_within_variant": identical_within,
    }, indent=1))
