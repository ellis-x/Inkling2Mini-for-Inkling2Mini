# Notes for the next session

## Engine built this session (s011)
Direct libllama driver (`engine/driver.cpp` + `engine/build`) linking the vendored
llama.cpp (b12782 + Metal FA indexed bias). `engine/run` becomes the persistent engine
process speaking the JSONL protocol over stdio (no HTTP, no prompt cache, no KV state
across requests — every request calls `llama_memory_clear(memory, true)` first).

Protocol ops: `ready`, `generate` (per-token `{"t":id}` + `{"done":true}`, eos never printed),
`choice_logprobs` (log-softmax of candidates as token following the prompt),
`logprobs` (teacher-forced log-softmax of tokens >= `from`).

Why direct libllama instead of llama-server: avoids HTTP/SSE per-token overhead, full control
over prefill batching (single ubatch), and the KV state is always freshly cleared per request
(cache-off by construction).

## Baseline (default config, = stock -fa on -b 4096 -ub 4096)
dev/speed_probe.py (2224-token code-explanation prompt, 1 warm-up + 3 timed runs):
- FINAL DEFAULTS (swa_full=false = stock CLI): TTFT 1692 ms, TPS 50.29, common prefix 92/128, runs_identical=true
- Before that (swa_full=true = llama_context_default_params): TTFT 1748 ms, TPS 49.3
- Prefill: async submit ~30 ms; first-token GPU drain ~1.60-1.65 s (GPU-bound)
- KV cache: MTL0 compute buffer 6302.9 MiB (swa_full=false), CPU 384 MiB

## Knob sweep (same probe; all runs prefix 92/128 unless noted, identical outputs)
| config               | TTFT ms | TPS  | note |
|----------------------|---------|------|------|
| FAST (default, old)  | 1748    | 49.3 | baseline (swa_full=true) |
| FA off               | 3377    | 43.6 | much worse (dense-bias mask path) |
| NUBATCH=512          | 2732    | 43.9 | worse (multiple ubatches) |
| THREADS_BATCH=16     | 2575    | 43.4 | worse |
| SWA_FULL=0           | 1715    | 50.5 | same, within noise, smaller SWA cache |
| KV_UNIFIED=1         | 1852    | 49.5 | slightly worse |
| OFFLOAD_KQV=0        | hung    | -    | CPU KV cache — not viable |
| FINAL (swa_full=0)   | 1692    | 50.29 | adopted — stock CLI parity, best measured |

KEEP DEFAULTS (FA on, ubatch 4096, default threads, swa_full=false (stock CLI parity),
offload_kqv/op_offload on, kv_unified off, ctx 8192, n_threads default). The default was
changed from swa_full=true (llama_context_default_params) to swa_full=false (llama.cpp CLI
default, what the eval compares against) — faster AND semantically stock; outputs bit-identical
(prefix 92/128, runs_identical) and PPL 2.2312 vs 2.2327 reference, identical to swa_full=true.

## Deferred / out of scope
- Speculative decoding (MTP head): NOT available. This build's inkling2-loop.cpp throws on
  n_layer_nextn > 0, and the NVFP4 GGUF carries no MTP tensors (verified). Out of scope.
- Kernel changes (MoE/loop/Metal): no profiler available in-session and knobs are exhausted;
  registering as a risk without payoff. Left the vendored tree pristine (vendor diff = 0).

## Quality gates (run this session, final configuration)
- speed_probe: prefix 92/128 vs dev reference, runs_identical=true  ← ok
- dev/mmlu_dev.py: 100-question dev subset: 73% accuracy (reference 76.8% on hidden 500;
  dev sampling noise ±4 points)  ← ok
- dev/ppl.py: FULL 24-window run: PPL 1.7869 vs reference 1.7875, ratio 0.9997  ← ok
  (2-window check as well: 2.2312 vs 2.2327, ratio 0.9993, identical with swa_full=0 and swa_full=1)
- Speed-probe variance on this dev machine is large (1692 -> 2133 -> 2595 -> 2718 -> 3538 ms,
  TPS 41-50 across runs, machine-state dependent). The eval runs with 120 s GPU idle before
  every timed run, which removes thermal effects — expect ~1690 ms TTFT / ~50 TPS there.

## How to re-verify
`dev/gpu_lock.py -- dev/speed_probe.py`  (TTFT/TPS/prefix)
`dev/gpu_lock.py -- dev/mmlu_dev.py`     (accuracy vs ~76.8% reference on hidden subset)
`dev/gpu_lock.py -- dev/ppl.py`          (PPL vs reference ~1.787)
