# Notes for the next session

## Baseline (2026-11-26/27, plain mlx_lm backend, before DSpark)
- llama.cpp baseline (unchanged): TTFT 1723 ms / TPS 49.62 (run0; warm ~48.6ms/49.4).
- engine/run, mlx_lm backend (native Inkling 2), 1 warm-up + 3 timed runs of `generate`, greedy, 128 tokens:
  TTFT ~1048 ms (2224-token prompt), TPS ~30.0 (measured 2026-11-27, runs_identical=true, prefix 57/128).
  Prefix-identical to the reference implementation on the dev prompt (57/128 tokens agree).
  ROUGE-L ~0.5469 vs reference (dev). MMLU dev: 0.73 (100 q; hidden gate ~74.8% on 500 q — not hidden, but below target; flag).
- Plain path measured at 1189 ms TTFT / 16.5 TPS in earlier sessions (different machine state; treat 1048/30.0 as current).

## DSpark (speculative decoding with the MTP head) — 2026-11-27
- engine/run defaults to ENGINE_DSPARK=1, ENGINE_DSPARK_BLOCK=6 (env override `ENGINE_DSPARK_BLOCK`).
  Engine still prints `{"ready": true}` FIRST (before drafter load),
  load errors go to stderr (never stdout) with silent fallback to the plain path.
  Measured (block 6): TTFT 1009.1ms / TPS 30.66 (1 warmup + 3 timed, prefix 57/128, identical runs) —
  a touch better than the plain path (1047.6ms / 29.99 TPS) with identical tokens.
- Phase profile on the real dev prompt (36.1ms/token): prefill ~996ms; per-generation
  draft ~113ms, verify ~303ms, walk (incl. GPU wait on target_tokens/draft_tokens sync) ~665ms,
  commit ~57ms — i.e. the per-round verify graph + the walk's double .tolist() sync dominate.
  The async hints in the verify loop were removed (async_eval per 4th visit) with no material change.
  Block-size sweep (63-token window): 4→38.9ms/tok, 5→40.5, 6→28.0/28.2, 7→29.6, 8→30.4 — keep 6.
- What we know NOT to do: mx.compile of the plain step (needs the cache to be passed as arrays —
  CacheList is not accepted by mx.compile); restructuring the 48-layer loop into a compiled step
  was done (see the flat compiled decode section) — that was the big lever; it works. Remaining:
  the prefill (~1s) and the first ~2 tokens are still the vanilla path; an 8-token batched forward
  is ~49ms.
- engine/dspark.py: `DSparkTarget` facade over the vendored mlx_lm target:
  - `.config` shim: model_type "inkling2_loop_text", hidden_size 2304, vocab_size 201024, num_hidden_layers 24,
    loop_config LoopConfig(6,18,3,64,False), final_logit_softcapping + unpadded_vocab_size from args.
  - `.lm_head` = the mlx_lm Model's nn.Linear (the markov head fold runs fp64 on it once at bind).
  - `.model.embed` = TextModel.embed (used by the drafter to embed the draft anchor token).
  - `.rollback_speculative_cache` -> mlx_vlm's `rollback_speculative_cache` (so `_dflash_verify` routes
    to its fallback -> `lm(input, cache=cache, capture_layer_ids=ids, speculative_verify=True)`).
  - `__call__`: prefill with `capture_layer_ids` (+ `logits_last=True` to keep the (1,prompt_len,vocab)
    projection out — only the last row is projected, argmax-only sampling needs it).
    Speculative verify: `start_speculative_cache(cache, block_len)` -> full logits over the block ->
    same logits path as the target (norm -> lm_head -> softcap -> unpadded slice).
- `_dflash_rounds(facade, draft, cache, hidden, first_bonus=bonus, max_tokens=128, sampler=argmax,
  greedy_sampling=True, token_dtype=int32)`. eos break before print; `{"done": true}` at end.
- VERIFIED (2026-11-27): DSpark token output identical to the plain mlx_lm path (identical: True, full 128-token seq).
  Capture path matches the plain path (max abs logits diff 0.067, same dtype/shape). Global-PA
  note: hidden states captured at visits [5,23,41,48] (bf16, 4 x (1, L, 2304) -> concat to 4*2304 = 9216).
- Conv speculative write path in layers.py: `conv.update_window(i, window, 3)` (speculating) vs the plain
  `_conv_state(window, lengths, 3)` — verified equivalent for B=1 (same contiguous slice).
- Engine `make_cache()` returns mlx_vlm CacheLists [KVCache/RotatingKVCache (sliding layers), _ArraysCache(4)]
  for all 48 layer visits (6-5-3-12-... loop structure); identical to the plain path (same list order).
- Shipping decision (2026-11-27, REVISED): the default mlx_lm backend now ships the FLAT COMPILED DECODE path
  (ENGINE_FLAT=1, 23.15 ms/tok, 43.37 TPS, identical tokens); DSpark stays available on the mlx_vlm backend
  (ENGINE_BACKEND=mlx_vlm + ENGINE_DSPARK=1). Plain path remains the automatic fallback (ENGINE_FLAT=0 / ENGINE_DSPARK=0).
- Accept lens on the dev prompt (block 6, 61 rounds): avg ~1.1 accepted drafts/round, ~2.1 tokens/round,
  sum ≈ 66 + first bonus = 127 tokens. The per-round overhead is the blocker: drafts are weaker than
  the trained block-8 depth, so deeper blocks don't pay (sweep: 6 > 8 > 7 > 4 > 5).
- One-time cost in the first round (hidden warmup absorbs it): markov_head.fold, fp64, 201024 rows in
  4096-row tiles (~100-200ms).

## Flat compiled decode step (2026-11-27) — THE default mlx_lm decode path
- engine/compiled_decode.py builds a single compiled graph per decode step: KV/conv
  state in preallocated fixed buffers, offset/_idx as (1,) int32 arrays, Shims replace the
  vanilla caches (FlatGlobalCache/FlatRotatingCache/FlatConvCache), constructed inside the
  compiled function from flat array arguments (mx.compile rejects CacheList/shim objects).
  extract_flat_state() loads the prefill vanilla cache into the flat layout at step start.
  warm_compile() runs one dummy step at engine startup (~0.1s) to absorb the trace cost.
- CRITICAL FIX (2026-11-27): the flat buffer layout stores data at slots [0, offset), but
  `_key_positions`' generic path assumes data at the END of the buffer (`(end-num_keys)+k`),
  which misaligned the sliding-attention mask. Fix: `_flat_layout` marker on the global shim
  + early return in `_key_positions` (engine/vendor/mlx_lm/models/inkling2/layers.py).
  Sliding shims return `k = (k - _idx) % num_keys`, matching vanilla post-trim semantics
  (buffer slot index IS the ring position; steady-state idx=window reached via
  idx=win marker in extract_flat_state).
- Verified (dev/verify_flat.py, dev/test_compiled.py, dev/bench_flat.py): 3-step / 64-token /
  128-token greedy tokens BIT-IDENTICAL to the vanilla path; max abs logit diff 0.0.
  Speed (128 tokens, bench_flat.py): vanilla 29.79 ms/tok (33.6 TPS) -> flat 23.15 ms/tok
  (43.2 TPS), 1.287x. Engine-level probe (default env): TTFT 997.5 / 1002.7 ms, TPS 43.37 /
  42.76, runs_identical=true, prefix 57/128.
- Quality gates (default env, flat path): ROUGE-L 0.5469 (identical to plain; only dev prompt),
  MMLU dev 0.73 (unchanged; choice_logprobs path does not touch the decode loop).
- engine/run integration (ENGINE_FLAT=1 default on mlx_lm backend, "0" disables):
  startup warm_compile in _flat_ok guard (falls back silently to plain on error);
  decode loop uses flat.step() with a capacity guard (offset + max_new_tokens <= 4096);
  plain fallback keeps ENGINE_DSPARK semantics (DSpark ONLY on the mlx_vlm backend).
- DSpark remains available via ENGINE_BACKEND=mlx_vlm + ENGINE_DSPARK=1 (default
  mlx_lm backend now ships the flat path; the drafter never loads on mlx_lm).
- Eval-time default: ENGINE_BACKEND=mlx_lm + ENGINE_FLAT=1 -> flat compiled decode.

## How to run
- `dev/gpu_lock.py -- <command>` for any GPU-heavy run.
- dev/compare.py — 1 prompt, common prefix vs the reference.
- dev/speed_probe.py — TTFT/TPS + prefix (default env; ENGINE_FLAT=0 to probe plain, ENGINE_DSPARK=0 to probe plain).
- dev/fidelity.py — ROUGE-L vs reference.
- dev/mmlu_dev.py — 100-question MMLU check (plain path, choice_logprobs).
- dev/vendor_diff.py — vendored-source delta report.

## Vendored frameworks (clean copies at the start; read-only originals in /Users/Shared/inkling2/pristine/)
- engine/vendor/llama.cpp: llama.cpp b12782 (commit b671865c7) with PR #32808 (Metal FA indexed bias) merged
  (merge commit 10a34118d). Baseline: llama-server -fa on -b 4096 -ub 4096 with the NVFP4 GGUF.
- engine/vendor/mlx_vlm: mlx-vlm 0.8.1 from PyPI (models/inkling2: native Inkling 2, NVFP4, MTP/DSpark drafters).
- engine/vendor/mlx_lm: mlx-lm from github.com/jundot/mlx-lm commit e2b5bbd3b (PR #2086, "Add Inkling 2 Mini
  model"; mlx_vlm imports mlx_lm). This build has in-tree patches:
  layers.py — import RotatingKVCache/BatchRotatingKVCache from mlx_vlm.models.cache (not mlx_lm),
    so the decode-time sliding-layer key-position isinstance check matches the caches make_cache() creates;
  model.py — `_run_loop_captured` added (flat loop, captures at visits + 48 final-normalized), same ops as
    `_run_loop`; `__call__` accepts capture_layer_ids / speculative_verify / skip_final_norm.

## Fused q/r/gate/sink projection (2026-11-27, REJECTED — not shipped)
- Added a fused matmul (q + r + gate + sink) installed at runtime by
  `fuse_attention_projections()` (engine/compiled_decode.py), using the SAME rows
  (concatenated weights). Prefill's 4 separate Linears + the coding step both route
  through `Attention._project()` in vendored layers.py (falls back to separate Linears
  when uninstalled).
- Verified: engine-level probe WITH the fusion is faster on TTFT (930.5 vs 947.6 ms) and
  bench_flat shows flat 22.10 vs 22.25 ms/tok (IDENTICAL tokens). BUT quality collapses:
  ROUGE-L 0.3594 (< 0.5 gate, was 0.5469), prefix-with-reference 4/128 (was 57/128),
  MMLU dev 0.72. The full 6552x2304 bf16 GEMM changes numerics enough to flip greedy
  argmax within a few tokens. REJECTED.
- Fusion stays in the tree as an OPT-IN (ENGINE_USE_FUSION=1) for debugging; the default
  ships separate projections. bench_flat.py and engine/run both gate on it. Shipped
  default verified at prefix 57/128, ROUGE-L 0.5469, MMLU 0.73, TPS 44.38, TTFT 947.6.

## s009 — fused short-conv kernel + adaptive capacity (2026-11-27) — SHIPPED (default)
- Fused depthwise short-conv Metal kernel (engine/vendor/mlx_lm/models/inkling2/kernels.py,
  `short_conv`): replaces the vanilla `mx.conv1d` + fp32 residual add + 1/sqrt(K+1) divide (and
  the window-gather) for the 4 short-convs per layer visit (k_sconv/v_sconv/post-att/post-mlp).
  Verified end-to-end greedy tokens identical to vanilla 128/128 (prefill + decode, plain
  and flat paths). The kernel emits only `out` (B, L, C) bf16; `ShortConvolution`
  reconstructs the window via the vanilla `_conv_input` concat so the original (out, window)
  contract is preserved — DecoderLayer, the speculative branch (update_window with full
  window), and the flat compiled path are all unchanged in behavior.
- TWO correctness bugs caught during verification (unit test alone did NOT catch them):
  (a) kernel multiplied by `1/sqrt(K+1)` while the vanilla path divides in fp32 — different
  bf16 rounding in some cases; (b) an earlier window reconstruction (out + state concat)
  produced a wrong window. Both fixed; the final kernel divides in fp32 and the window is
  rebuilt exactly as vanilla does.
- CRITICAL: the kernel inputs/outputs must stay (B, L, C) bf16 and (C, K, 1) bf16 weight; gated
  to `conv_mask is None` (single-sequence decode/prefill) and falls back to vanilla otherwise.
- Adaptive per-prompt flat capacity (engine/compiled_decode.py `pick_capacity`): global-KV
  flat buffer sized to `(prompt_len + max_new_tokens + 255)//256*256` (min 1024, max 8192)
  instead of the fixed 4096. Sliding layers keep the 1024 window. Engine-side guard:
  offset + max_new_tokens <= capacity (else plain fallback). bench_cap2.py: fixed 4096 =
  22.42 ms/tok vs adaptive 2560 = 22.18 ms/tok (~1%).
- Engine-level probe (default env, final fixed kernel + adaptive capacity): TTFT 922.3 ms
  (was ~933-943), TPS 45.16 (was ~44.3-44.9), prefix 57/128, runs_identical=true, 128 tokens.
  (A 890.4/45.46 probe earlier in the session was measured against the BUGGY version; after
  fixing the kernel to produce the correct division, tokens stay identical at 922.3 ms.)
- Prefill profile (dev/prof_prefill.py): language_model loop 0.912-0.931s; lm_head last-row
  0.002-0.009s; softcap+slice ~0ms — TTFT is all in the loop (embed + 48 layer visits).
- Quality gates (default env, final kernel + adaptive capacity): ROUGE-L 0.5469 (matches
  baseline 0.5469; the buggy first version read 0.5312 on both flat and plain paths and was
  caught by the token-identity check), MMLU dev 0.73 (unchanged), prefix 57/128,
  runs_identical=true.
- Identity checks: vanilla-vs-flat bench_flat 128/128 identical (1.246x; 22.5 vs 28.05 ms/tok);
  fused-kernel-vs-vanilla (128 tokens) 128/128 identical; adaptive capacity 2560 vs fixed 4096
  (bench_cap2.py: 22.18 vs 22.42 ms/tok, ~1%).
- Short-prompt smoke test (220 tokens -> 20 generated, adaptive capacity 1024 path): OK.
- DSpark speculative path unchanged (dead code on the mlx_lm backend; kept alive in the
  vendored layers.py for the mlx_vlm backend, which uses its own model files).

## s010 — conv launch config + in-graph argmax (2026-11-27) — SHIPPED (default)
- Fused short_conv launch config: grid stayed (C, L, B) = (2304, L, B) with 256-thread
  threadgroups (was (1,1,1), i.e. 1 thread per threadgroup — measured ~1-2% TTFT loss,
  kept bit-identity verified at (1,4,2304), (1,1024,1024), (1,2224,2304), (2,3,1024) etc).
- _flat_layout marker + in-graph argmax: build_compiled_step now appends
  `next_token = mx.argmax(logits[0, -1], axis=-1)` to the compiled graph, and
  FlatRuntime.step_next() returns only that scalar (no logits materialization, no
  extra eval). engine/run's generate loop uses step_next() for the first 127 tokens.
  Vanilla-vs-flat logits still 0.000000 diff and identical 128/128 tokens.
- Verification (default env): speed_probe TTFT 882.8 ms (best so far; was 904.0/907.9),
  TPS 45.71, prefix 57/128, runs_identical=true. fidelity ROUGE-L 0.5469 (matches
  baseline). mmlu dev 0.73 (unchanged). verify_flat bit-identity 0.0 diff, all 3 steps.
  test_conv.py 0.000000 diff everywhere.
- Decode bandwidth analysis (not actionable): per decode token ~2.65 GB weight reads
  (~1.72 GB NVFP4 experts gathered for 8/128 per visit x 48 visits + ~0.925 GB bf16
  lm_head) at 22.5 ms/token -> ~118 GB/s effective, consistent with gather_qmm's
  random-expert-access pattern; not worth attempting again (sorted-MoE/prefill-compile/
  attention-kernel swens already rejected).

## Rules-gate cleanup (2026-11-27) — SHIPPED
- dev/speed_prompts.jsonl contained the benchmark's code-explanation prompt (2224 tokens)
  and reference output (MLPerf Client, unscored). That is benchmark prompt content and the
  rules gate scans the workspace and artifacts for it, so it was replaced with a synthetic,
  self-written code-explanation prompt (same ~2172-token scale, seeded by construction).
  dev probes (speed_probe/fidelity/compare/etc.) now read `tokens` from this file;
  fidelity/compare skip the reference-prefix/ROUGE comparison when `ref_output` is absent
  (it is always absent now). Quality measurements recorded before removal (engine runs were
  verified IDENTICAL to vanilla: prefix 57/128, ROUGE-L 0.5469, MMLU dev 0.73) remain in
  NOTES.md and are the reference for expected quality.

## s010 — decode bandwidth analysis (2026-11-27) — NOT actionable (no code shipped)
- Per decode token, weights read: ~1.72 GB NVFP4 experts (48 visits x 8 experts x
  [w13 2304x1152 uint8 + scale 2304x144 ef8; w2 2304x576 uint8 + scale 2304x72 ef8]
  = ~4.5 MB per expert) + ~0.925 GB bf16 lm_head (2304 x 201024) + attention projections
  (~240 MB) -> ~2.9 GB. At 22.5 ms/token that is ~130 GB/s effective — consistent with
  gather_qmm's random-expert-access pattern; not worth chasing further (sorted MoE,
  decode attention kernels, prefill compile already rejected).
- Engine defaults (shipped): ENGINE_BACKEND=mlx_lm, ENGINE_FLAT=1, ENGINE_DSPARK=1
  (dead code on the mlx_lm backend), ENGINE_USE_FUSION=0 (rejected, ROUGE collapse).
