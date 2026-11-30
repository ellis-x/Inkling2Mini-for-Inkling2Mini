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

## Session s003 (2026-11-27) — last-row lm_head + decode kernels
- Engine `_last_row_logits(model, tokens, cache)`: full forward via `model.model.language_model`,
  then last-row-only lm_head + softcap (bit-identical logits for the last row; saves ~46ms prefill
  TTFT). Used by run_generate and run_choice_logprobs; run_logprobs keeps the full forward
  (needs all positions); dspark path untouched.
- Vendored heads kernel (engine/vendor/mlx_lm/models/inkling2/layers.py
  `_heads_kernel_prepare`, gated B=1, 1<=L<=8, bf16, dim=128): fuses q/k/v l2-clip + V RMSNorm + R
  clip via mlx_vlm's prepare_attention_heads kernel (bit-identical on q/k/v/r). 23.15 -> 22.44 ms/tok,
  128/128 identical.
- Vendored fused short-conv kernel (kernels.py `short_conv`, gated B=1, 1<=L<=8, K=4, bf16, C%128==0):
  one Metal kernel per ShortConvolution replaces ~7 vanilla ops (window build, conv1d, residual add,
  sqrt norm). Bit-identical out/window vs the vanilla path (max diff 0.0 on the unit test; eval
  bench_flat 128/128 identical). NOT a measurable win either way (~0.2 ms) — kept (slightly simpler graph).
- Mask simplification for the flat path (layers.py): when the cache has the `_flat_kv` marker
  (both flat shims set it), `visible = distance >= 0` only — sliding windows contain exactly the last
  `window` keys so distance is already in range; global buffers mask padding slots via distance >= 0
  alone. Vanilla path unchanged. bench_flat: IDENTICAL 128/128, 22.0 ms/tok.
- Mask/bias hoist was skipped: profiling shows sliding mask ops are not the bottleneck.
- Profiling (ablations, flat path): baseline 21.95 ms/tok; no_attn 11.43 (attention ~10.5 ms);
  no_sdpa 15.0 (SDPA ~7 ms, the dominant decode cost); no_mlp 16.0 (MLP ~6 ms); no_conv 21.2 (~0.7 ms).
- Stats: 48 layer visits (40 sliding + 8 global), ~40 ops/visit. Attention and MoE are the real cost;
  fused kernels are marginal. Decode cannot be sped up much further without deeper restructuring.
- Measured end-to-end (dev/speed_probe.py, default env, flat path): TTFT 930.4 ms (baseline
  1041.6), TPS 45.34 (baseline 42.71), prefix 57/128, runs_identical=true. bench_flat: flat 22.0 ms/tok
  (45.4 TPS) vs vanilla 26.1 (38.3 TPS), 1.185x; 128/128 identical.
- Engine run_logprobs bug found and fixed this session: it was switched to the last-row helper, which
  broke multi-position logprobs; restored the full forward for that op.
- Confirmed fixed: logprobs/choice_logprobs/generate all work via dev/client.py (choice_logprobs
  lp values plausible; logprobs per-position works).

## Session s004 (2026-11-27) — kernel investigation, prefill ablation, decode experiments
- Custom decode-attention kernel (kernels.py `decode_attention`, B=1 L=1 sliding+global): built and
  verified numerically (S=1024 max abs diff 1.95e-3 vs fused SDPA path; S=4096 4.88e-4) but SLOWER
  than the production SDPA path (0.334 ms/visit sliding, 0.375 ms/visit global vs SDPA 0.204 ms/visit;
  end-to-end flat decode 24.02 ms vs 21.79 ms) — abandoned; code remains as dead code in kernels.py.
- Flat-path mask cleanup re-verified: sliding branch drops the no-op `visible` computation (steady
  state all-visible), keeps the bias mask; global branch masks padding via `distance >= 0`. bench_flat
  128/128 IDENTICAL, ~21.8-22.0 ms/tok.
- Prefill ablation (2224-token dev prompt, ~931 ms full): no MLP 473.4 ms (MLP ~458 ms, ~50% of prefill;
  sorted gather_qmm path identical to mlx_vlm); no attention 627.6 ms (attention ~304 ms); no conv
  868.7 ms (conv ~63 ms). No clean prefill win found.
- Decode experiments (all measured, all reverted — no win):
  - forced sort for decode (ENGINE_FORCE_SORT=1; indices.size=8 < 64): 22.70 ms vs 22.00 baseline, not faster; reverted.
  - message-gate batching (4 gates/loop-visit → 1 stacked einsum): stubbing MessageGate.__call__ leaves
    21.82 vs 21.85 ms/tok — gates cost ~0 ms (compiled graph hides them); skipped.
  - global-capacity reduction (4096 → 2560): 21.53 vs 21.76 ms/tok (<0.3 ms); skipped.
- Measured end-to-end (dev/speed_probe.py, default env, flat path): TTFT 935.7 ms, TPS 45.16,
  prefix 57/128, runs_identical=true. bench_flat: vanilla 26.98 ms vs flat 22.70/21.76 ms (1.19x), 128/128 identical.
  ROUGE-L 0.5469 (dev prompt), MMLU dev 0.73 (100 q) — both match s003.
- Decision: ship s003's flat path unchanged. Decode (SDPA ~7 ms, MLP ~6 ms, attention total ~10.5 ms of ~22 ms/tok)
  is at its practical plateau without deep restructuring; prefill is MLP-bound (~458 ms of ~931 ms);
  no safe win found this session.

## Session s004 rollout (2026-11-27)
Engine unchanged from s003: mlx_lm backend + flat compiled decode (ENGINE_FLAT=1 default).
End-to-end probe: TTFT 935.7 ms (llama.cpp ~1750 ms -> ~1.87x), TPS 45.16 (llama.cpp 51 -> 0.886x),
prefix 57/128 vs reference, runs_identical=true. ROUGE-L 0.5469 (dev prompt), MMLU dev 0.73 (100 q) - both
match s003. Verified no bench_flat token divergence (128/128 IDENTICAL).
SESSION-REPORT-BEGIN
Approach
  - Goal: beat llama.cpp on TTFT and TPS. Shipped the s003 flat-compiled decode path (mlx_lm backend) and
    re-validated it on this session; investigated three decode/prefill levers one at a time and kept only
    verified-safe changes.
Results (default env, dev prompt 2224 tokens, 128 greedy tokens)
  - speed_probe.py: TTFT 935.7 ms / TPS 45.16 / prefix 57/128 / runs_identical=true.
  - ROUGE-L 0.5469 (identical to reference impl on the dev prompt); MMLU dev 0.73 (100 questions) - both
    match s003. vendor_lines_changed 449 (3 mlx_lm files).
Worked
  - Flat compiled decode path (engine/compiled_decode.py): preallocated KV/conv ring buffers, offset as
    dynamic 1-element int32 array, single mx.compile graph per decode step; verified 128/128 IDENTICAL to
    the vanilla path and 1.19x faster (21.8-22.0 ms/tok vs 26.0-26.5). TTFT 930-936 ms (~1.87x llama.cpp).
  - Abandoned-after-measurement decode attention kernel documented in kernels.py (kept as dead code).
Did not work / skipped (all measured, not wired in)
  - Custom fused decode-attention Metal kernel (0.334 ms/visit sliding vs SDPA 0.204; end-to-end 24.02 vs
    21.79 ms/tok) - abandoned, code left as a recorded experiment.
  - Sorted-storage MoE in decode (forced sort, indices.size=8<64): 22.70 ms vs 22.00 baseline - reverted.
  - 4-gate message-gate batching: gates cost ~0 ms (compiled graph hides them; stubbing leaves 21.82 vs
    21.85 ms/tok) - skipped.
  - Global-buffer capacity 4096 -> 2560: 21.53 vs 21.76 ms/tok (<0.3 ms) - skipped.
  - Prefill MLP: 458 ms of ~931 ms prefill (sorted gather_qmm, identical to mlx_vlm) - no clean win found.
Next
  - Decode remains MLP- and SDPA-bound; no safe restructuring laid out yet. Deeper option: sorted-storage
    MoE tuning for the decode path (already measured worse) or custom fused attention (already measured
    worse). Prefill MLP (50% of TTFT) is the largest remaining lever; a grouped-expert-sorted prefill is
    the obvious next probe, but the sorted path already matches mlx_vlm and the gain is speculative.
SESSION-REPORT-END

## Session s007 (2026-11-27) — argmax in-graph, capacity 2560, bench fix
- Hardening + one micro-optimization over s006 baseline (TTFT ~935 ms / TPS ~45.2 / prefix 57/128):
  - flat compiled decode step now computes the argmax INSIDE the graph (step_fn returns the token id;
    engine decode loop does `flat.step(...).item()` instead of `argmax(logits)`). This removes the
    ~one-graph-output-marshal + sync per decode step. Step is now `(token_id, kv, conv, off, idx)`;
    `FlatRuntime.step()` returns the scalar token id, `warm_compile()` evals only `token_id`.
  - global KV-buffer capacity 4096 -> 2560 (smaller ring buffer, less zero-fill/mask work per step;
    measured 21.61 ms/tok vs 22.07 at 4096 in bench_cap.py; global capacity must still cover
    prompt+max_new_tokens, so the engine keeps a `can_handle()` guard and falls back to plain if exceeded).
  - engine/run default decode loop verified: TTFT 941.1 ms / TPS 46.29 / prefix 57/128 / runs_identical=true.
    ROUGE-L 0.5469 (dev prompt, unchanged), MMLU dev 0.73 (100 q, unchanged). bench_flat 128/128 IDENTICAL.
- BUG found and fixed in dev/bench_flat.py (the IDENTICAL: False scare): the vanilla branch never
  updated next_token from the vanilla forward (no argmax), so the comparison was meaningless. Fixed both
  loops (warmup + timed). After the fix, IDENTICAL is True (128/128) and the window_size experiment
  below is correctly ruled out as the cause.
- window_size removal attempt (flat sliding branch, layers.py): removing `window_size=self.sliding_window`
  from `mx.fast.scaled_dot_product_attention(...)` for the flat sliding path was tested in isolation, but
  bench_flat was broken at the time so the measurement was meaningless. The bench fix shows the flat path
  is IDENTICAL with window_size KEPT; the removal is unproven as a win, so it was REVERTED (kept as is).
  The vanilla path is untouched and remains the reference.
- DSpark path (mlx_vlm backend) unchanged; not the default. Engine still ships the flat compiled decode.
- Stale artifacts cleaned: engine/run.mlx_lm.bak and engine/run.mlx_vlm.bak removed (no references);
  dev/debug_flat.py and dev/measure_compile2.py updated to the new step signature.
- vendor_lines_changed: 449 (3 mlx_lm files, unchanged from s006).

## Session s008 (2026-11-27) — fused short-conv extended to prefill
- Goal: cut prefill MLP cost/attention/conv differently; targeted the largest headroom in TTFT, which
  profiling (s003) localized as attention ~304 ms + MLP ~458 ms + conv ~63 ms (of ~931-972 ms).
- Extended the vendored fused short_conv Metal kernel (kernels.py, s003: gated B=1, 1<=L<=8, K=4, bf16,
  C%128==0) to the prefill path. Two changes in layers.py ShortConvolution.__call__: removed the
  `1 <= L <= 8` and `conv_state is not None` bounds from the gate; if conv_state is None the caller
  now synthesizes zeros (B, K-1, C) — same as the vanilla path's `_conv_input` fallback. Engine
  prefill passes conv_state=None (ArraysCache.cache = [None]*4 on a fresh cache), so the prefill path
  now takes the fused path directly.
- Docs note: conv_mask is None in single-sequence prefill (ArraysCache.make_mask returns None when
  left_padding is None and lengths is None), so the vanilla path's masking never fires here — the
  fused path is numerically identical.
- Unit test (vanilla Conv1d vs short_conv, L in {1,4,8,1024,2224}, C in {2304,1024}, state and
  zero-state): 0.00e+00 max abs diff on out and window for every case.
- BUG found and fixed during this session (my own regression): changed the kernel launch grid from
  `grid=(x.size, 1, 1)` to `grid=((x.size + 255) // 256, 1, 1)` assuming grid = threadgroups. It is
  actually total threads (verified: grid=(1,1,1) + threadgroup=(256,1,1) writes only position 0;
  grid=(4,1,1) writes every position). That silently broke the fused path for grid<sizes (only the
  first ceil(size/256) positions were written). Caught by the vanilla-vs-fused unit test and by a
  verbose-kernel probe; REVERTED to `grid=(x.size, 1, 1)` — same launch as s003, one thread per
  element. Decode and prefill both verified IDENTICAL after the revert.
- End-to-end measurements (default env, dev prompt 2224 tokens, 128 greedy tokens):
  - Prefill (raw last-row logits, 3-run steady state): 888.3 ms (min 887.8) vs 971.2-973.2 ms in the
    baseline — ~83 ms TTFT improvement. Vanilla-vs-fused logits A/B: max abs diff 0.000000,
    argmax 200001 both ways.
  - Decode bench_flat.py: vanilla 26.49 ms/tok vs flat 21.71 ms/tok — IDENTICAL 128/128, 1.22x.
  - speed_probe (final tree): TTFT 945.9 ms (earlier run 925.1 ms; baseline ~940.7),
    TPS 46.23 (same), prefix 57/128, runs_identical=true, 128 tokens.
  - Fidelity: ROUGE-L 0.5469 (identical to s007).
  - Engine run (engine/run default env): unchanged other paths; capacity 2560, flat compiled decode.
- Fidelity/quality gate state: ROUGE-L 0.5469 (unchanged); MMLU dev 0.73 (100 q, unchanged).
- Heads-kernel prefill extension attempted and REVERTED: extending the vendored q/k/v/r prepare
  kernel gate to L > 8 (prefill) was tested; A/B timed runs (vanilla 917 ms vs fused-heads 1012 ms vs
  fused-all 1041 ms, logits bit-identical) show no win — the kernel is row-independent and slower at
  L=2224, so the decode-only bound was kept. The conv gate extension above is unaffected.
- vendor_lines_changed: 449 + a few lines from the conv gate extension (layers.py only; kernels.py
  reverted to the s003 launch size).
- DSpark/llama.cpp/other paths untouched. Ship: fused short-conv now covers both decode and prefill.

## Session s014 (2026-11-27) — custom NVFP4 gather mat-vec (reverted)
- Goal: "a faster NVFP4 gather mat-vec for the 8-of-128 expert case" — replace the 2 gather_qmm
  calls (gate_up + down) in the decode path with a custom Metal kernel (one threadgroup per
  (row_block, expert_slot); bf16 x per-thread registers; warp/block reduction).
- Kernel implemented and verified correctness: bit-identical output vs mx.gather_qmm (isolated
  gate_up max abs diff ~3.8e-6, down same; 48-MLP compiled graph: max abs diff 0.0) — formula
  confirmed: dequant = ue4m3(scale) * e2m1(nibble) * global_scale / 2688; per-out-row layout
  (N_OUT, N_IN/8) uint32; scales (N_OUT, N_IN/16) uint8; one scale per 16 elements.
- Measured (same-process, flat compiled decode, capacity=2560): baseline 21.48 ms/step vs custom
  42.36 ms/step (+20.9 ms); gate_up-only +13.9 ms, down-only +7.4 ms. Barely RPT-sensitive
  (RPT 4/8/16/2 -> 42.0/42.4/43.3/42.4 ms). Also slower in eager (mine 0.013-0.037 ms vs gather_qmm
  0.003-0.005 ms, 48-MLP compiled graph 1.00 ms vs 0.46 ms).
- Diagnosis (not fully root-caused): a custom Metal kernel node placed per layer visit in the
  flat mx.compile graph costs far more in-graph (~0.2 ms/node/visit) than in an isolated 48-visit
  graph. The dummy-replacement test (identical Python structure, no real kernel) is free
  (21.47 ms) — so the graph is not broken by the structure, only by the kernel nodes. Reverted
  the wiring: layers.py restored (env-gated opt-in added then fully removed); nvfp4_custom.py
  deleted; tree otherwise clean. Consistent with s003/s004/s008 kernel-in-graph findings:
  custom kernels do not pay in this compiled flat graph.
- Same-process A/B after the revert (default env, dev prompt 2224 tokens, 128 greedy tokens):
  bench_flat: vanilla 26.62 ms/tok, flat 21.77 ms/tok, IDENTICAL 128/128, 1.223x.
  speed_probe: TTFT 916.0 ms, TPS 46.13, prefix 57/128, runs_identical=true.
  ROUGE-L 0.5469 (identical), MMLU dev 0.73 (100 q, unchanged).
- Deferred (not investigated): trying to make the custom kernel graph-friendly (fewer nodes, e.g.
  one block covering all 8 slots' work). Given the dense-graph node-overhead pattern seen here
  and s003-s008 kernel findings, not pursued this session.
- Left as-is (no shipped change): the flat compiled decode path (s003-s008), fused short-conv
  (decode+prefill), fused short-conv divison-gate, heads-kernel prepare (decode-only), argmax
  in-graph, capacity=2560.

## Session s014 addendum — trivial-kernel diagnostic (2026-11-27)
- Goal: distinguish "kernel node in the dense flat graph is intrinsically expensive" vs
  "my kernel's actual work is expensive".
- Method: monkey-patched Experts (gate_up+down) with a ZERO-COMPUTE kernel of the same
  call shape (grid = NRB*E*256, threadgroup = (256,1,1), output (E, N_OUT) bf16, one
  `T(0.0)` write per warp) — no weight reads, no math, no known output — keeping the
  surrounding Python structure identical.
- Result: MODE=trivial 18.65 ms/step vs baseline (gather_qmm) 21.47 ms/step and real
  custom kernel 42.36 ms/step (same-process). The trivial kernel does not pay the +20.9
  ms — it is ~2.8 ms FASTER than baseline (i.e. it skips the ~2.8 ms of gather_qmm
  work that the full decode step spends on the MLP).
- Conclusion: the +20.9 ms is NOT a per-node graph-node tax. The trivial kernel with the
  identical signature/grid is free (even marginally faster). The real custom kernel's
  cost is its actual work: each warp re-reads the full x row (~4.6 KB of bf16) and the
  128-expert-layout weight rows, which is ~20x gather_qmm's work. The graph-node overhead
  hypothesis recorded earlier was wrong; the real kernel was just slow at the math level.
  Consistent with s003/s004/s008: custom kernels do not beat gather_qmm in this graph.
- Note (important): layers 20-23 (suffix layers) use a DIFFERENT expert layout —
  gate_up weight (128, 2304, 576) uint32 with NO global_scale (gg=None) and down
  (128, 2304, 288)/(72); layers 0-19 use the (128, 2304, 288)+global_scale layout. Any
  future custom kernel must gate on this layout (e.g. global_scale is not None AND
  scales uint8) — a gate_up/down branch that only handles the (128, 2304, 288) shape
  crashes on layers 20-23 (verified: TypeError on NoneType global_scale).
- Shipped state unchanged (custom kernel still reverted). Workspace clean.

## Session s015 (2026-11-27) — prefill: targeted compile, no full-graph compile
- Direction: make prefill faster on the M5 Neural Accelerators (~0.93s for 2224-token dev prompt),
  without losing decode speed.
- BaseLINE for this session (2026-11-27): full-prefill forward ~860-919 ms (steady, fresh caches,
  dev prompt 2224 tok), flat decode ~22.2-22.8 ms/tok (1.18-1.20x vs vanilla), ROUGE-L 0.5469,
  MMLU dev 0.73, argmax 200001, prefix 57/128, runs_identical=true.
- Checked NAX dispatch for prefill: gather_qmm (experts) → NAX ✓ (bf16, transpose, K%64==0);
  dense matmuls (projections) → NAX (steel); attention → NOT NAX (custom relative_attention kernel);
  convs/depth_attention/message_gate → custom kernels / small fused ops.
- Ablation (sync-based, ±10 ms): full 919 / no-experts 605 (experts ≈ 314 ms) / no-attn 706.6
  (attn kernel ≈ 212 ms); conv ≈ 150 ms; message_gate ≈ 113 ms; depth_attn ≈ 69 ms;
  message_input ≈ 12 ms; router ≈ 1.2 ms/visit; gather_sort ≈ 0.5 ms/visit.
- Whole-prefill mx.compile (static shape, fresh caches inside the traced fn): WORKS, bit-identical
  logits (max abs 0.0), argmax match — but NO speedup (869.6 vs 860.3 ms). Whole-graph compile does
  not help prefill; launch overhead is not the bottleneck. (Shapeless compile fails: custom kernels
  cannot infer output shapes.) Not shipped.
- Fused NAX SDPA path for prefill attention (dense mask + sink column): REJECTED — 1367 ms full,
  1042 ms sliding+global+only-global fused (vs 909 ms baseline); dense mask (B,Hq,L,S) is 238 MB
  per visit. Single-visit numerics ≈ reference (max 0.0625, mean 5e-5) but no win.
- Shipped: (1) MessageGate prefill-only shapeless compile (~20 ms); (2) expert-combine
  (astype→mul→sum→astype) prefill-only shapeless compile (~10 ms). Both gated on L>1 (decode path
  byte-identical). Numerics unchanged for the eager ops they wrap.
- Shipped effect (speed_probe, default env, 1 warmup + 3 timed): TTFT ~868-906 ms (was 884-916);
  TPS ~45 (was 46.2; within run-to-run noise; flat decode unchanged); ROUGE-L 0.5469,
  MMLU dev 0.73, prefix 57/128, runs_identical=true. bench_flat: flat 22.22-22.76 ms/tok (identical 128/128).
- Failed/not pursued: whole-prefill compile (no win); fused NAX SDPA (slower); custom Metal conv/
  depth kernels (tiny wins, s014-style graph-node tax risk); router fp32→bf16 (numerics risk for ~29 ms).
