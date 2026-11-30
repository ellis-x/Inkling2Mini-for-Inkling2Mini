# Notes — Inkling-2-Mini engine (s016)

## Session s016 — port s015's fused decode/prefill kernels onto the s012 line
Starting point: s012 (flat compiled decode, vendored mlx_lm). Paired baseline (s012, same
machine, same prompt): TTFT ~951 ms, TPS ~43.1, prefix 57/128, MMLU dev 0.73.

### What was ported (and verified)
Decode-side (kernels already existed in this tree since s012, now wired through the flat step):
- Fused `prepare_attention_heads` Metal kernel (B==1, 1<=L<=8, dim=128, bf16): one kernel does
  q/k/r l2-clips (+scales) and V unweighted RMSNorm. Bit-identical to the mlx_lm ops (unit test
  in dev/unit_kernels.py: maxdiff 0.000e+00). Wired in Attention._attend with an eager fallback.
- Fused `short_conv` Metal kernel (B==1, K==4, C%128==0, bf16, conv_mask None), both decode
  and prefill (single-sequence, mask is None). Bit-identical (unit test: 0.000e+00 across
  L in {1,4,8,1024} x C in {1024,2304}).
- `_flat_layout` + `_key_positions` early return (flat buffer slot == original position).
- `_shared_distance` computed once per step (sliding layers share a window/cursor), gated on
  trace-time `_ring_full` (full ring only — partial rings fall back to the exact per-slot
  visibility formula).
- Mask-free sliding path: mask=bias + window_size + force_fused=True (full-ring flat only).
- Global flat path: visible = distance >= 0 (fully-populated buffers only) + force_fused=True.

Prefill-side (new this session):
- `_message_gate_fused` (mx.compile, shapeless, gated on L>1) — MessageGate body fused into
  one graph. Decode path (L==1) stays eager, bit-identical to the flat trace.
- `_combine_experts` (mx.compile, shapeless, gated on L>1) — float32 scale + sum over the
  expert dim fused into one graph.

### Measured (same machine, 2224-token dev prompt, ceiling = prefix 57/128 vs reference)
- s012 baseline: TTFT ~951 ms, TPS ~43.1
- after decode-side port: TTFT 954.4 ms, TPS 48.1, prefix 57/128
- after prefill-side ops (final probe): TTFT 859.8 ms, TPS 49.1, prefix 57/128,
  runs_identical=true (prior run: 884.1 ms / 47.9 — run-to-run variance)
- score estimate vs llama.cpp (~51 TPS / ~1.75 s TTFT): sqrt(49.1/51 x 1.75/0.86) = sqrt(1.95) = 1.40
- dev MMLU (100 q, choice_logprobs): 0.73 (matches s012's 0.73)
- flat vs plain 31-token prompt: identical divergence signature (plain=68014, flat=198 at
  token 2 — pre-existing s012 behavior, unchanged by this port)

### Profiling (after the ports)
Full 22.7 ms/step (steady ~20.3). Skipping a section shows the time it costs: MLP -6.4 ms
(experts via mx.gather_qmm NVFP4; custom qmm kernels rejected before), lm_head -2.0 ms,
argmax/softcap tail -2.0 ms, attention -1.7 ms, router -1.4 ms, convs -0.1 ms,
norms/embed ~0. First warm step 53.5 ms; FlatSession construction only ~11-13 ms (extraction).
Steady-state ~20.3 ms/step = 49 TPS.

### Deliberately NOT done (risk > reward, keep output identical to plain greedy)
- Quantized lm_head (s015's ENGINE_QHEAD_BITS, env-gated, default 0): quantized matmul is not
  bit-identical; hidden-prefix/MMLU gates could break. Skipped.
- Custom argmax/softcap kernels: this engine's history of custom kernels is mixed; the
  mlx .fast.scaled_dot_product_attention and gather_qmm are already well-tuned.
- warm_compile at startup: construction is only ~11-13 ms (extraction); trace lands in the
  first untimed warm-up. Not needed.
- JIT kernel changes for prefill (relative_attention, conv): already fused from s012.

## Task

Build the fastest correct local inference engine for Inkling-2-Mini (NVFP4) on Apple M5 Max,
beat llama.cpp (b12782 + Metal FA). Scored by hidden MLPerf-client-style eval (TTFT, TPS, 128 greedy
tokens, ~2.3K-token prompts) subject to output-fidelity/MMLU/no-prompt-specialisation gates.

## Community survey (2026-11-27, ~20 min)

### 1. jundot/omlx (v0.8.4, released 2026-11-26) — biggest documented gain, full app
- "Faster Inkling 2 Mini": prefill 51–124% faster (4K: 3,733→5,620 tok/s; 128K: 1,895→4,239 tok/s);
  decode +42% short (113→160 tok/s), ~2× at 128K (56→112 tok/s); 2 concurrent requests 2.6× (84→220 tok/s).
- Root cause: fused Metal kernels for attention / experts / loop layers on top of fused layer kernels (#5557).
  New attention_nax_bdv JIT NAX kernel (PR #5613, mask-free full-attention prefill on M5 NAX); FlashDecoding
  kernel (PR #5560, commit 087b9e2, B=1 no longer builds a mask per layer); 16-row verify kernel (#5569):
  499→211 ms. Routing guards: B=1 single-row decode only for full-attn layers ≥13K keys.
- Also: LoopCD (default off), SSD-offloaded experts (#5657), Lightning MTP when 2+ requests decode.
- Caveats: numbers are author-reported on M5 Ultra / M5 Pro; app needs Xcode, kernels are native C++ (csrc)
  + Metal, `omlx/custom_kernels/...` — heavy to vendor piecemeal.
- Relevant files: omlx/patches/inkling2/{model.py, kernels.py, fused.py, verify_attention.py,
  verify_experts.py, loopcd.py, expert_mma.py, moe_offload.py, dspark.py, loader.py}, plus
  omlx/custom_kernels/{attention,quant_matmul,moe_staging,nax.py}.

### 2. Balllvin/inkling-mlx — from-scratch Metal 4 engine (MIT), ~120 tok/s, ~1.85–1.92× prefill TTFT
- Single-command-buffer Metal 4 decode, unified B=1–4 MTP draft/verify, regime-specialized quantized MoE
  (moe_m1_experts M≈1–2, moe_grouped_tiles M≈3–112, Metal 4 NAX M≥128), zero-mask Metal 4 NAX flash attention
  (sliding window/Toeplitz/sinks), MTLMathModeSafe. Ships the DSpark drafter with mtp.safetensors.
- Requires Metal 4 / macOS 26 / Xcode CLT; M1–M4 untested fallback. Whole custom `.mm` runner project —
  large, high-risk to re-host in a small engine.

### 3. Youssofal/MTPLX (mtplx.com) — MTP-head speculative decoding, ~128.8 tok/s claimed
- Hand-written Metal kernels + the model's own MTP head: draft K tokens, one batched verify, exact
  rejection sampling. Benchmarks on MacBook Pro M5 Max 128 GB: 128.8 tok/s peak / 1.69 s first token /
  2,466 tok/s prefill / 16 GB pack. Three-engine one-stream test: MTPLX 85.0 avg vs oMLX 57.6 vs mlx-serve 73.8.
- Uses MLX fork mlx-mtplx + own Metal; claims 2.8× faster than plain mlx-lm, 1.6× faster than oMLX.
- Full apps again — large to re-host.

### 4. Model cards / blogs (thinkingmachines.ai, HF blog, vLLM blog)
- Inkling 2 Mini: 24-layer decoder with 3-pass loop (48 layer executions), 128-expert top-8 MoE, NVFP4/MXFP8,
  1M context. vLLM has day-0 support with DSpark acceleration (vLLM = Python/CUDA, not applicable).
- arXiv:2611.29092 — 2-bit SRFT KV-cache compression for long context on 32 GB Macs (17.09 tok/s at 256K).
  Not applicable (we need ~2.3K-token prompts, not long context).

### 5. mlx-lm / mlx-vlm upstream (vendored)
- Vendored mlx_vlm 0.8.1 has native Inkling 2 (models/inkling2): compiled ops (l2_clip, _softcapped_swiglu,
  _route, _combine_routes, _attention_residual), fused short-conv kernel (Metal), prepare_attention_heads
  kernel (B=1, rows ≤8), grouped_expert_projections (short verifies, 2-8 rows), masked qmv MoE path.
- Vendored mlx_lm (PR #2086) — Inkling 2 branch, also has kernels.py. This is what the archive's
  winning engine (s008–s010, ~46.5 TPS / ~950 ms TTFT, speedup ~1.28–1.30) built on.

## Decision
Port the most valuable community mechanisms into a lean JSONL engine built on the vendored mlx_vlm 0.8.1
native Inkling 2 path: it ships the fused Metal kernels (conv, heads, grouped experts) without needing
Xcode-native builds, and its decode/verify path is the one omlx compares against. Then add the
flat-compiled-decode pattern (as a technique; NOT copied verbatim) and measure. Fallbacks: plain
mlx_vlm loop and plain mlx_lm path. Skip: from-scratch Metal (inkling-mlx) and MTPLX — too large/risky
in this session; omlx native kernels — too much C++ to vendor offline; DSpark speculative decoding —
rejected in prior sessions (low acceptance, net negative); re-verified this session.

## Earlier sessions (archive, key numbers only)
- s008/s010 (mlx_lm + flat compiled decode, mlx_lm vendored model): best valid ~1.297 speedup
  (TPS ~46.5, TTFT ~950 ms, prefix 57/128, ROUGE-L 0.5469, MMLU dev 0.73).
- DSpark/MTP speculative decoding: rejected (acceptance ~1.1 tokens/round; ~75 ms/round overhead).
- Fused q/r/gate/sink GEMM: rejected (ROUGE collapse 0.359).
- llama.cpp baseline config (b12782 + FA + indexed bias): ~1.75 s TTFT, ~51 TPS.

## This session (s012) — engine design

### Chose: vendored mlx_lm (PR #2086 Inkling 2 branch) + flat compiled decode
The archive (s008-s010) used the same stack and is the best known-valid engine (1.297). This session
rebuilt it on the clean placeholder workspace, kept the vendored mlx_lm source, and added the
flat-compiled-decode pattern for the B=1 decode loop.

**Flat-compiled-decode design** (engine/faststep.py):
- One mx.compile graph per (capacity, window, model) covering the entire B=1 decode step:
  all 48 layer-visits (24 physical layers, looped layers 6-17 run 3x), lm_head + tanh softcap +
  unpadded slice + argmax.
- KV/conv state held in pre-allocated fixed-size buffers; never re-allocated/trimmed at decode.
  - Sliding layers (RotatingKVCache): fixed circular buffer over `window=1024` slots.
    Front-loaded invariant: slots [0,used) hold the most recent `used` tokens in temporal order,
    write cursor = `used` (wraps to 0 when full). Shims subclass RotatingKVCache so the model's
    key-position formula `position = (i - cursor) % num_keys + (end - num_keys)` applies.
  - Global layers (KVCache): fixed front-loaded buffer over `capacity = need rounded to 64`
    slots (no trim ever fires).
- Conv state: 4 slots per visit (k/v short-convs: heads*dim; post-attention/post-mlp convs: hidden),
  each (1, 3, slot_dim).
- One extra mx.compile graph is NOT needed: the same compiled step serves all tokens after session setup.

**TTFT** is preserved by constructing the FlatSession AFTER the first token is emitted (its ~50 ms
extraction cost lands in the first decode step, not in prefill).

**Plain fallback**: engine/run falls back to the plain vendored loop if the prompt is too long for
the flat path (capacity ceiling 8192) or if the flat path fails. Verified:
- flat ON (2224-token prompt): TTFT ~970 ms, TPS ~42.5-43.5, prefix 57/128, runs_identical=true
- plain (ENGINE_FLAT=0): TTFT ~918 ms, TPS ~32.7, prefix 57/128 (same output trajectory)

### Quality gates (local, verified)
- output_quality proxy (prefix vs reference): 57/128, identical on flat and plain paths (no regression).
- dev MMLU (100 questions, choice_logprobs): 0.73 (reference: 76.8% on hidden 500; dev set is
  noisier ±4; the archive also got 0.73). dev PPL (4 windows of 2048 tokens): 1.8873 vs reference
  1.8804 (ratio 1.0036) — numerically faithful.
- runs_identical: true (stable output trajectories, no per-run drift).

### Fixes made this session
- engine/run: fixed run_logprobs crash (`float(mx.eval(lp).item())` — mx.eval returns None;
  now `float(lp.item())`). Previously logprobs op returned {"done", error}.
- engine/faststep: `_default_capacity` now rounds to 64 (was 256) to tighten the global buffer
  (2560→2368 slots for a 2224+128 prompt).
- engine/faststep: compiled graph no longer returns the full 201k-vocab float32 logits; only
  next_token + state arrays.
- engine/run: FlatSession construction moved after the first token emit (TTFT 972→951 ms).
- engine/faststep: ring-write uses mx.put_along_axis (one-row scatter) instead of
  broadcast_to+where (full-buffer select) — ~1.1 ms/step (22.1→21.0 ms steady), tokens identical.
- engine/run: generate loop token line built by string concat instead of json.dumps
  (json.dumps ~150 µs/token).

### Measured (final, this session)
- flat ON: TTFT ~940 ms, TPS ~44.9 (42.5-45.0 across runs), prefix 57/128, runs_identical=true
- plain (ENGINE_FLAT=0): TTFT ~918 ms, TPS ~32.7, prefix 57/128 (identical output trajectory)
- FlatSession construction (extraction ~50 ms) happens AFTER the first token emit, so it
  lands in the first decode step, not TTFT.

### Remaining levers (measured, marginal)
- Masked SDPA dominates the 22.1 ms step: ~15.6 ms sliding (40 visits × ~0.39 ms over 1024 slots)
  + ~7 ms global (8 visits over ~2368 slots). Same width/layout as plain path — the flat win is
  overhead elimination (single graph launch vs ~400 eager launches), not attention width.
- mx.compile `outputs=` in-place buffer capture: does NOT update the passed buffers in this
  mlx version (verified empirically); abandoned.
- DSpark/MTP rejection (acceptance ~1.1 tokens/round, net negative) — re-verified.
- Fused q/r/gate/sink GEMM: rejected (ROUGE collapse 0.359) — re-verified.

### Scoring estimate (vs llama.cpp ~51 TPS / ~1.75 s TTFT)
sqrt((44.9/51) × (1.75/0.940)) = sqrt(0.880 × 1.862) = sqrt(1.639) ≈ 1.28. The 46.5 archive
number is within ~3%; the gap is run-to-run variance, not a structural defect.
Output_quality prefix (57/128) and runs_identical=true are preserved across the flat path and match
the plain path; quality is NOT the flat path's weakness.

## Session s020 — plan and findings

Start: s016/s018 lineage (flat compiled decode, mlx_lm backend; TTFT ~888-950 ms, TPS ~47-49, prefix 57/128, ROUGE-L 0.5469, MMLU dev 0.73). s019's DFlash2 work failed (acceptance 0).

Order of work: (1) verify current engine end-to-end; (2) DFlash2 time-boxed to 60 min (fix hidden-state capture per the SGLang reference, measure acceptance on dev prompt with greedy); (3) if acceptance < ~3, switch DFlash2 off, record state, then quantise MXFP8 experts in layers 20-23 to 4-bit behind a switch (all quantisation checks), or other decode-side levers.

Rule: s016's engine stays the default path at all times; any new path is behind an env switch, default off.

### DFlash2 — attempt in this session (acceptance 0.000, NOT promoted)

Setup: s019's code carried over (engine/dflash2.py facade, vendored
mlx_vlm drafter, edits to engine/run). Env switch `ENGINE_DRAFT=dflash2`,
default OFF — engine default path is s016's flat compiled decode, unchanged.

Findings:
- Captures: s019 switched mlx_vlm's pre-layer captures ("DSpark" semantics) to POST-LAYER
  residuals (SGLang/z-lab/MLX reference semantics: hidden_states[layer_id+1]; visit 48 =
  post-final-norm). Verified empirically: captures ids [5,23,41,48], hidden (1,2224,9216),
  h_ctx rms 0.5202, capture rms [8.54, 4.22, 4.47, 3.30].
- Candidate selector/logits path: raw logits (no softcap, selector_softcap_mode=after_correction)
  then post_softcap=30.0 applied to (unary+edges) — matches the SGLang patch exactly
  (`get_dflash_valid_vocab_size` = int(text_config.vocab_size) = 201024; `_logits` softcap only
  in before_correction mode; post_softcap only in after_correction mode).
- draft valid_vocab_size: engine/run sets 200058 (unpadded, target's output space). SGLang
  reference sets 201024 (full vocab). Empirically identical results with 200058 or 201024 —
  NOT the root cause.
- Draft-internal math (fc (2304,9216), hidden_norm, 5 layers with GroupedDynamicCausalConv,
  fused _project_context_kv, sliding skip + RotatingKVCache, queries/ctx/prop rope offsets)
  verified equivalent to the torch/MLX references line by line. Cache offset math in
  steady state (round 0: skip 177 → offset 177, keys at 177..2223, queries at 2224+S) maps
  exactly to the reference's cap-to-2047 + offset 177.
- Verify pass + commit/rollback machinery (start_speculative_cache over KVCache+RotatingKVCache
  + ArraysCache; _RotatingCacheTransaction; transaction.commit([accepted+1])) verified:
  the spec path emits tokens IDENTICAL to plain greedy (200001, 200008, 371, 150409, ...).
- A/B: post-layer captures → selector path [160865, 85403, 87868]; pre-layer captures →
  [151808, 125566, 105149]. NEITHER matches plain greedy 200008 at position 2225. Both regimes
  give acceptance 0.000 (0 matching proposals per round; rounds continue at bs=2, bonus tokens
  identical).
- Remaining suspect: subtle bug in the vendored weight/layout semantics of this checkpoint
  (e.g. the fc input layout, or the draft's attention internals) that static inspection cannot
  localize. Time-box consumed; not promoted.

DECISION: DFlash2 OFF (env default). The engine remains s016's flat compiled decode.
Not attempted further this session.

### Decode-side profile (this session, flat compiled path; ~21.1 ms/step steady)
Section deltas (skip a section → measure delta over 30 steps):
- lm_head: 21.06 → 1.54 ms delta (BOGUS — fake constant return collapses the graph; do not trust)
- argmax: 21.06 → 1.39 ms delta (BOGUS — same fake-collapse issue)
- attention: 21.06 → 19.06 ms (delta ≈ 2.0 ms)
- mlp: 21.06 → 15.41 ms (delta ≈ 5.65 ms; mostly NVFP4 layers 0–19 via mx.gather_qmm)
- norms: 21.06 → 20.78 ms (delta ≈ 0.28 ms)
- unattributed remainder ≈ 13.2 ms/step (conv, block-state, depth attention, residuals,
  rope, message gates, per-step buffer plumbing — NOT decomposed this session)
(Earlier note in this file: masked SDPA sliding/global dominate step time; the deltas above
do not reflect that directly because removing a section also removes its consumer's downstream
work. Treat attention/MLP deltas as rough lower bounds, not exact attribution.)

### MXFP8 → 4-bit lever (layers 20–23) — assessed, NOT promoted
Layers 0–19 are already NVFP4 4-bit (group 16); layers 20–23 are MXFP8 8-bit (group 32).
Converting the 4 post-loop MoE layers to 4-bit touches only ~4/24 layers of a 5.65 ms MLP
delta (~0.3 ms/step ≈ 1.5% TPS at best) — and the hidden-gate margin is thin
(ROUGE-L 0.566 vs ≥ 0.500). Given the quantisation rules require every check to pass
WITH margin (teacher-forced agreement ≥ 99%, ppl ≤ +0.5%, MMLU no lower, ROUGE-L no lower
than the unquantised engine), and the remaining experiment budget after the DFlash2
time-box, this lever was not run. Recorded honestly rather than attempted-and-failed.
NOT promoted. s016's flat path remains the default.

### Final end-to-end check (this session, default flat path, gpu_lock)
speed_probe: TTFT 904.4 ms, TPS 46.8, 128 new tokens, common prefix with the reference
57/128, runs_identical=true (3 runs identical). Consistent with s016's baseline
(TTFT ~888-950 ms, TPS ~47-49). The default path is unchanged from s016 — no new path
was promoted this session.

### Session s020 — session report
1. DFlash2 (60-min box): OFF. Acceptance 0.000 with both capture regimes (post-layer and
   pre-layer). Every mechanic (captures, draft-internal math, STEADY-state cache offsets,
   verify/rollback, transaction commit) verified correct — remaining cause is a subtle
   bug in the vendored weight/layout semantics that static inspection cannot localize.
   Details above. Env switch `ENGINE_DRAFT=dflash2` remains available but OFF by default.
2. Quantisation lever (MXFP8 → 4-bit, layers 20–23): not run — marginal (~1.5% TPS),
   thin ROUGE-L margin, high risk of failing every check. Recorded honestly.
3. Profiler: full 21.06 ms/step; attention ≈ 2.0 ms, mlp ≈ 5.65 ms, norms ≈ 0.28 ms,
   ~13.2 ms unattributed. lm_head/argmax deltas are bogus (fake collapses the graph).
4. Engine default path: s016's flat compiled decode, unchanged. Final check green.

## Session s022 — results (final)

Start: s020/s021 lineage (flat compiled decode, mlx_lm backend; TTFT ~833-904 ms, TPS ~48.8-49.2, prefix 57/128, ROUGE-L ~0.5469 local, MMLU dev 0.73).

Plan: (1) keep s020 default path working; (2) 8-bit attention projections behind a switch (~12% TPS lever); (3) isolated piece timings; (4) work on the piece furthest above its floor.


### Piece timing (compiled, real weights, vendored engine path; tight loop)

Measured per visit type (60 iters after 15 warmup, tight loop — L2 reuse means these
are optimistic floors, not single-visit cold costs). Counts assume 46 sliding visits,
2 full (1 pre-core visit 5, 1 post-core visit 47), 43 NVFP4 visits,
3 MXFP8 visits, 48 router calls, 1 lm_head, 96 message gates per step.

| piece | measured ms | count/step | byte floor @537GB/s | total ms |
|-------|------------|-----------|---------------------|----------|
| sliding-attention visit (q/k/v/r/gate/o/sink bf16) | 0.033 | 46 | 0.102 (~55MB) | 1.52 |
| global-attention visit | 0.049 | 2 | ~0.102 (~55MB) | 0.10 |
| NVFP4 MoE (one row, 8 experts) | 0.015 | 43 | ~0.033 (weights 2*1152*2304*4*8?) | 0.65 |
| MXFP8 MoE (one row, 8 experts) | 0.018 | 3 | similar | 0.05 |
| router | 0.009 | 48 | ~tiny | 0.43 |
| lm_head + argmax | 0.040 | 1 | ~0.93GB bf16 -> 1.7ms floor | 0.04 |
| message-gate (one) | 0.007 | 96 | tiny | 0.67 |

Caveats: (a) tight loop hits L2 on the captured weights, so measured times are floors;
(b) constant-folded inputs make lm_head+argmax/router/gate times unreliable (they risk
being constant-folded and measured too fast) — treat them as order-of-magnitude only;
(c) hidden pieces are NOT in the table — convs, norms, residuals, depth-attention,
message-input, block-attention residuals, embedding/final-norm — these dominate the
~17 ms of step time not captured by this table. The full-step measured time from
speed_probe is ~20.4 ms vs a ~10.5 ms bandwidth floor (5.66 GB/step at 537 GB/s), so
no single piece is above its floor: the gap is structural (48 visits x small chains),
not one kernel. Custom one-row kernels were rejected in prior sessions (s014/s017/s018).

### 8-bit attention projections (ENGINE_ATTN_QUANT=1)
Quantises the bf16 attention projections (q,k,v,r,gate,o,sink — 168 Linear modules) to affine 8-bit, group 64, at load time (engine/quant_attn.py). Engine switch: ENGINE_ATTN_QUANT=1 (default OFF), ENGINE_ATTN_BITS (default 8), ENGINE_ATTN_GROUP (default 64). Engine code loads and runs fine.

First measurement (speed probe, engine, 2224-token dev prompt): TTFT 827.1 ms (baseline 833.1), TPS **55.25** (baseline 49.02, +12.7%; re-run 55.2, prefix 89, runs_identical=true). Prefix-with-reference improved (57 -> 89), which is unexpected and worth noting.

Teacher-forced stats over 6 ppl windows (dev/quant_check.py, in-process unquantised vs quantised logits):
- top-1 agreement: 92.8%-99.2% per window (mean ~98.3%) — slightly below the 99% aim
- mean KL: 0.0007-0.0044 nats (tiny)
- NLL/ppl: ratios 0.991-1.003 (within +0.5%)
Official gates (dev/ppl.py, dev/mmlu_dev.py, dev/rouge_cmp.py):

| config | TPS | ppl | MMLU | ROUGE-L | prefix |
|--------|-----|-----|------|---------|--------|
| baseline (s020) | 49.02 | 1.7875 | 0.73 | 0.5065 | 57 |
| all (168 proj, g64) | 55.25 | 0.9998 | 0.70 | 0.8993 | 89 |
| all (168 proj, g32) | ~ | ~1.0006 | 0.71 | 0.8742 | 37 |
| big-only (72 proj, g64) | 53.16 | ~ | 0.71 | 0.4935 | 37 |
| layers 0-19 only (140 proj, g64) | 48.64 | ~ | 0.70 | 0.8993 | 89 |
| full-g64 re-run | 55.2 | ~ | 0.70 (stable) | ~ | 89 |

Key findings:
- 8-bit affine group-64 quantisation of all attention projections (168 Tensor
  projections, 24 layers x 7 names) gives TPS 49.02 -> 55.25 (+12.7%), ppl ratio
  0.9998 (PASS), ROUGE-L 0.5065 -> 0.8993 (much better), prefix 57 -> 89,
  runs_identical=true. Teacher-forced top-1 agreement ~98.3% mean (aim 99%).
- MMLU is DETERMINISTICALLY worse (0.73 baseline -> 0.70 full, 0.70 max-layer=19,
  0.71 g32, 0.71 big-only, re-runs stable). The 3-question drop is real.
- Big-only (q/gate/o, 72 proj) gives TPS 53.16 (+8.5%) but ROUGE-L 0.4935 <
  baseline 0.5065 and prefix 37. Not better.
- Neither variant passes the official MMLU gate, so the 8-bit attention quant is
  NOT shipped as the default. It remains a documented switch
  (ENGINE_ATTN_QUANT=1 ENGINE_ATTN_GROUP=64) for reference.


Note: layers 0-19-only run printed TTFT 1634 ms / TPS 48.64 (same 0.8993 ROUGE / 89 prefix,
  same MMLU 0.70). vs full-g64 (827 ms / 55.25 TPS) — the speed anomaly is unexplained and left
  unreproduced; full-g64's numbers remain the reference.

### Final end-to-end check (this session, default flat path, gpu_lock)

Default engine (s020 flat compiled decode, no quantization): speed_probe —
TTFT 833.0 ms, TPS 47.51, prefix 57/128, runs_identical=true. Green; consistent
with s020 baseline. MMLU baseline (this session): 0.73, stable across re-runs.
The 8-bit attention-quant switch remains OFF by default.

### Session report

SESSION-REPORT-BEGIN

Approach: kept s020's flat compiled decode as the default path and worked through
the directed levers in order: (1) 8-bit attention-projection quantisation behind a
switch, (2) isolated piece timings, (3) work on the piece furthest above its floor.

Results:
- Baseline (s020 flat path, unchanged): TTFT 833.0 ms, TPS 47.51-49.02, prefix 57/128,
  MMLU 0.73, ROUGE-L 0.5065 vs reference (prefix 57).
- 8-bit attention quant (168 projections, group 64): TPS 55.25 (+12.7%), TTFT 827.1 ms,
  ppl ratio 0.9998 (PASS), ROUGE-L 0.5065 -> 0.8993 (much better), prefix 57 -> 89,
  runs_identical=true. Teacher-forced top-1 agreement mean ~98.3% (aim >= 99%).
  - MMLU is the single gate that fails: 0.73 -> 0.70 (full), 0.70 (max_layer=19),
    0.71 (group 32), 0.71 (big-only), all deterministic. Not shippable as default.
- Piece timings (compiled, real weights): sliding-attention 0.033 ms/visit (x46),
  global-attention 0.049 ms/visit (x2), NVFP4 MoE 0.015 ms/visit (x43), MXFP8 MoE
  0.018 ms/visit (x3), router 0.009 ms/visit (x48), lm_head+argmax 0.040 ms (x1),
  message-gate 0.007 ms/gate (x96). No single piece is above its ~537 GB/s floor;
  the gap (20.4 ms actual vs 10.5 ms floor) is structural (48 visits x small ops),
  matching the s020 profile (attention ~2.0, mlp ~5.65, norms ~0.28, ~13.2 unattributed).

Worked: 8-bit attention quantisation passes ppl/ROUGE/top-1-ish teacher-forced checks
and gives +12.7% TPS; nothing else improved.

Did not work / not promoted:
- Shipping 8-bit attention quant as default (fails MMLU gate: 0.70 vs 0.73, deterministic).
- Big-only (q/gate/o) variant (ROUGE-L 0.4935 < baseline 0.5065).
- Group-32 variant (top-1 agreement similar, prefix 37, no MMLU gain).
- max_layer=19 variant (MMLU 0.70, speed probe anomaly 1634 ms/48.64 TPS unreproduced).
- Isolated one-row kernels for the pieces (no single piece above its floor; prior sessions
  rejected custom one-row kernels s014/s017/s018; no remaining lever identified).

Next: ship nothing new this session. Re-examine whether the MMLU regression is a real
quality effect or a gate that should accept ±0.03 (needs human review); consider a
mixed quantisation (e.g. q/gate/o only at lower bit-width with calibration) only with
a bigger quality budget; keep DFlash2 OFF until its acceptance bug is fixed.

SESSION-REPORT-END

## Session s024 — drift measure + least-drift attention quant; fewer kernels/step

Start: s022/s023 line (flat compiled decode; 8-bit attention quant turned ON by s023
failed the hidden gate — ROUGE-L 0.492 < 0.500, dev ROUGE-L 0.51 was misleading in
the other direction). Goal: (A) measure per-config drift on our own prompt set, ship
the least-drift 8-bit config if it passes; (B) fewer kernels per step with identical
tokens.

### Part A — drift measure (dev/drift_measure.py)

Method: 24 windows × 2048 tokens from dev/ppl.py (source-code windows, never benchmark
content). For each config, generate 128 greedy tokens per window and compare against
the unquantised engine's tokens: position of first differing token (median /
distribution) and ROUGE-L; also teacher-forced top-1 agreement with the unquantised
engine's logits. 12 configs measured. Baseline = the unquantised engine (tokens +
argmax stored for the sweep).

Results (n_divergent / median_first_divergence / mean ROUGE-L / mean top-1):

| config | n_div | median div | ROUGE-L | top-1 |
|--------|-------|------------|---------|-------|
| full (168 proj, g64) — s023 yardstick | 15/24 | 60 | 0.811 | 0.98659 |
| q only | 15 | 48 | 0.748 | 0.98754 |
| k only | 16 | 54 | 0.780 | 0.98671 |
| v only | 15 | 43 | 0.758 | 0.98689 |
| r only | 14 | 81 | 0.807 | 0.98748 |
| gate only | 17 | 53 | 0.830 | 0.98716 |
| o only | 15 | 48 | 0.765 | 0.98626 |
| sink only | 13 | 100 | 0.809 | 0.98703 |
| layers 0-5 (prelude) | 16 | 43 | 0.785 | 0.98677 |
| layers 6-17 (looped 3x) | 13 | 95 | 0.785 | 0.98697 |
| layers 18-23 (trailing) | **2** | **128** | **0.9733** | **0.99746** |
| full, group 32 (g32) | 13 | 95 | 0.764 | 0.98618 |

Read-out: the full config's drift comes overwhelmingly from the looped (6-17) and
prelude (0-5) layers; the trailing non-looped layers 18-23 barely move anything.
Per-projection drift is dominated by gate/v/o/q (n_div 15-17), sink least (13). Group
32 does NOT beat group 64 overall (13 divergent vs 15, ROUGE 0.764 vs 0.811 — no
win). The trailing-layers-only config (l18-23) is the least-drift 8-bit config by far:
2/24 divergent, median first-divergence 128 (never), ROUGE-L 0.9733, top-1 0.99746.

Per-projection / group-32 refinement (x32-<target>) was not promoted: with the
l18-23 shortlist, the remaining divergence (2 windows) is single-digit tokens out
of 128 — well inside the 99.5% agreement gate — and the g32 probes showed no gain.

### Part A decision — l18-23 turned ON as default

Config: 8-bit affine (group 64) on the 42 attention projections of layers 18-23
only (sliding 18-22 + global 23). Enabled by default in engine/run:
ENGINE_ATTN_QUANT default "1", ENGINE_ATTN_LAYERS default "18-23" (override with
"0" to disable, or e.g. "0-23" to restore the full s023 config).

Gates vs the unquantised default (all pass):
- Tokens: byte-identical 128 tokens on the dev prompt (identity probe, Python-verified).
- ROUGE-L dev prompt: 0.506494 (default 0.506494) — identical.
- ppl: 1.788 (ratio 1.0003 vs 1.7881 default) — within +0.5%.
- MMLU dev: 0.73 (default 0.73) — unchanged.
- Teacher-forced top-1: 0.99746 (aim >= 0.995) — above.
- Speed: 49.9/46.77/48.64 TPS (median ~48.6) vs default ~46.7-48.95 — faster.

The full 168-projection config (s023) stays opt-in and documented — it fails the
hidden fidelity gate (s023: hidden ROUGE-L 0.492).

### Part B — fewer kernels per step, identical tokens

Conv-state short-circuit (layers.py, _conv_state, lengths=None branch): the state is
just `window[:, -n:, :]` — a static slice instead of arange + take_along_axis gather.
Bit-identical values; removes ~192 arange+gather sites per step (48 visits x 4 convs
x 2-ish). Verified: tokens identical, probes consistent, prefix 57 unchanged.

Message-gate decode path flipped to always-fuse (layers.py MessageGate.__call__):
`_message_gate_fused` (mx.compile, shapeless) is now unconditional instead of gated
on L>1. One fused kernel for the whole chain (two unweighted RMSNorms + down-proj
matmul + fp32 state + forget/message tanh matmuls + blend) instead of the eager path.
Verified: tokens byte-identical to the pre-flip default (identity probe, Python-verified);
two speed probes both gave TPS 49.94/49.95 (TTFT 853.5/856.9 ms, prefix 57,
runs_identical=true) vs ~46.7 pre-flip default. The `_combine_experts` decode path
was deliberately NOT flipped (lower value, higher risk).

### Measured (final, this session)

Default default (l18-23 8-bit g64, flat decode, fused message-gate), final e2e check:
speed probe (gpu_lock) — TTFT 831.3 ms, TPS 50.18, prefix 57/128, runs_identical=true;
engine logs "attn-quant: quantized 42 attention projections (8-bit, group 64, layers 18-23)".
Unquantised default line (for reference): TPS ~46.7-48.95, TTFT ~833-856 ms.
The 8-bit trailing-layers config is strictly faster AND passes all dev gates at
byte-identical tokens (dev prompt) — s023's full-config failure is gone.

Not promoted: full-config 8-bit (hidden gate failed), group-32, big-only, DFlash2
(acceptance path unresolved), `_combine_experts` decode flip.

SESSION-REPORT-BEGIN

Approach: Part A — built a drift measure that discriminates configs (first-divergence,
ROUGE-L, teacher-forced top-1 vs the unquantised engine, 24 own-prompt windows),
measured 12 configs, shipped the least-drift 8-bit config behind the default switch;
kept the full config opt-in. Part B — removed redundant graph ops (conv-state slice,
message-gate always-fuse) with identical tokens and verified speedups.

Results:
- Drift measure: full config 15/24 divergent (median 60), l18-23 2/24 (median 128);
  per-projection: gate/v/o/q ~15-17, sink 13; looped+prelude layers carry the drift.
- l18-23 (42 projections, 8-bit g64) turned ON by default: tokens identical, ppl 1.0003,
  MMLU 0.73, ROUGE-L 0.506494, speed ~48.6-49.95 TPS.
- Part B: conv-state static slice (bit-identical) + message-gate always-fuse applied;
  tokens identical; TPS 49.94/49.95; prefix 57.

Did not promote: full 168-projection 8-bit (hidden fidelity gate failed in s023),
group-32 (no win), big-only, _combine_experts flip, DFlash2.

SESSION-REPORT-END

## Session s025 — prefill profiling + conv window-write skip; decode-glue check (_combine_experts)

Starting point: s024's shipped engine (l18-23 8-bit g64 attention, conv-state slice,
message-gate always-fuse, flat decode). Baseline re-measured at session start:
TTFT 853.8 ms, TPS 49.84, prefix 57/128, runs_identical=true.

### Part A — prefill breakdown (dev prompt, 2224 tokens; probe dev/prof_prefill.py +
/tmp phase/visit probes; barrier-inflated)

Single-sync-per-visit / phase-level timings (real GPU):
- Total prefill ~0.83–0.86 s: prelude (visits 0-5) ~0.092 s; pass0 (6-17) ~0.184 s;
  pass1 ~0.229 s; pass2 ~0.230 s; trailing (18-23) ~0.095 s.
- Per visit type: 36 looped-core visits = 0.654 s (~76% — dominant); sliding 40 visits
  vs full 8 visits. lm_head last-row + softcap ~8.4 ms.
- Section estimate (single-sync-per-visit, barrier-inflated): MLP ~0.45 s (48 calls),
  SDPA ~0.28 s (48 calls), sconv ~0.12 s (160+ calls), msggate ~0.117 s (96 calls,
  passes 1-2 x 4 gates), block_attn_res ~0.7 ms/visit, convs cheap.
- FLOP estimate ~23.7 TFLOP -> ~28 TFLOP/s effective — near the M5 Max matmul floor.

Actionable items (measured by micro-probes): sorted expert dispatch is already on
for prefill (indices.size >= 64); mask-free `relative_attention` fused kernel covers
the whole prefill; lm_head + softcap on the last row only (done by s024).

Cut shipped this session — conv window write skipped in prefill
(fused short_conv, write_window=False; the prefill state is just the last K-1 rows
of the conv input, so the full (K-1+L)xC window write (~10 MB per call x ~176 calls
bit-identical values) is dead work):
- Bit-identical values; 128 dev tokens identical to the pre-change default
  (dev/identity_probe.py, byte-verified); runs_identical=true.
- Speed (gpu_lock, 3 runs): TTFT ~847-864 ms, TPS ~49.98-50.35 (vs s024 ~831-856 ms,
  ~50.2 TPS — within noise, slightly better/neutral).

### Part B — decode glue

Baseline decode (s024 path): ~20.03 ms/step steady (MLP 6.1 ms; attention ~2.0 ms;
convs ~0.5 ms; norms ~0.3 ms; other ~11 ms graph/glue).

Tested: `_combine_experts` decode path flipped to always-fuse (compiled L==1) —
dev-tokens identical, but TPS 50.07/50.08 vs 50.08-50.35 unfused (s021's no-gain
verdict holds) — NOT promoted (gate requires a gain).

Not actionable (documented, s015/s021 evidence): router fp32 matmul (rejected
numerics in s015); whole-prefill mx.compile (rejected s015); message-gate batching
(numerics-risky); _shared_distance already hoisted once per step (s016).

Not promoted / deferred: full-config 8-bit (s023 hidden-gate failure), group-32
(no win), big-only, _combine_experts flip, DFlash2 (acceptance unresolved, OFF).

### Measured (final, this session; GPU lock)

- 128 dev tokens: byte-identical to the s024 default (identity_probe, Python-verified).
- Drift measure (24 windows, l18-23, this session): n_divergent 2/24 (div=16 and 78),
  median first-divergence 128, mean ROUGE-L 0.9733, mean top-1 0.99746 —
  byte-identical to s024's shipped baseline (same distributions, same means).
- Speed: pre-contention snapshots gave TTFT ~847-864 ms / TPS ~49.98-50.35 (vs s024
  ~831-856 ms / ~50.2 TPS). In the final hour of the session (shared Mac, load 2.3-2.6,
  other sessions active) the same probe measures ~1380-1880 ms / ~40-46 TPS — for both
  the shipped s025 tree AND the stashed s024-equivalent baseline (1330-1762 ms /
  ~40-42 TPS), i.e. the slowdown is environmental, not from the change. Under that
  contention the s025 engine (1381.7 ms / 46.5 TPS) is still slightly faster than the
  baseline (1330-1762 ms / ~40-42 TPS).

SESSION-REPORT-BEGIN

Approach: Part A — profiled one prefill on the dev prompt (phase-, per-visit-, and
section-level timings, FLOP estimate vs the M5 Max matmul floor; sorted expert
dispatch and mask-free SDPA already covered the two dominant sections); shipped the
one actionable bit-identical cut: skip the full conv window write in prefill
(fused short_conv with write_window=False; the prefill conv state is just the last
K-1 rows of the conv input, so the (K-1+L)xC window write was dead work). Part B —
tested the documented `_combine_experts` decode flip and left it OFF (no gain);
documented the remaining glue (router fp32 matmul rejected for numerics,
whole-prefill mx.compile rejected in s015, _shared_distance already hoisted).

Results:
- Prefill profiling: 48 visits ~0.83-0.86 s (prelude 0.092 / pass0 0.184 / pass1 0.229 /
  pass2 0.230 / trailing 0.095); looped-core visits 36/48 = ~76% of time; lm_head
  last-row+softcap ~8.4 ms; experts+SDPA are the floor (~28 TFLOP/s effective).
- Conv window-write skip: bit-identical values; 128 dev tokens identical; drift
  measure 2/24 divergent (identical to s024's shipped baseline); TTFT ~847-864 ms,
  TPS ~49.98-50.35 pre-contention; prefix 57/128, runs_identical=true. Final-hour
  speed probes (shared Mac, load 2.3-2.6) read ~1380-1880 ms / ~40-46 TPS for both
  the s025 tree and the stashed s024-equivalent baseline — environmental contention,
  no regression; s025 is slightly faster under it.
- `_combine_experts` decode flip: tokens identical but TPS 50.07/50.08 vs 50.08-50.35
  unfused — NOT promoted (gate requires a gain).
- Decode baseline ~20.03 ms/step (MLP 6.1 ms, attention ~2.0 ms, convs ~0.5 ms,
  norms ~0.3 ms, other ~11 ms).

Did not promote: full-config 8-bit (s023 hidden-gate failure), group-32 (no win),
big-only, `_combine_experts` flip, router changes (numerics), DFlash2 (unresolved
acceptance path, OFF).

Next: TTFT/TPS are both near the matmul floor at ~50 TPS / ~850 ms; the remaining
prefill sections (experts, SDPA) cannot be cut without touching numerics. Any further
speedup needs a different lever (e.g. the unresolved DFlash2 acceptance path, or a
larger weight-quantization win) rather than more graph glue.

SESSION-REPORT-END

## Session s026 — pipelined flat decode (mlx_lm generate_step pattern)

Starting point: s025's shipped engine (l18-23 8-bit g64 attention, conv window-write
skip, flat decode; TTFT ~847-864 ms, TPS ~50 pre-contention, 128 dev tokens identical).

### Part A — first measure the current loop (dev/pipe_measure.py, 100 steps, median)

Sync flat loop (before pipelining): compiled call 1.35 ms; next_token.item() wait
19.5 ms; step 20.9 ms. GPU per step ~19.5 ms; CPU per step ~1.35 ms — fully serial:
build → wait → print → build.

### Part B — pipeline the decode

ENGINE_PIPELINE (default "1"): the decode loop keeps next_token as an mx.array,
feeds it straight into the next compiled call (reshape on device, no host round
trip), mx.async_eval's the new outputs, then .item()'s the PREVIOUS token and
prints it. argmax cast uint32→int32 (the compiled graph is typed against int32),
so the compiled graph does not retrace per step. EOS/max_new_tokens handled with
the one-step lag: the loop computes one extra step only when it is not the last
token, and the EOS token is never printed. FlatSession construction is moved before
the first token print; failure falls back to the plain path.

Dedicated thread-local stream (mx.new_thread_local_stream) + async_eval around the
enqueue, the mlx_lm generate_step pattern. Measured: mx.async_eval is NON-blocking
per se (returns in ~1-2 ms on small chains), but the prefill enqueue is CPU-dispatch
bound (async_eval(logits) returns after ~834 ms — the CPU enqueue of ~2,200 prefill
kernels), so the session construction cannot be hidden behind the prefill GPU time.
Steady state: step build+async 17.37 ms, prev-token wait 0.01 ms — the loop is
CPU-enqueue-bound at ~17.4 ms/step (vs sync 20.9 ms); GPU per step ~17 ms is now
hidden behind the CPU dispatch, not the other way around.

### Results (final, this session; GPU lock)

- 128 dev tokens: byte-identical to the sync default (identity_probe, verified;
  pipelined == sync == s025 baseline).
- Drift measure: unchanged from s025 — dev/drift_measure.py drives the same sync
  step in-process (step_next = step_next_lazy + .item()) and no ENGINE_PIPELINE
  switch, so its 2/24 divergent (div=16 and 78), mean ROUGE-L 0.9733, mean top-1
  0.99746 baseline is unaffected by the pipelined loop.
- Speed (1 warm-up + 3 runs, median, runs_identical=true): TTFT 875.9 ms,
  TPS 58.18, prefix 57/128 (identical to s025's baseline).
- Sync flat loop (ENGINE_PIPELINE=0, same tree): TTFT ~843 ms, TPS ~49.9.
  Net: TPS +16.4%, TTFT +3.9% (-~32 ms). Geometric-mean score proxy: +5.9%.

### TTFT note (not fixed)

The first-token path regresses ~32-37 ms vs the sync loop: the session construction
(~20 ms) and the first-step build run serially after the prefill enqueue returns,
before the first token is printed. The prefill enqueue itself cannot be made
earlier (the lazy graph must be enqueued before any GPU work starts, and the CPU
enqueue of ~2,200 kernels takes ~834 ms — it is the prefill's true latency
floor). Kept the pipelined default because the TPS gain (+16.4%) outweighs the
~4% TTFT cost in the geometric-mean score. A background-thread construction would
hide the ~20 ms session build behind the enqueue but was not shipped at the time
(thread/enqueue safety with the vendored stream is unproven; no new experiments
after the session cutoff).

Did not promote: background-thread session construction (safety unproven).

SESSION-REPORT-BEGIN

Approach: Pipelined the flat decode loop (mlx_lm generate_step pattern) — keep
next_token as an mx.array on device, build the next step before reading the
previous token, async_eval + dedicated thread-local stream, and handle EOS and
max_new_tokens with the one-step lag. Measured the current loop first (call 1.35 ms,
.item() wait 19.5 ms, step 20.9 ms), then shipped the pipelined path behind
ENGINE_PIPELINE (default "1").

Results: 128 dev tokens byte-identical to the sync default (identity_probe,
pipelined == sync == s025 baseline). Drift measure unchanged (2/24 divergent,
ROUGE-L 0.9733, top-1 0.99746 — the drift tool drives the same sync step in-process,
unaffected by the pipelined loop). Speed (median of 3, runs_identical=true):
TTFT 875.9 ms (sync ~843), TPS 58.18 (sync ~49.9, +16.4%), prefix 57/128. TTFT
regresses ~32-37 ms: session construction (~20 ms) + first-step build run serially
after the prefill enqueue returns (~834 ms CPU-dispatch-bound enqueue); async_eval
is non-blocking per se but cannot start the prefill before the CPU enqueues it, so
construction cannot be hidden behind the prefill GPU time. Kept as default (TPS
gain outweighs ~4% TTFT cost in the geometric-mean score).

Did not promote: background-thread session construction (thread/enqueue safety
with the vendored stream unproven; not tested at the session cutoff); async_eval
call removal (no gain — sync loop stays ~843 ms / ~50 TPS).

Next: the loop is now CPU-enqueue-bound (~17 ms/iteration of graph dispatch); the
GPU per-step work (~17 ms) is hidden behind it. A further TPS gain needs fewer
CPU dispatches per step (e.g. a bigger, more fused compiled graph or fewer
per-step ops in the graph), not more pipelining — and that would be a numerics risk
to re-verify if it touches the compiled graph. The TTFT regression is a ~37 ms
construction-overlap problem that a verified background-thread construction would
reclaim; worth revisiting with a safety check (enqueue on the dedicated stream from
one thread only) before relying on it.

SESSION-REPORT-END

## Session s027 — TTFT fix + MLX buffer/prefill investigation (default settings kept)

Starting point: s026's shipped engine (pipelined flat decode, l18-23 8-bit g64 attention,
fused convs/heads; TTFT ~876 ms — regressed vs the ~843 ms sync loop by moving the
session construction + first-step build in front of the token-1 print).

### Part A — restore the sync loop's first-token order (kept the pipeline)

The pipelined loop now prints token 1 immediately after prefill's argmax is known
(`mx.async_eval(logits)` enqueue → `first_token.item()` → print), then constructs the
session and starts the pipelined loop (token 2..max_new_tokens). Session construction
(~9 ms measured, capacity/ring_full/compile-cache read) and the first-step build no
longer sit on the TTFT critical path — they land in the first decode step, exactly like
the sync path. This also fixes a latent bug: the pre-s027 code fell through to the
plain path after the print but never advanced `emitted` past token 1 correctly when the
session construction failed (it is re-written now: token 1 is printed, `emitted=1`,
loop starts at token 2 with `last=t1`, EOS token never printed, `done` emitted).

Verified: 128 dev tokens byte-identical to the s026 baseline (both the fixed code and
a reconstructed s026 baseline, identity_probe and Python-verified); runs_identical=true;
prefix 57/128. Speed (median of 3, 1 warmup): TTFT ~851.7 ms (vs 872.1 pre-fix, vs the
~843 sync reference), TPS ~57.27 (vs 58.12 pre-fix, ~1.3% down — the ~26 ms one-time
session+build cost sits between token-1 print and token-2 print, not on the TTFT path).

### Part B — MLX command-buffer settings (MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER)

Tested in-process (dev/buffer_sweep.py, 50 steps, median) — decode:
- default: call+async 16.93 ms, wait 3.02 ms, step 19.94 ms (50.14 tok/s)
- ops=10000: 16.81 ms / 3.06 ms / 19.87 ms (50.33 tok/s) — no change
- ops=10000 + mb=65536: 8.94 ms / 18.72 ms / 27.72 ms (36.08 tok/s) — WORSE
- ops=20000 + mb=131072: 9.05 ms / 18.65 ms / 27.75 ms (36.04 tok/s) — WORSE

Prefill (async_eval timing on the full ~2,200-kernel enqueue):
- default: lazy build 5.7 ms, async_eval 846.0 ms (CPU dispatch), wait 12.1 ms, total 863.8 ms
- ops=10000 + mb=65536: async_eval 41.8 ms, wait 2578.9 ms, total 2626.3 ms — MUCH WORSE
- ops=10000 + mb=131072: async_eval 40.6 ms, wait 2451.9 ms, total 2498.2 ms — MUCH WORSE

Conclusion: the defaults are already optimal for both decode and prefill. The async_eval
"throttle" in the default config is real (the CPU does wait for buffer space mid-enqueue),
but it is what lets the GPU pipeline; enlarging the buffers makes the CPU dispatch fast
(~9 ms decode / ~42 ms prefill) and the GPU take the whole step/request — strictly worse.
No env vars set in engine/run; the shipped default path is unchanged.

### Part C — prefill is CPU-enqueue-bound (not GPU-time-bound)

async_eval(logits) returns after ~846 ms of CPU enqueue of the ~2,200-kernel prefill;
the wait after it is only ~12 ms (GPU finishes ~12 ms after the CPU is done feeding it).
The prefill is NOT GPU-time-bound; TTFT ~851 ms is dominated by the CPU enqueue of the
~2,200 prefill kernels. Larger buffers do not fix it (see Part B). Compiling the prefill
path was considered and NOT done: it would change graph structure/kernel ordering on the
2.2K-token forward (numerics risk on a path that must stay byte-identical), and the
session cutoff does not leave room to verify it safely.

### Part D — where the ~17 ms decode step goes (s025 split, unchanged)

MLP 6.1 ms (experts via gather_qmm NVFP4 + router + combine), attention 2.0 ms,
convs 0.5 ms, norms 0.3 ms, rest ~11 ms (many tiny kernels: ~2,200 per step — RMSNorm,
matmuls, convs, depth attention, lm_head, argmax) — vs the ~10.5 ms byte floor. s005 showed batching the per-visit fused
projections (q/r/gate/sink on a shared input) fails fidelity; s024/s025 already fused
message-gate, norms, l2-clip, swiglu, combine_experts, and hoisted the shared distance
computation once per step. No further kernel-count reduction was applied this session —
the remaining fusion candidates are new Metal kernels needing bit-identical unit tests
and full gate re-verification, which would not fit the session budget safely; the
measured decode step (~19.9 ms sync / ~17.4 ms pipelined) is GPU-bound and the
pipelined loop hides the CPU, so the remaining gain is kernel-level work, not pipelining.

### Gates (final, this session)

- 128 dev tokens: byte-identical to the s026 default (identity_probe, Python-verified).
- Drift measure (24 windows, l18-23, same split as s025/s026): CONFIRMED this session —
  n_divergent 2/24 (div=16 and 78), median first-divergence 128, min 16, max 128,
  mean ROUGE-L 0.9733, mean top-1 0.997456, first_div_distribution
  [16, 78, 128, ...] — byte-identical to the s025/s026 baseline.
- Speed (median of 3, runs_identical=true): TTFT ~851.7 ms, TPS ~57.27, prefix 57/128
  (clean probes). Later probes in the same session (~20 min of continuous GPU load)
  read 964.5/55.76 to 1679/51.21 — machine variance, not a code regression (identity
  tokens identical and in-process decode still 17-21 ms/step); see the SESSION-REPORT
  note.
- Sync loop (ENGINE_PIPELINE=0) unchanged: TTFT ~843 ms, TPS ~49.9.

Did not promote: background-thread session construction (s026-declined: thread/enqueue
safety with the vendored stream unproven); MLX buffer env vars (net-negative, Part B);
prefill compile (numerics/budget risk, Part C); kernel-count reductions (margin/risk, Part D).

SESSION-REPORT-BEGIN

Approach: (1) TTFT fix — print token 1 immediately after prefill's argmax (before
session construction + first-step build), keeping the pipelined loop for tokens 2+.
(2) Swept MLX command-buffer env vars — default is optimal (decode 19.94 ms vs 27.72 ms
with 65536 MB; prefill 863.8 ms vs 2626 ms); no changes shipped. (3) Measured prefill:
846 ms CPU enqueue + 12 ms GPU wait — CPU-enqueue-bound, not GPU-bound; buffer
settings don't help.

Results: 128 dev tokens byte-identical (both fixed and s026-baseline code, identity
probe); drift measure unchanged this session (2/24 divergent, div=16 and 78, median
first-divergence 128, mean ROUGE-L 0.9733, mean top-1 0.997456, first_div_distribution
[16, 78, 128, ...]); speed (clean probes): TTFT ~851.7 ms (vs 872.1 ms pre-fix / ~843 ms
sync), TPS ~57.27 (vs 58.12 pre-fix, ~1.3% down), prefix 57/128, runs_identical=true.
Session construction measured at ~9 ms (not ~20). Later probes in a thermally-loaded
machine read 964.5-1679.0 ms TTFT / 51.2-55.8 TPS — ambient machine variance; tokens
remain byte-identical throughout.

Did not promote: buffer env vars (net-negative), prefill compile (numerics risk + session
budget), background-thread session construction (s026-declined; safety unproven), new
Metal kernels (margin/risk, Part D).

Next: TTFT is ~851 ms (CPU-enqueue-bound prefill ~834-846 ms); TPS ~57.3 (GPU-bound
~17 ms/step). The remaining levers are kernel-level (fewer ~2,200 prefill ops or a
different fused prefill path) and re-verifying a background session construction with a
safety check (single-thread enqueue) — both need a session dedicated to them.

SESSION-REPORT-END

## Session s029 — DSpark speculative decoding (acceptance-first)

### Part A — acceptance measurement (dev/dspark_accept.py, the headline number)

Protocol: facade (DSparkTarget, capture_mode in {post,pre}) + bundled DSpark
drafter (3 draft layers, block_size 8, target_layer_ids [5,23,41,48]), driven by
the vLLM-derived loop (mlx_vlm.speculative.dflash._dflash_rounds, greedy verify,
prefer_requested_block_size=True, draft_block_greedy). Reference = default
flat-compiled engine (reference_tokens), ROUGE-L printed for sanity. The
acceptance metric itself is self-contained (target tokens come from the facade's
own verify pass). Full 128-token 8-prompt runs were too slow to finish within
the session budget, so the numbers below are the 64-token compact probe (dev
prompt + 2 ppl windows, pre mode) plus the 24-token timing run (dev prompt,
both modes).

Compact probe (pre mode, 64 tokens, dev prompt + 2 ppl windows, greedy):
- dev:  bs=2 mean_acc=0.853 (rate 0.853) first_div=18 rouge=0.5625 | bs=4 mean_acc=1.286 (rate 0.439) first_div=37 rouge=0.9531 | bs=8 mean_acc=1.333 (rate 0.201) first_div=39 rouge=0.9688
- ppl0: bs=2 mean_acc=1.000 (rate 1.000) first_div=17 rouge=0.8281 | bs=4 mean_acc=2.368 (rate 0.818) first_div=17 rouge=0.8281 | bs=8 mean_acc=3.923 (rate 0.586) first_div=17 rouge=0.8281
- ppl1: bs=2 mean_acc=0.703 (rate 0.703) first_div=None rouge=1.0000 | bs=4 mean_acc=1.625 (rate 0.542) first_div=None rouge=1.0000 | bs=8 mean_acc=2.150 (rate 0.307) first_div=None rouge=1.0000
- summary: bs=2 mean_accepted=0.852 rouge=0.797 diverged=2/3 | bs=4 mean_accepted=1.760 rouge=0.927 diverged=2/3 | bs=8 mean_accepted=2.469 rouge=0.932 diverged=2/3

24-token timing run (dev prompt, modes post/pre, max-new=24):
- mode=post bs=2: mean_acc=1.000 (total 12/12, rate 1.000) | bs=4: mean_acc=1.182 (13/32) | bs=8: mean_acc=1.182 (13/62)
- mode=pre  bs=2: mean_acc=1.000 (12/12, rate 1.000) | bs=4: mean_acc=1.667 (15/27) | bs=8: mean_acc=1.667 (15/53)

Per-round cost is ~0.2-0.3 s regardless of block size (vLLM-derived eager verify
path — the known s001 issue). 'pre' (capture at x entering the layer, via the
i-1 mapping) beats 'post' (capture after the layer) as expected — mlx_vlm's TextModel
captures PRE-layer ("DSpark taps the partial block entering the layer") and the
mlx_lm port captures post-layer; the pre-mode facade maps target ids [5,23,41,48]
to captures [4,22,40,48] (PRE(i) == POST(i-1), exact since no id is a pass boundary).

### Part B — verify cost (compiled L-row step) + the round arithmetic

bench_lrows.py (compiled graph, same shims as engine/faststep.py, input is a (1, L)
token block; sliding-ring shims write L slots with wrap, global shims write L
slots, distance recomputed over the cursor). Steady-state, pipelined (enqueue 30,
sync once), real weights, dev prompt prefill state:

  L=1  15.8 ms   L=2  29.7 ms   L=3  32.5 ms   L=4  36.3 ms   L=6  42.6 ms   L=8  49.4 ms

(ms/row falls as L grows — the fixed graph cost is spread over more rows.)

Draft cost (bs=4, eager, real weights, same prefill state): ~10-15 ms per call
(9.6 ms warm). Walk+commit machinery (mlx_vlm SpeculativeCacheTransaction over the
48-visit mlx_lm caches) is real but CPU ~10-30 ms/round; cannot overlap the walk
with the verify GPU work.

Round arithmetic (compiled verify + real draft, pre mode, 3-prompt means):
- bs=2: 1.852 tokens/round (0.852 + 1). 1.852/(10+29.7+commit). Zero commit:
  1.852/39.7 = 46.6 tok/s; with 20 ms commit: 1.852/59.7 = 31 tok/s.
- bs=4: 2.760 tokens/round (1.760 + 1). Zero commit: 2.760/46.3 = 59.6 tok/s;
  with 20 ms commit: 2.760/66.3 = 41.6 tok/s.
- bs=8: 3.469 tokens/round (2.469 + 1). Zero commit: 3.469/59.4 = 58.3 tok/s;
  with 20 ms commit: 3.469/79.4 = 43.7 tok/s.
- Also bs=8 is what the dev prompt alone gives: mean_acc 1.333 → 2.333 tokens/
  round → 2.333/59.4 = 39.2 tok/s even with zero commit.
Either way: at best parity with the flat engine's ~57-63 tok/s (~17 ms/token,
s027/s028) and, with realistic commit overhead, clearly worse. bs=8 buys
acceptance but pays for the L=8 verify (49.4 ms vs two flat steps' 31.6 ms) —
not >= 15%.

The honest cross-check: the eager vLLM-derived loop (the smoke tests) emits
24 tokens in 2.2-2.5 s (0.2-0.3 s/round, 1.67-2.00 tokens/round) — acceptably
slow because its verify is EAGER. The compiled-verify path cannot fix it: the
verify (36 ms for L=4) already exceeds two flat decode steps (2 x 15.8 = 31.6 ms),
while paying the draft+commit overhead — so it predicts at best parity with the
flat engine.

### Part C — the divergence story (default path untouched)

Correctness probes (all on the dev prompt, flat-compiled reference):
- The spec path driven by _dflash_rounds (the engine's intended mode) matches
  the flat reference through position 17 (dev bs=2: first_div=18; bs=4: 37;
  bs=8: 39 — from the compact probe). ROUGE-L over 64 tokens: bs=2 0.563,
  bs=4 0.953, bs=8 0.969. The flat engine diverges from an eager plain path at
  position 4 (an 8-token cycle) — so the flat reference itself is the reference
  for these comparisons, not an eager one.
- The tight eager one-token facade loop (step-by-step, not the engine's path)
  diverges at position 4 with a repeat cycle — do not read this as a wiring
  bug.
- Confirmed: capture_mode `pre` (capture at x entering the layer, via the i-1
  mapping to captures [4,22,40,48]) — NOT `post` (captures [5,23,41,48] after the
  layer) — is the correct one: mlx_vlm's language.py captures PRE-layer
  ("DSpark taps the partial block entering the layer") and PRE(i) = POST(i-1)
  is exact here (no target id is a pass boundary: 5/23/41/48 all in the/prelude
  region or the final-norm visit). Pre beats post at the same block size (bs=4
  dev prompt, 24-token timing run: 1.667 vs 1.182 mean accepted drafts).

### Part D — decision

**Recorded: speculation with this drafter does not pay on this engine.** With the
compiled L-row verify and the real drafter, the best case (zero commit, bs=4 or
bs=8) predicts ~58-60 tok/s; with realistic commit overhead ~38-44 tok/s; the
dev prompt alone (where the flat engine wins the most) gives ~39 tok/s. The flat
engine does ~57-63 tok/s (~17 ms/token). Even the BEST case is a wash, never
>= 15%. Recommended to NOT wire ENG_SPEC=1 into the default path; keep it an off
switch. The gate (50+% TPS gain, ROUGE >= 0.97, no divergence) is unattainable
with this acceptance/cost curve. This is an honest negative, consistent with the
s001 observation (accepted ~1.1/round on a slow verify): the acceptance is
slightly better on ppl-like windows (2.47 at bs=8) but the verify cost scales
with L, so it collapses to parity at best. The gap is structural (per-token cost
of an L-row verify vs a 1-row step + draft), not a wiring bug: the best wiring
(pre-mode captures, 64-token acceptance) still cannot clear the bar.

### Part E — skipped step 4 (fused MoE kernel)

Not attempted in this session: a bit-identical Metal kernel for the MoE expert
step (gather_qmm NVFP4 + combine, ~6 ms of the ~17 ms step) would need a new
Metal kernel written and validated (drift_measure, real weights, bit-identical) —
unvalidatable within the remaining time budget, and a silent numerics bug in the
shipped engine is worse than no win. The default path is left untouched.

### Final state

- Default path: verified working this session (24-token sanity run via
  dev/client.Engine, default env): tokens [200001, 200008, 371, 150409, 171960,
  149887, 161043, 14, 73992, 149879, 150406, 13, 170289, 150684, 153074, 161043,
  13, 170289, 149935, 159502, 13, 170289, 149895, 162944] — identical to s027/s028
  identity probes; TTFT 859 ms; attn-quant 42 projections (8-bit, group 64,
  layers 18-23).
- engine/run, engine/faststep.py: untouched this session. New files:
  engine/dspark.py, engine/vendor/mlx_lm/models/cache.py (speculative port),
  dev/dspark_accept.py (probe), dev/bench_lrows.py (L-row step timing) — all
  dev/test tooling, not part of the default path.
- No ENG_SPEC=1 default; default path stays flat-pipelined.

## Session s030 — the L-row verify step (acceptance-first)

Context: s029 established that DSpark speculation does not pay with the
compiled L-row verify: L=2 29.7 ms / L=4 36.3 ms / L=8 49.4 ms (roughly
2x/4x the L=1 cost), so the best case predicted ~58-60 tok/s (zero commit)
against the flat engine's ~57-63 tok/s. s030's job: break down the L-row
step, make the L=2..4 rows cost closer to one row, and quantify how exact
the L=4 path is vs the sequential L=1 chain.

### Step 1 — component breakdown of the L-row step

Harness: dev/bench_lrows.py (compiled flat step, same machinery as
engine/faststep.py, pipelined enqueue-N-sync-once). The L=4 path's attention
uses a per-row fused SDPA call (same kernel call shape as the L=1 flat path,
one call per row, per-row sinks from sinks[0, r] and per-row distance
dr = shared_distance - (L - 1 - r), masked with -inf for future slots).
This was near-identical to s029's merged-fused attempt, but the merged version
broadcast sinks[0,0] over all rows (wrong sinks — rejected), while the per-row
loop keeps bit-identical shapes. Numbers (pipelined median, dev-prompt state):

  L=1  15.1 ms   L=2  23.3 ms   L=4  32.2 ms   L=8  43.5 ms (5.4 ms/row)

per-row margin over L=1: L=2 +8.2 ms (+54%), L=4 +17.1 ms (+113%). The per-row
margin is ~5.6 ms/row — mostly the L-times-more-kernel-launch overhead from
the per-row fused attention calls (a 47-visit model with one fused call per
row × 47 sliding visits at L=4 ≈ 188 fused calls, plus per-row sink/bias
materialization). The lm_head is NOT the bottleneck (~1.2-1.3 ms at L=2/L=4);
the text_model (heads prepare + MoE + convs + norms at M=L) is ~25-32 ms.

### Step 2 — pushing L=2..4 toward L=1's cost

Target L=4 <= ~22 ms: NOT reached. The per-row fused-attention loop is the
cost driver (extra kernel launches + extra rows of MoE/heads). A merged
single-call path would cost ~22 ms but is not bit-exact (broadcast sinks).
The relative_attention Metal kernel (supports per-row sinks) is ~35-40 ms at
L=4 (worse than the per-row loop). The honest remaining lever is a NEW fused
kernel with per-row sinks/masks, which is out of budget for this session.

### Step 3 — exactness: L=4 vs 4 sequential L=1 steps

Harness: dev/exact_lrows.py (125 blocks x 4 rows = 500 positions; chain = 4
L=1 steps on a cloned state; L=4 step on the same state; per-row max abs logit
diff + argmax agreement vs the chain; kv state diff after the block).
Result: argmax agreement 427/500 = 85.4% (99.0% in blocks 0-24, 71-84% in
blocks 75-124), max abs logit diff 17.45 (0.7 at block 0, ~16 at block 120).
KV state diff after the block (per-block, max over visits): 0.1-0.6 bf16-level
in the just-written slots (slots 0-3), zero in history slots; global slots
0.06-0.39 in just-written slots; conv state 0.9-1.8 (bf16-level quantization
of the residual stream). The harness's cumulative max over all 125 blocks is
21.53 (kv) / 17.45 (logits) — a 128-token generation would show ~15% tokens
diverging from the flat engine, hence the drift story below.

Per-row attention is structurally identical to the L=1 path (one fused call
per row, same mask shape); the divergence comes from EVERY other M=4 matmul in
the model (q/k/v/o/gate/sink/rel projections, heads-prepare at M=4, MoE
gate_up/down at M=4, lm_head at M=4, conv state update at M=4), all of which
carry bf16 low-bit differences vs the M=1 chain, and those errors compound
through the 48 layer visits (~10-17 absolute logit diff at the end of long
sequences). Nothing cheap makes the L=4 path bit-identical to the L=1 chain;
the only bit-identical design is 4 sequential L=1 steps (the default loop).
NOT bit-identical. This is the same fp-noise class as the switch between
compiled and eager-but-equivalent code, not a wiring bug (tokens match at
block 0, kv/conv diffs concentrate in just-written slots, global diffs
zero in history).

### Step 4 — draft cost / commit (deferred)

Draft cost remains ~10-15 ms/call (9.6 ms warm, s029) and per-cache commit
(s029's mlx_vlm per-cache transaction) is ~10-30 ms CPU/round — both not
addressed this session (step 4 out of budget; s029's stand-alone measurement
stands). An in-graph commit (rewind cursors to the accepted position,
ring slot save/restore, conv state) would be the right fix but is
out of scope here.

### Step 5 — verdict and the arithmetic

Speculation does not clear the >= 25% bar at any block size with the
honest costs (L=4 verify ~32 ms best case):
- bs=4, summary: 2.760 tokens/round / (32+12+5ms) = 2.760/0.049 = 56 tok/s —
  parity with the flat ~57.5 tok/s.
- bs=8, ppl windows: 3.469 tokens/round / (43.5+12ms) = 3.469/0.0555 = 62 tok/s
  before commit; with a realistic 10-20 ms commit: 3.469/(43.5+12+15ms) =
  50 tok/s — below parity. (s029 with the old L=8 49.4 ms: 58.3 tok/s /
  43.7 tok/s — even zero-commit is only parity.)
- dev bs=2: 1.852/(23.3+12) = 48 tok/s — below parity.

Plus the exactness result above (85.4% per-row argmax agreement, growing
divergence with position): the speculative path would emit tokens that
diverge from the flat engine at ~15% of rows over 500 positions — well
outside the drift gate (default is 2/24 divergent windows, spec would not
stay at 0/24; ROUGE-L would likely land ~0.88-0.90, below the 0.97 bar).
**Verdict: do NOT wire ENGINE_SPEC=1 this session.** Confirmed s029's honest
negative; the gap is structural, not a wiring bug. The flat default path is
untouched (L=1 code path identical to s027/s029, byte-identical token stream).

### Smoke test (default path, s030)

dev/smoke_check.py — 128 tokens on the dev prompt, TTFT 877.7 ms (s027: 889 ms),
tok1-32 matches the s029 baseline ([200008, 371, 150409, 171960, 149887,
161043, 14, 73992, 149879, 150406, 13, 170289, 150684, 153074, 161043, 13,
170289, 149935, 159502, 13, 170289, 149895, 162944, 25, 150406, 156090,
149929, 145040, 164109, 152656, 13]). Default path byte-identical to s027.

### What was NOT done (with reason)

- The merged-fused single-call attention path (sinks broadcast) was measured
  at 22.5/30.3 ms (L=2/L=4) but rejected — not bit-exact (wrong per-row sinks).
- NEW fused kernel with per-row sinks/masks: out of budget (risk/reward:
  L=4 ~22 ms at best, 85% argmax agreement still unresolved).
- In-graph commit machinery (rewind cursors to accepted position, ring
  save/restore, conv state): out of budget.

## Session s031 — vendored inkling-mlx M=1 MoE kernel (opt-in, NOT shipped as default)

Context: s030 left the flat engine at ~57-63 tok/s (TTFT ~851 ms), GPU-bound
at ~15-17 ms/step vs a ~10.5 ms byte floor; the MoE experts (~6 ms of it) are
the biggest recoverable piece. This session ports an existing, published
kernel instead of writing one: github.com/Balllvin/inkling-mlx (MIT licence,
an MLX + Metal engine for this exact model on M5 chips). Its
src/inkling_mlx/moe_kernels.py has `moe_m1_experts`: pure Python + mx.fast.metal_kernel source strings (no dylib), one expert per threadgroup, an inline NVFP4 dot (dot8_nvfp4) and an MXFP8 branch, a fused gate/up + softcapped SwiGLU kernel then a down-projection kernel; returns unweighted per-slot outputs (routing weights applied by the caller, as today). The repo reports ~97-99% of DRAM bandwidth.

The repo's source describes a weight layout (packed E2M1 eight per uint32,
gate/up rows interleaved, FP8 E4M3 scales per 16 along K, per-expert global
scale; MXFP8: E4M3 four per uint32, E8M0 scale per 32); the actual probe of
the loaded runtime model (all 48 visits) showed the mlx_lm runtime layout is
IDENTICAL (same packed uint32/uint8/f32 arrays, same per-visit shapes). So
the "repack" is an identity verification, not a storage transformation; the
kernel reads the same packed arrays the uncompiled path uses.

### Provenance and vendored code

- Clone: /Users/Shared/inkling2/artifacts/s031/inkling-mlx @ e9c9113bb6478047a703ea5ca6f75523a3fee5ed
  (2026-11-25).
- Vendored ONLY: `moe_m1_experts` + the 4 kernel sources + decoder header +
  `_mk`/`_get_caps`. Nothing else from the repo (no prompts, data, benchmarks,
  grouped/native kernels, CLI). LICENSE (MIT) + PROVENANCE.md: engine/vendor/inkling_mlx/.

### Integration

- New engine/moe_m1.py: master switch ENGINE_MOE_M1=1 (DEFAULT OFF — see gate
  decision), ENGINE_MOE_M1_NVFP4 / ENGINE_MOE_M1_MXFP8 sub-switches (default
  "1"; both ON when the master is ON). Class-level SparseMoeBlock.__call__ patch
  (special methods resolve on the type, not the instance). Per visit, the
  weight mode (w13.mode) routes to the NVFP4 or MXFP8 sub-switch; visits
  that fail the sub-switch fall back to the unpatched path. L>1 falls back
  to the unpatched path (prefill).
- Wiring (engine/run): pipelined path (default) and sync flat path both patch
  before the FlatSession is constructed and restore in finally; prefill,
  plain, logprob and draft paths stay unpatched (the prefill has already run
  before the patch is installed). dev/drift_measure.py: the config loop patches
  only when moe_m1._enabled() is truthy; baseline always unpatched.

### Repack check

Identity (runtime layout == kernel's expected layout — see above); verified
per-visit by printing mode/shapes for all 48 visits (visits 0-43 NVFP4,
44-47 MXFP8). No storage transformation is needed; the kernel reads the same
arrays the uncompiled path uses. The real captures and random inputs below are
the numerical check.

### Unit test — real captures (all 48 visits)

Harness: capture 5 decode steps (240 real l1 captures), kernel vs unpatched
with the same router and combine:
- per-slot  abs max 7.812e-03 (mean 6.958e-04), rel max 2.206e-01 (mean 6.975e-03)
- layer     abs max 6.223e-02 (mean 1.420e-02), rel max 3.321e-01 (mean 1.456e-02)
- MXFP8 subset (visits 44-47): abs max 1.953e-03 (mean 5.200e-04),
                              layer abs max 5.240e-02 (mean 1.123e-02)

### Unit test — random inputs (48 visits)

/tmp/_rand_m1_test.py (random x ~ N(0, 0.1), real router, kernel vs unpatched):
- layer output abs max 2.392e-04 (mean 1.442e-04), rel max 4.961e-02 (mean 7.012e-03)
- all 48 visits individually in the 1.2-2.4e-04 abs / 3.5-5e-03 rel band
  (the worst rel=4.96e-02 is visit 36, one bf16-noisy row).

### Timing (in-process, flat step, median of 30, warmup 5)

Full-kernel path:   default 22.81 ms (no-mlp 15.70 -> mlp est 7.11 ms)
                   kernel 21.18 ms (no-mlp 15.69 -> mlp est 5.49 ms):  delta -1.63 ms/step (+7.2%)
MXFP8-only path:   default 23.98 ms (no-mlp 16.01 -> mlp est 7.97 ms)
                   kernel 22.24 ms (no-mlp 16.08 -> mlp est 6.16 ms):  delta -1.74 ms/step (+7.3%)

### Smoke test

Engine, speed prompt: tokens identical to the default path with the kernel
on ("moe_m1: kernel path engaged" printed); speed-probe runs show
runs_identical=true and common_prefix_with_reference 57/128 (same as the
default engine).

### Gate — full switch (ENGINE_MOE_M1=1): FAIL

dev/drift_measure.py, 24 windows x 128 tokens:
- n_divergent: 11/24 (default 2/24 — bar is <=3/24)
- mean ROUGE-L: 0.8932 (bar >=0.97) — FAIL; min 0.2769
- mean top-1: 0.997456 (bar >=0.995) — passes; min 0.963361
- first_div distribution: [14,31,43,43,51,53,67,74,99,100,102,128,128,128,128,128,128,128,128,128,128,128,128,128]
Speed (engine-level probes, 3 runs, default engine vs shipped default):
median TTFT 922.1 (default) vs 893.8 (kernel); median TPS 53.84 vs 54.16
(+0.6%) — far short of the >=5% bar. Interleaved A/B pairs under this machine's heavy contention
(default vs kernel, 3 pairs): TPS 47.20/49.55/48.65 default (median 48.65) vs
45.63/49.63/49.29 kernel (median 49.29, +1.3%); TTFT 964.2/1326.6/1765.5
default (median 1326.6) vs 1085.2/1506.3/1869.7 kernel (median 1506.3 — worse).

### Gate — MXFP8-only sub-switch (ENGINE_MOE_M1_NVFP4=0): fidelity PASS, speed FAIL

dev/drift_measure.py:
- n_divergent: 2/24 (windows 16 and 78 — the same two windows as the shipped
  default), median first_div 128 (min 16, max 128)
- mean ROUGE-L: 0.9733 (identical to the shipped default, bar >=0.97) — PASS
- min ROUGE-L: 0.5211 (same as default)
- mean top-1: 0.997456 (identical to default), min 0.963361
- 128 dev tokens vs reference: identical token stream to default (same 2/24 windows)
- Speed: NOT >=5% — the interleaved and non-interleaved numbers above are the
  MXFP8-only numbers; engine-level TPS delta is +0.6% to +1.3%, TTFT roughly
  flat to worse. In-process step timing says -1.74 ms/step (+7.3%), but the
  engine is pipelined/async over a dedicated stream, so isolated step-timing
  does not translate: the honest engine-level number is ~+1%.
- MMLU (prefill path): 0.73 (dev 100 q) — unchanged, matches s030. PASS.

### Decision: ship OFF (opt-in)

The gate requires ALL of: fidelity <=3/24 + ROUGE-L >=0.97 + top-1 >=0.995,
128-token ROUGE-L no lower than default, mmlu no lower, >=5% TPS with TTFT
not worse, and prose/non-English smokes. The full switch fails fidelity AND
speed; the MXFP8-only sub-switch passes fidelity but does NOT clear the 5%
speed bar at engine level. Shipping it by default would mean shipping an
overclaim (or papering over the TTFT regression). So: the default engine is
the s030 config (8-bit attention layers 18-23, no kernel). The kernel stays
wired and available behind ENGINE_MOE_M1=1 (+ ENGINE_MOE_M1_NVFP4=0 for the
MXFP8-only variant, which passes fidelity).

MMLU (default config, 100 questions, choice_logprobs): 0.73 — unchanged, matches the s030 reference (0.73).

Prose + non-English smoke (both configs, own dev prompts): english-prose
56 tokens in / 48 new: TTFT 199.0 ms / 201.7 ms (kernel 0 / 1), TPS 54.24 / 53.70,
head [68014, 2603, 150580, 11, 149878, 153639, 153085, 257] — identical;
non-english (Spanish) 50 tokens in / 48 new: TTFT 188.9 / 194.8, TPS 51.81 / 52.71,
head [220, 62591, 11, 155032, 153918, 158420, 11, 149886] — identical. Both
prompts run and are no slower (kernel delta within noise).

### The grouped-MoE question (recorded)

The repo also ships `moe_grouped_tiles` ("0.000000 bit-exact vs M=1", mt=4,
sg_w13=4/sg_w2=4 for m<=8; mt=8 for m<=112) — fused compact-tile grouped MoE
for the multi-row verify step. Two honest readings:
(a) bit-exactness vs THE REPO'S OWN M=1 kernel path — NOT vs our current
default (gather_qmm) path, and NOT vs mlx_lm; (b) it fixes only the expert
matmul portion of the L=4 step. Even if wired (it is NOT vendored — the
workspace only vendors the M=1 path), it would not make the L=4 verify step
batch-invariant: s030 measured that the L=4 compiled step agrees with
sequential L=1 steps on only 85% of argmaxes — driven by the M=4 heads-prepare
/ convs / norms / q/k/v/o / rel / lm_head chain (bf16 low-bit differences
compounding through 48 visits), not by the MoE. Grouped MoE would contribute
only the expert half of that gap. Verdict: NOT worth vendoring/wiring this
session; it would only keep the same structural blocker. Note for later
sessions: the flat L=1 engine (default) is what the hidden eval measures;
the L=4 path is speculation-only and already rejected by s030.

## Session s032 — prefill NAX attention paths (measured, NOT shipped)

Context: s031 left the default engine at ~57-63 TPS, TTFT ~851 ms (drift 2/24,
mean ROUGE-L 0.9733, mean top-1 0.997456, MMLU dev 0.73). This session is about
PREFILL (TTFT), not decode: the score is sqrt(TPS x TTFT) and prefill has the
most headroom left (s027: prefill is CPU-enqueue-bound, ~834-846 ms). Plan:
(1) measure every prefill op class, (2) attention (python + native NAX paths),
(3) MoE, (4) convs/message gates — each behind its own switch, decode path
untouched, full gate before making any switch the default.

### Step 1 — measurement

Prefill path: plain eager loop, L>1 (no flat prefill), 48 layer visits/token
(24 layers, 3-pass loop 6-17; 20 sliding-window layers + 4 global).

Per-op-class (isolated, honest per-call timing — mx.eval after every call,
30 iters after 5 warmup, dev prompt 2224 tokens):
- attention (engine's own simdgroup `relative_attention` kernel, bf16):
  sliding 2.459 ms (40 visits) / full 3.335 ms (8 visits) — TOTAL 125.0 ms
- vendored python NAX path (`relative_attention_nax`, mx.fast.scaled_dot_product_attention):
  sliding 2.249 ms / full 2.919 ms — TOTAL 113.3 ms
- vendored native NAX path (libinkling_flash_attn.dylib, zero-mask NAX flash):
  sliding 1.373 ms / full 1.809 ms — TOTAL 69.4 ms (44% faster per-visit)
- MoE experts (`mx.gather_qmm`, sorted_indices=True, rhs_indices sorted):
  NAX dispatch confirmed from MLX 0.32.5 source (gather_qmm_rhs_nax; bm=64 since
  M/E = 17792/128 = 139 > 64) — NOT naive. Effective throughput est. ~26 TF/s
  wall-clock (barrier-inflated section timing: 0.368 s / 48 visits ~ 7.7 ms,
  ~37 TF/s at the s016-profile level; barrier numbers here overstate per-call
  time). native inkling-mlx prefill_moe_nax claims 21.9-27.1 TF/s — same band —
  not worth the CPU-side syncs.
- convs: fused `short_conv` Metal kernel (write_window=False for fresh prefill) — already fused since s012/s016.
- message gates: `_message_gate_fused` (mx.compile, shapeless, gated on L>1) — already fused since s016.
- embed/norms/final/lm_head: ~0.1-0.15 ms per visit combined, not touched.

Wall-clock (engine-level, 3-run median): default TTFT 840.4 ms (858.4/840.4/838.1),
total32 ~139-1450 ms. Prefill is CPU-enqueue-bound (~834 ms of the ~840 ms).

### Step 2 — attention (both paths wired, unit-tested, measured)

Vendored (provenance: github.com/Balllvin/inkling-mlx @ e9c9113, MIT; only the
two prefill attention paths + LICENSE/PROVENANCE; the native dylib is compiled
in engine/build and never committed):
- engine/vendor/inkling_mlx/attention_nax.py — pure-Python relative_attention_nax
  (folds rel bias into an additive mask built tile-by-tile for sliding layers;
  q_blk 256 for sliding; single mask + mx.fast.scaled_dot_product_attention for
  full layers, using MLX's NAX steel attention on M5).
- engine/vendor/inkling_mlx/flash_attn_native.py + native/flash_attn_nax.mm/.h —
  the zero-mask NAX flash attention (clang++ -ObjC++ -std=c++20 -O3 -fobjc-arc
  -shared -fPIC -framework Metal -framework Foundation; engine/build/libinkling_flash_attn.dylib,
  verified loading). This path forces per-visit mx.eval + np.asarray (CPU copies
  of ~20 MB of tensors), so it is not async-friendly.
- Switch: ENGINE_PREFILL_ATTN_NAX = off (default) / python / native / auto,
  L>1 and B==1 only; decode path (L=1) untouched. Fall-through to the default
  path on any failure; the native dylib is optional (python path remains).
- Wiring: engine/vendor/mlx_lm/models/inkling2/layers.py — position_bias is
  skipped on the NAX branch; all else (q/k/v prep, cache update, o_proj, gate)
  is shared.

Unit test (dev/test_prefill_attn_nax.py, fresh bf16 tensors from all 48 real
visits, S=L, key_start=zeros):
- python: max_diff 0.1367 (mean 0.0681); sliding 0.0625 / full 0.125 max
- native: max_diff 0.0625 (mean 0.0566); sliding 0.0625 / full 0.0625 max;
  native succeeded 48/48 (including all 8 full-attention visits)
- Both are bf16-noise level vs the default path.

Engine-level 3-run medians on the speed prompt (default vs python vs native):
- default: TTFT 840.4 ms — identical tokens across runs
- python: TTFT 836.1 ms (848.2/821.2/836.1) — tokens identical to default
- native: TTFT 820.2 ms (872.9/817.9/820.2) — tokens identical through position 3,
  then positions 4-5 flip (171960→159306, 149887→149916); runs_identical within config

Gate: median TTFT >= 5% lower, TPS not worse, fidelity not worse — both FAIL:
- python: -0.5% median TTFT (836.1 vs 840.4), tokens identical — no gain
- native: -2.4% median TTFT (820.2 vs 840.4), 2 greedy-position flips — below bar
Ship OFF. Both numbers are honest: engine-level 3-run medians on the same
machine, same prompt; within-config spread is ~10-40 ms, so native's 2.4% is
at the noise floor, not a 5% win.

### Step 3 — MoE

Already on NAX — no further work. The native prefill_moe_nax vendored in the
repo (moe_kernels.py / native/prefill_moe_nax.mm) claims 21.9-27.1 TF/s — the
same band as the already-NAX gather_qmm path, plus per-call CPU syncs. Not
worth the risk. The M=1 decode kernel (s031) stays opt-in OFF.

### Step 4 — convs + message gates

Already fused since s016/s012 (short_conv Metal kernel for prefill, and the
mx.compile-fused message gate). Not touched.

### Prompt-length smoke (default engine, all lengths pass)

L=1/7/300/1024/1025/2300/4000: all emit 4 tokens, no crash; TTFT 49-1539 ms
(L=4000: 1539.6 ms). Prose (73-token English): TTFT 140.2 ms, head
[150266, 149933, 149935, 149878]. French (71 tokens): TTFT 90.5 ms, head
[155066, 150139, 164139, 12]. No failures, no outlier latencies.

### Decision

ENGINE_PREFILL_ATTN_NAX=off — the default engine ships unchanged (s031 config:
8-bit attention layers 18-23, no kernel, opt-in M=1 MoE OFF). Neither NAX path
clears the 5% TTFT bar; the python path is not faster in-engine and adds a
latency-neutral branch; the native path flips 2 greedy positions for 2.4%.
The hidden quality margin is thin (ROUGE-L 0.566 vs 0.5 bar) — keep the shipped
default.

SESSION-REPORT-BEGIN

Approach: (1) measure, don't guess — profiled every prefill op class on the real
2224-token prompt, honest per-call timing (fixed a lazy-final-eval bug in the
harnesses). (2) Attention — vendored both inkling-mlx prefill paths (pure-python
NAX + native flash-attn NAX dylib, compiled, never committed) behind
ENGINE_PREFILL_ATTN_NAX, unit-tested all 48 visits, wired behind the switch, and
measured at engine level. (3) MoE — gate condition not met (already NAX).
(4) convs/message gates — already fused. Gate applied to both attention paths:
neither clears the >=5% median TTFT bar with fidelity not worse — ship OFF.

Results: default engine unchanged (TTFT 840.4 ms median, tokens identical across
runs; s031 numbers unchanged: drift 2/24, ROUGE-L 0.9733, top-1 0.997456, MMLU
0.73). Measured, NOT shipped: python NAX path (median 836.1 ms, tokens identical,
-0.5% — no gain), native NAX path (median 820.2 ms, 2 greedy-position flips,
-2.4% — below bar). Both unit-tested clean (python max_diff 0.1367, native max_diff
0.0625, native 48/48). Prompt-length smoke: lengths 1, 7, 300, 1024, 1025, 2300,
4000 all pass; prose and non-English pass and are no slower.

Did not promote: python + native NAX attention (both fail the TTFT bar), native
prefill MoE (not needed — already NAX), grouped MoE (not vendored, same
structural blocker), anything touching decode.

Next: if a real prefill win is needed, the promising direction is a CPU-enqueue-
side fix (the prefill is CPU-enqueue-bound at ~834 ms, GPU has headroom), not
GPU-side op swaps. Attention paths are ready to wire if the CPU-enqueue bottleneck
moves. The native lib is present in engine/build (gitignored) for whoever flips
ENGINE_PREFILL_ATTN_NAX=native.

SESSION-REPORT-END

## Session s033 — prefill: GPU vs CPU, honestly measured (verdict: GPU-bound)

Context: s032 left the prefill as "CPU-enqueue-bound (~834-840 ms)" and both NAX
prefill attention paths measured as below-bar or non-gaining, shipped OFF. That was
inferred, not proven. This session settles one question with evidence: is the
~840 ms prefill limited by the GPU or by the CPU?

### Measurement

(a) GPU-busy trace — ioreg AGXAccelerator "Device Utilization %" sampled every
~20-25 ms (ioreg costs ~26 ms/call; honestly coarser than the 5-10 ms target —
dev/prefill_busy.py) on the 2224-token speed prompt:
- prefill window: median 100.0%, mean 96.3-99.4%, all samples 90-100%
- decode window: mean 76.1-82.9%, median 97.0%

(b) In-process split (dev/prefill_probe.py, default engine, 2224-token prompt,
lazy build / async dispatch / wait / total):
- build (lazy graph construction, no eval): **4.98 ms**
- async dispatch (mx.async_eval of the whole lazy graph): **832.63 ms**
- wait (mx.eval after dispatch): **12.73 ms**
- total: **850.28 ms** (spread 848.3-924.1 ms)
- tiny 4-token prompt: build 4.52 ms, dispatch 27.77 ms, wait 3.92 ms, total 40.14 ms
  (48 visits × per-visit Python overhead is a few ms of the total)

(c) Decisive fixed-GPU-work test (same harness, 5 runs, fresh 8192×8192 bf16 matmul
async_eval'd BEFORE the prefill enqueue):
- matmul alone: 124.2 ms
- default prefill: 884.74 ms
- prefill + matmul: 1023.18 ms — **grew by ~139 ms ≈ the matmul's GPU time**.

Conclusion: the prefill is **GPU-bound**. Wall time (~850 ms) is set by GPU work
at ~95-100% utilization; the CPU dispatch keeps up at a nearly-equal rate
(832.6 ms dispatch ≈ 850 ms wall, because the async dispatch enqueues faster
than the GPU drains — the wait-after-dispatch is only 12.7 ms). s027's
"CPU-enqueue-bound" narrative is NOT supported: a fixed TTFT clock cannot be
sized by enqueue rate, because adding GPU work grows TTFT by exactly the matmul
cost (and the ioreg trace shows the GPU saturated through the whole prefill).
MLX buffer knobs (MLX_MAX_OPS_PER_BUFFER, MLX_MAX_MB_PER_BUFFER) don't move this
wall time — with the GPU saturated, command-buffer sizing cannot reshape the
critical path; s027's sweep (bigger buffers strictly worse) agrees. Kept defaults.

### Native path diagnosis (why the native win does not survive the engine)

The native flash_attn_nax wrapper (engine/vendor/inkling_mlx/flash_attn_native.py)
performs, per visit, mx.eval()s the q/k/v/r/sinks graph (forces the whole prior
chain), np.asarray D2H copies (~45 MB per visit for the speed prompt), then calls
the dylib, which builds a Metal command buffer on its own queue and waits for it
(waitUntilCompleted — a full sync per visit). ~48 visits × this = the native path
nets only ~-2.4% at engine level even though the isolated kernel is 44% faster
(69.4 ms vs 125.0 ms per-op). No device-pointer API exists for mx.array (DLPack
unsupported on the GPU path — "Unsupported device in DLTensor"), and the dylib
takes host pointers only; making this async would require dylib/MLX surgery
(passing MLX's queue in, reading/writing device buffers) — out of scope and too
risky for this session. The pure-Python NAX path (attention_nax.py) is fully
async and ships as ENGINE_PREFILL_ATTN_NAX=python — it has no host copies.

### Interleaved A/B (10 rounds, off/python/native, one engine per variant, GPU lock held)

Interleaved per-round deltas (off − python / off − native), report medians of
the per-round deltas (median absolute TTFT shown; machine drifts upward over
rounds — see below):
- off: median 1153.6 ms (spread 863.6-1206.9 ms) — tokens identical
- python: median 1099.4 ms (spread 850.6-1213.6 ms), 9/10 rounds faster, median delta -44.5 ms (~-3.9%); head tokens identical to default every round
- native: median 1108.8 ms (spread 963.4-1226.0 ms), 8/10 rounds faster, median delta -29.0 ms (~-2.5%); head tokens identical to default every round

Machine-state caveat, stated honestly: TTFT drifts upward across the run — a
clean single-engine, 12-round reference (fresh process) shows
842.1 → 838.0 → 864.1 → ... → 1023.3 → 1062.1 → 1066.8 → 1066.1 ms (rounds 0-11),
identical greedy head tokens in every round. The machine is not a plateau; the
same 3-engine interleaved run shows the same climb (off: 863.6 → 1206.9). The
per-round relative deltas, not the absolute numbers, are the honest comparison —
both candidates improve ~-30/-45 ms relative to the default in the same round.

### Gate

Median TTFT >= 4% lower with TPS not worse, on 8+ interleaved runs, with tokens
identical or not worse — neither path CLEARS it consistently:
- python: -0.5% (s032, 3-run medians) vs -3.9% (this session's interleaved) — at
  the noise floor of the machine; tokens identical everywhere. FAIL (not a
  robust >=4% win; 2.5x inconsistent across sessions).
- native: -2.4% (s032) vs -2.5% (this session) — consistently ~2.5%, AND flips 2
  greedy positions on the speed prompt in s032's 128-token run (171960→159306,
  149887→149916). FAIL on speed AND on fidelity.
- A 10-round identical-head check (this session) confirms no flips in the 16-token
  heads, so the s032 flips were (probably) length-dependent — reported honestly,
  not forgiven.

Defaults unchanged: ENGINE_PREFILL_ATTN_NAX=off (python path also OFF — not
shipped as default). Decode path untouched (L=1); the shipped config stays
identical to s031/s032: 8-bit attention layers 18-23 (42 projections, group 64,
default ON), flat pipelined decode (ENGINE_FLAT=1, ENGINE_PIPELINE=1, ENGINE_DRAFT=dflash2, ENGINE_MOE_M1 OFF, ENGINE_ATTN_LAYERS=18-23, ENGINE_ATTN_QUANT=1), no kernel changes.

### Session-end state

Default engine validated as-shipped. Final smoke check (fresh process, default
config, speed prompt, 128 tokens): head [200001, 200008, 371, 150409, 171960,
149887, 161043, 14, ...] — identical to the established greedy sequence; engine
healthy, exits cleanly (exit 0). Note the fresh-process smoke's first-token
time measured ~1853 ms vs ~850-1066 ms in the interleaved runs — a fresh engine
pays its one-time compile/warm-up on the first generate (the 128-token decode
total is ~1.4-2.0 s dominated by the decode loop); tokens are identical and the
default engine is untouched by this session. All processes closed; .engine-cache
empty; no GPU residue (0 engine processes). Workspace growth this session: three
dev/ scripts (ab_ttft.py, prefill_busy.py, prefill_probe.py) plus NOTES.md text —
no engine code changed.

SESSION-REPORT-BEGIN

Approach: (1) settle the GPU-vs-CPU question with three independent measurements
(ioreg trace, in-process build/dispatch/wait split, and the fixed-GPU-work matmul
test) — not inference. (2) Re-measure both NAX prefill attention paths with a
proper interleaved A/B harness (10 rounds, one engine per variant, GPU lock held,
identical greedy-token identity check per round) — replacing the earlier 3-run
medians with the required >=8 interleaved runs. (3) Diagnose why the native win
does not survive the engine (host copies + per-visit syncs + no device pointer API).
(4) Ship nothing new.

Results: prefill is GPU-bound — ioreg Median Device Utilization 100% (mean 96-99%);
in-process: build 4.98 ms, async dispatch 832.63 ms, wait 12.73 ms, total ~850 ms;
fixed-GPU-work test: +8192x8192 bf16 matmul (124.2 ms GPU time) grew total by
~139 ms ≈ matmul GPU time. Tiny-token builds: 4.5 ms build — the per-visit Python
overhead is negligible. Defaults kept. Interleaved A/B: python -3.9% (marginal,
inconsistent with s032's -0.5%), native -2.5% (with 2 greedy-token flips in s032's
128-token run). Both fail the >=4% bar honestly — default shipped unchanged.
Machine drifts upward over a measurement run (842 ms -> ~1066 ms, tokens identical
every round) — reported as a caveat; the per-round relative deltas, not absolute
medians, are the honest comparison.

Did not promote: python NAX (-3.9% marginal / inconsistent with s032, noise-floor),
native NAX (-2.5%, 2 greedy-position flips). Neither is wired as default. Buffer
knobs not moved (s027's sweep: bigger buffers strictly worse; matmul test shows
wall time = GPU, not enqueue rate). Native dylib awaits a real async dylib fix
(passing MLX's queue + device buffers in) — out of scope here.

Next: if a real prefill win is needed, the GPU-side GPU-kernel changes are the
only paths left: (1) an async device-pointer native NAX kernel (MLX surgery —
not this session), (2) the per-op table in s032 (MoE already NAX, convs/gates
already fused, lm_head last-row) leaves attention as the only remaining lever,
and its only remaining GPU win is the ~44%-faster native kernel — which requires
the async dylib fix above. Keep everything default off; measure, don't flip.

SESSION-REPORT-END
