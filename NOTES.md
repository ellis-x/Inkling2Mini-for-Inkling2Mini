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


## Session s021 — budget + decode-step gap

Start: s020's flat compiled decode (TTFT 833-904 ms, TPS 46.8-49.2, prefix 57/128, runs_identical=true).
This session: decode-step budget + attack the biggest gap between measured step (~20.1 ms) and the byte floor.

### (a) Per-step byte floor (dev/budget.py, real weights, ~2.3K-token context)
| component | bytes | notes |
|---|---|---|
| attention projections | 2.59 GB | 53.78 MB/sliding visit x40 (q17.16+k4.72+v4.72+r1.77+gate14.16+sink0.11+o14.16) + 54.7 MB/global x8 (+0.29 MB dyn-conv) |
| MoE experts (routed, 8/visit) | 1.84 GB | NVFP4 35.83 MB/visit x44 (37 sliding + 7 global) + MXFP8 65.69 MB/visit x4 (3 sliding + 1 global) |
| routers | 0.057 GB | 1.18 MB (fp32) x48 |
| KV cache reads | 0.25 GB | sliding 4.19 MB x40 (1024-slot ring x 8 kv_heads x 128 dim x 2 x 2B) + global 9.70 MB x8 (~2368 slots) |
| lm_head (unpadded slice) | 0.93 GB | 926.32 MB full = 201024 x 2304 x 2B; slice to 200058 = 921.87 MB |
| TOTAL | 5.66 GB | |
| **floor at 537 GB/s effective** | **~10.5 ms/step** | (537 measured: 2GiB copy, read+write); at 500 -> 11.3 ms; at 600 -> 9.4 ms |

The 3x-looped layers 6-17 (12 physical layers x3 = 36 of the 48 visits) re-read
their attention+MoE+KV weights each pass — that is the model's design, not compressible.

Measured steady-state step: ~20.1 ms (untraced, dev/profile_step.py, 5 steps). Gap ≈ 9.6 ms (~1.9x the floor).

### (b) Where the time goes (reconciled)
Metal GPU trace is unavailable (mx.metal.start_capture -> "Capture layer is not
inserted"; xctrace requires Xcode; no CommandLineTools Metal trace).
Section-skip deltas (graph-alive, s020-style, rough lower bounds, not an exact attribution):
mlp ~5.65 ms, attention ~2.0 ms, router ~2.1 ms, norms ~0.3 ms, convs ~0 ms.
lm_head/argmax skip deltas are BOGUS (fake constant collapses the graph — do NOT trust).
~11 ms remains unattributed: block-state/depth attention, message gates (36 looped
visits x 4 gates), residuals, rope/clips, buffer plumbing, lm_head, argmax, embed.
These are rough lower bounds; the graph-alive fakes corrupt the plumbing.

### Engineering attempt (this session) — results
(1) argmax before tanh softcap (tanh strictly monotonic -> same token; raw bf16 logits for argmax, skip fp32 cast + tanh): implemented behind ENGINE_RAW_ARGMAX=1 (default 0). Token-identical 128/128 (A/B). Measured: 48.6 TPS vs 48.9 TPS default (noise) — NO benefit. Reverted; switch NOT kept.
(2) Fused helpers at L=1 (_combine_experts, _message_gate_fused unconditionally at L=1): bit-identical 128/128 (A/B). Measured: 20.60 ms/step vs 20.09 ms baseline (noise) — NO benefit (outer mx.compile was already fusing). Reverted to s020 L>1-gated baseline; NOT promoted.
(3) MoE at one row — vendored mlx_vlm masked-qmv / grouped-expert path (grouped_expert_projections, _masked_qmv, _paired_mxfp8_qmv): does NOT support L=1 (requires 2<=x.shape[1]<=8; supports_masked_qmv inputs%512==0, but our MoE K=2304 -> 256, K=1152 -> 128). Not applicable; left off.
(4) Global flat path mask (distance >= 0): kept — needs the mask for padding slots; trimming the global buffer would change state semantics.

No lever cleared the "faster AND identical-or-better-checked" bar, so the default path is
unchanged from s020 (verified green: TTFT ~832-854 ms, TPS ~48.8-49.1, prefix 57/128,
runs_identical=true, 128/128 tokens identical to the s020 baseline).

### Notes for the next session
- The ~2x gap to floor is kernel-launch overhead + memory-system inefficiency in a
  48-visit single graph; no metal trace available to localise it precisely.
- The x8 routed-expert read (35.83 MB NVFP4 / 65.69 MB MXFP8 per visit) is the largest
  opaque chunk and is on the native mlx_lm gather_qmm path; mlx_vlm one-row kernels do
  not support L=1. Adapting them is the only real MoE win left but needs a custom kernel
  + full quality checks — not worth this session.
- Quantisation of the MXFP8 experts in layers 20-23 (~1.5% TPS) and attention
  projections (~12% TPS but risky for the thin ROUGE-L margin) were NOT run this session
  (s020 assessed; thin margin; attention too risky).
