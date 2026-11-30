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

## Session s018 — fused bf16 lm_head pass + fixed NVFP4 decode kernel (gated, off by default)

Starting point: s016, the shipped flat-compiled decode (engine/faststep.py + vendored mlx_lm
Inkling 2 branch). Session goals: measure the fused softcap+argmax kernel in the bf16 lm_head
pass, evaluate the (fixed) custom NVFP4 gather mat-vec kernel, and otherwise land any exact
savings. Quality rule used here: generated tokens must be identical to s016's on all dev prompts
for the full 128 tokens; a token-altering change is rejected unless it is a proven bug fix that
moves the output closer to the reference.

### Shipped
- engine/faststep.py: fused `lm_head_softcap` Metal kernel (engine/vendor/.../lm_head_kernel.py):
  bf16 flat-row matvec + fp32 accumulate + bf16 round + softcap tanh in one kernel; argmax in
  graph. Verified to fire inside the compiled step graph (1 call per step; probe_fused.py:
  "during build: 0", "after 1 step: 1"). Eager fallback if the import/env/dtype gate fails.
  Default ENGINE_FUSED_HEAD=1. **Measured: no significant gain** (head-ON vs head-OFF flat step
  20.8-21.0 vs 20.5-21.0/21.6-22.2 ms; speed probe 46.6-46.7 vs 47.55 TPS — all within run-to-run
  noise), but it is token-identical, so kept (matches the archive's shipped lineage).
- NVFP4 custom gather mat-vec kernel (nvfp4_kernel.py, fixed this session: E2M1 decode now pairs
  elements 0,2,4,6 via (w & 0x0F0F0F0F) and 1,3,5,7 via ((w >> 4) & 0x0F0F0F0F), and the result is
  scaled by 16384.0f — both s017 bugs): **REJECTED as the shipped default**. Unit checks pass
  (gate_up K=2304: 0.0 max abs diff vs mx.gather_qmm; down K=1152: 1 bf16 ulp), but in-engine the
  tokens flip at index 60 ([.. 149923, 6, 82, 149935 ..] vs s016's [.. 154621, 152203, 30, 166910 ..])
  on the 2224-token dev prompt. A K==2304 gate (gate_up-only) did not restore identity either, so
  the in-graph integration path must differ from the unit-test path. Default
  ENGINE_NVFP4_KERNEL=0 (opt-in). speed probe with the kernel ON: 961.7 ms / 46.48 TPS — no gain
  either, so there is no reason to ship it even as default. Stays in the tree for opt-in use only.
- moe.py: `_nvfp4_decode_path` gated by K==2304 (gate_up only) plus the pre-existing full guard;
  default OFF. Prefill path (L>1) untouched — still routes to mx.gather_qmm.

### Measured
- Speed probe (2224-token dev prompt, 128 greedy tokens):
  - shipped default (fused head ON, NVFP4 kernel OFF): TTFT 888.2 ms, 47.46 TPS, prefix 57/128,
    runs_identical=true. Prior runs: 899.0 / 46.7 and 944.9 / 46.56 — all within variance.
  - kernel ON (opt-in): 961.7 ms / 46.48 TPS — prefix 57/128 but the full token trajectory
    diverges at index 60 (see below), so it is not a valid ship.
- Identity checks (full 128-token token-id compare vs the s016 baseline on the dev prompt):
  shipped default = identical (128/128, incl. exact shipped default with zero env overrides);
  fused-head-only = identical; kernel-ON = 128/128 at index 60 onward diverges → rejected.
- ROUGE-L (dev prompt, next token 4-gram vs s016's reference output):
  baseline 0.5469 / fused-head-only 0.5469 (identical) / kernel-only 0.5625 (marginal +0.016,
  prefix still 57/128 — not a proven move closer to the reference, and tokens differ → still rejected).
- Section profile (skip-one-section method): full step 20.87-21.91 ms; attention ~2.7 ms,
  MLP ~5.4-6.4 ms (skip-one-section subtractions); argmax/softcap tail skip untrustworthy
  (dead-code elimination in the compiled graph).
- Flat step profile (steps.py): head-ON steady ~20.8-21.0 ms; head-OFF ~20.5-21.0 early,
  21.6-22.2 late; kernel-ON steady ~20.2-20.7 ms (~0.3-0.5 ms, rejected for token divergence).
- dev MMLU (100 questions, choice_logprobs): **0.73** — unchanged from s016/s017.

### Not done / why
- Router/depth-mixing fusions: s017 already measured these marginal; re-measured with the
  flat graph unchanged — skipped (no measured gain to act on).
- MLP "exact savings": the MLP's cost is gather_qmm on NVFP4 weights (up/gate/down, K=2304/1152),
  each ~1-2 ms/visit. Custom kernels are token-divergent (see above); down-proj path needs
  bit-exactness but the K=1152 kernel does not match gather_qmm to <1 ulp — no safe win found.
- Prompt-lookup decoding (s013): accepted too few drafts; re-verified marginal — skipped.
- TTFT: flat construction lands after the first token emit; the 2224-token dev prompt is ~888 ms
  wall-clock (Llama.cpp ~1.75 s). No further TTFT lever measured this session.

### Final shipped state
- engine/faststep.py: unchanged from s016 (fused lm_head pass ON, eager fallback).
- engine/vendor/mlx_lm/layers/moe.py: NVFP4 kernel gate added, default "0", K==2304-only (gate_up).
- engine/vendor/mlx_lm/models/inkling2/lm_head_kernel.py: fused bf16 lm_head+softcap kernel (new, kept).
- engine/vendor/mlx_lm/models/inkling2/nvfp4_kernel.py: fixed gather mat-vec (new, opt-in only).
- Quality: MMLU 0.73; ROUGE-L 0.5469; prefix 57/128; runs_identical=true. No prompt-specific
  caching, no quantised lm_head, no prompt-specific shortcuts anywhere.
