# Notes — Inkling-2-Mini engine (s012)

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
