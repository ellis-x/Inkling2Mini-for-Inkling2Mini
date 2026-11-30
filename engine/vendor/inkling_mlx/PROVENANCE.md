# Vendored provenance

Source: github.com/Balllvin/inkling-mlx (MIT licensed, see LICENSE in this
directory). Commit e9c9113bb6478047a703ea5ca6f75523a3fee5ed (2026-11-25,
"feat: load and merge PEFT LoRA adapters (BS-0.5-Mini) at startup").

Vendored for the s031 engine work: ONLY the M=1 MoE kernels and their
dispatcher (`moe_kernels.py`), trimmed to the M=1 expert path
(`moe_m1_experts` + the NVFP4/MXFP8 w13/w2 sources + the decoder header +
`_mk`/`_get_caps`). Nothing else from the repository is vendored: no
prompts, no benchmark/test data, no grouped/bucket/prefill/native code, no
engine/application code. The M=1 kernels use paper-style pure Python +
`mx.fast.metal_kernel` source strings (no dylib), which is the reason the
whole engine remains offline/vendor-only.
