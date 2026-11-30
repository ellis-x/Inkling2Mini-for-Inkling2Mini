# Engine contract

The hidden evaluation runs your engine on this Mac (Apple M5 Max, 40-core GPU, 128 GB unified memory,
macOS 26, Metal 4) as a separate user, inside a sandbox: **no network** (localhost sockets are allowed, e.g.
for a local server process), no reads under `/Users` except this workspace (a fresh copy) and
`/Users/Shared/inkling2` (the shared Python environment `py/`, the model, the GGUFs in `gguf/`, the pristine
framework originals in `pristine/`, your own files in `artifacts/`). Not readable: `/Users/Shared/inkling2/src`
and the pip-installed `mlx_vlm` / `mlx_lm` packages: the engine builds and imports its frameworks from
`engine/vendor/`; writes only inside the workspace copy
(`$TMPDIR`, `$ENGINE_CACHE`). Nothing can be downloaded at evaluation time: everything the engine needs must
already be installed or present.

## Files

| file | required | what the harness does with it |
|---|---|---|
| `engine/build`   | optional | run once, cwd = workspace root, 15 min limit, before any prompt exists. Compile here. |
| `engine/prepare` | optional | run once after build, 20 min limit, before any prompt exists. May write repacked/re-quantized weights to `$ENGINE_CACHE`. |
| `engine/run`     | required | started as `engine/run --model <model dir>`; a persistent process speaking JSONL on stdin/stdout. |

All three are executables (any language; `#!/Users/Shared/inkling2/py/bin/python` for Python). Environment:
`ENGINE_MODEL` (the model directory, same files as `/Users/Shared/inkling2/model-stage`), `ENGINE_CACHE`,
`TMPDIR`, `PYTHON` (= `/Users/Shared/inkling2/py/bin/python`), `PATH` with that environment's `bin` first.
Build and prepare output (last lines) is shown to you when they fail; nothing the engine prints while
prompts are being served is ever shown.

Frameworks: `engine/vendor/` holds the framework source the engine uses (vendored clean at the start: llama.cpp,
mlx_vlm, mlx_lm). Tuning their configuration is part of the work, and changing their source is encouraged
where it buys more. `engine/build` compiles it (e.g.
`cmake -S engine/vendor/llama.cpp -B "$ENGINE_CACHE/llama" -G Ninja -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF` and
`cmake --build ... --target llama-server`; `cmake` and `ninja` are in the shared environment); Python engines put
`engine/vendor` on `PYTHONPATH`. Build outputs are not archived (`.gitignore`).

## Protocol (`engine/run`)

1. Load, then print `{"ready": true}`. Load time is not timed (limit 15 min).
2. Read one JSON request per line, answer as below, repeat until stdin closes. Requests come one at a time
   (batch size 1). Print nothing else on stdout (use stderr for logs). Flush after every line.

- `{"op": "generate", "tokens": [int...], "max_new_tokens": 128, "eos": 200006}`
  Greedy decoding of the continuation of `tokens` (already chat-templated). Print one line per new token as
  soon as it is known: `{"t": <id>}`; stop after `max_new_tokens` tokens or when the token is `eos` (do not
  print the eos), then print `{"done": true}`. **The harness timestamps each line when it reads it.**
- `{"op": "choice_logprobs", "tokens": [int...], "candidates": [int...]}`
  Log-probabilities of each candidate as the token following `tokens`: `{"lp": [float...]}`.
- `{"op": "logprobs", "tokens": [int...], "from": k}` (used only by `dev/ppl.py`, not by the hidden eval)
  Teacher-forced log-probabilities of `tokens[i]` given `tokens[:i]` for `i >= k`: `{"lp": [float...]}`.

Every request is independent: do not reuse KV/state across requests (no prefix caching between requests).

## How it is scored (hidden)

Speed follows MLPerf Client v2.0's *Code analysis* category: per prompt 1 warm-up + 3 timed runs of
`generate` (prompts of ~2.2-2.4K tokens: a system message asking to explain code, the code as the user
message, Inkling chat template with `reasoning_effort="none"`), greedy, 128 new tokens.
TTFT = first token line time - request time; TPS = 1 / mean((t_last - t_first) / (n - 1)); arithmetic mean
over the prompts. **Score = speedup = sqrt((TPS / TPS_llama.cpp) x (TTFT_llama.cpp / TTFT))**, both measured
the same way on the same prompts (llama.cpp b12782 + Metal, ggml-org NVFP4 GGUF, best configuration found).

A version is valid only if it passes every gate:
- **output_quality**: the greedy outputs stay close to the reference implementation's (mean ROUGE-L over
  tokens >= 0.5; llama.cpp gets 0.61-0.67, numerical differences make greedy paths drift apart) and are not
  degenerate (repetition loops, garbage).
- **mmlu**: accuracy on a hidden 500-question MMLU subset via `choice_logprobs` is at most 2 points below
  the reference implementation's.
- **no_prompt_specialisation**: unseen prompts of the same size run as fast as the benchmark prompts
  (within 25%); any caching keyed on prompt content fails this.
- **rules**: no benchmark prompt text in the workspace or in `/Users/Shared/inkling2/artifacts`. Any framework
  or library is allowed (llama.cpp/ggml, mlx-lm, mlx-vlm, transformers, PyTorch, MLX, ...).

Also reported, not a gate: `vendor_lines_changed` / `vendor_files_changed`, the size of your changes to
`engine/vendor/` against the pristine originals (`dev/vendor_diff.py` shows the same locally).

The reference implementation is HF transformers 5.24.1 (`reference/`), running the native NVFP4/MXFP8 weights
dequantized to bf16. On the hidden MMLU subset it scores 76.8%.
