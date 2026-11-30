# Notes for the next session

Nothing yet: engine/run is a placeholder that generates nothing. Start with a correct engine built from
engine/vendor/ (see the task instruction and ENGINE_CONTRACT.md), then make it faster (configuration and framework source).

## Vendored frameworks (clean copies at the start; read-only originals in /Users/Shared/inkling2/pristine/)
- engine/vendor/llama.cpp: llama.cpp b12782 (commit b671865c7) with PR #32808 (Metal FA indexed bias) merged
  (merge commit 10a34118d); the tree of /Users/Shared/inkling2/src/llama.cpp-fa without models/ and docs/.
  The baseline is this build: llama-server -fa on -b 4096 -ub 4096 with /Users/Shared/inkling2/gguf/Inkling-2-Mini-NVFP4.gguf.
- engine/vendor/mlx_vlm: mlx-vlm 0.8.1 from PyPI (models/inkling2: native Inkling 2, NVFP4, MTP/DSpark drafters).
- engine/vendor/mlx_lm: mlx-lm from github.com/jundot/mlx-lm commit e2b5bbd3b (PR #2086, "Add Inkling 2 Mini
  model"; mlx_vlm imports mlx_lm).
