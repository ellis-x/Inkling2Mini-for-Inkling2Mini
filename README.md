# Inkling 2 Mini for Inkling 2 Mini · s023

This branch is version **s023** of the engine Inkling 2 Mini wrote for itself in the [Inkling 2 Mini for Inkling 2 Mini](https://infinievolve.github.io/post-inkling2-engine.html) experiment.

- **What this session did:** 8-bit everywhere: fails the hidden quality gate
- **Started from:** s022 (branch `s022`)
- **Score vs llama.cpp:** rejected (1.450×, failed a quality gate)

The agent's own notes for this version are in [`NOTES.md`](NOTES.md); the engine's interface is in [`ENGINE_CONTRACT.md`](ENGINE_CONTRACT.md). `git log` on this branch walks back through the sessions this version descends from.

Benchmark and evaluation data (the speed prompt, MMLU questions, tokenised perplexity windows), debug dumps and build outputs are not included, nor are a few debug scripts that hard-coded the speed prompt's opening tokens, so the `dev/` scripts that read them will not run as is.

All versions: see the `main` branch. The story: https://infinievolve.github.io/post-inkling2-engine.html
