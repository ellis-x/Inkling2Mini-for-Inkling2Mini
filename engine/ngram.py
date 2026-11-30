#!/Users/Shared/inkling2/py/bin/python
"""N-gram (prompt-lookup) speculative decoding over the vanilla model path.

Opt-in via ENGINE_NGRAM=1. The engine's default decode path remains the flat
compiled graph (engine/compiled_decode.py), which is faster than this path on
the dev workload and byte-identical to plain greedy decoding.

This module is deliberately conservative: it reads only the current request's
history (prompt + tokens printed so far), never cross-request state, and

  * proposes a draft of k tokens by llama.cpp ngram-simple-style matching against
    that history,
  * verifies the whole draft in ONE multi-token forward pass,
  * keeps the longest greedy-consistent prefix plus one token,
  * falls back to plain vanilla decode once the rolling acceptance shows the
    drafts are not paying for the extra pass.

Prefill is shared with the flat path (`_last_row_logits`), so TTFT is
unaffected. Output identity with the vanilla one-token path is NOT guaranteed:
the multi-token verify pass runs different attention kernels (bf16 batch-vs-single
rounding), so a diverged token can appear somewhere deep in the sequence. This
is documented in NOTES.md; the flat path remains the default for that reason.
"""
import json
import sys
import collections

import mlx.core as mx

from mlx_vlm.speculative.cache_state import (
    start_speculative_cache,
    abort_speculative_round,
    commit_speculative_round,
)


def _last_row_logits(model, tokens, cache):
    h = model.model.language_model(tokens, cache=cache)
    h_last = h[:, -1:, :]
    logits = model.lm_head(h_last)
    text = model.args.text
    softcap = text.final_logit_softcapping
    logits = logits.astype(mx.float32)
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : text.unpadded_vocab_size]


class NGramDraft:
    """llama.cpp ngram-simple draft search over the current history.

    `full` = prompt + printed tokens, `full[-1] == pending`. The pattern is
    (last (w-1) history tokens) + (pending); the search walks the history
    backwards and returns the tokens following the match.
    """

    def __init__(self, max_w, min_w, mode, single_w, k):
        self.max_w = max_w
        self.min_w = min_w
        self.mode = mode
        self.single_w = single_w
        self.k = k
        self.index = collections.defaultdict(list)

    def add(self, full, pos):
        for w in range(self.min_w, self.max_w + 1):
            start = pos - (w - 1)
            if start < 1:
                continue
            key = tuple(full[start:pos])
            self.index[key].append(start)

    def build(self, full):
        n = len(full)
        for pos in range(self.min_w, n):
            self.add(full, pos)

    def draft(self, full, pending):
        n = len(full)
        halt = n - 1  # history length, excluding the pending token
        if halt < self.min_w + self.k + 1:
            return []
        widths = (
            [self.single_w]
            if self.mode == "single"
            else range(min(self.max_w, halt - 1), self.min_w - 1, -1)
        )
        for w in widths:
            if w > halt - 1 or w > self.max_w:
                continue
            last_end = n - 2  # history token just before pending (index)
            if last_end - (w - 1) < 0:
                continue
            key = tuple(full[last_end - (w - 1) + 1: last_end + 1])
            # candidates: start positions of the (w-1)-gram ending at last_end
            for j in reversed(self.index.get(key, [])):
                if j >= n - w - 1:  # match must end before the current pattern
                    continue
                if j < 1:
                    continue
                if full[j + w - 1] != pending:
                    continue  # last pattern token must equal the pending token
                copy_max = min(self.k, halt - (j + w))
                if copy_max >= w:
                    return list(full[j + w: j + w + copy_max])
        return []


def _plain_step(model, cache, pending):
    cur = mx.array([pending], dtype=mx.int32)[None]
    logits = model(cur, cache=cache)
    mx.eval(logits)
    return int(mx.argmax(logits[0, -1]).item())


def run_ngram_generate(
    model,
    prompt,
    max_new_tokens,
    eos,
    *,
    k=8,
    max_w=5,
    min_w=2,
    mode="multi",
    single_w=3,
    adaptive=True,
    disable_after_rounds=6,
    min_yield=1.6,
    verbose=False,
):
    """Run one request through the n-gram verify loop.

    Prints one JSON line per token (never eos) and a final {"done": true} line.
    """
    cache = model.make_cache()
    tokens = mx.array(prompt, dtype=mx.int32)[None]
    logits = _last_row_logits(model, tokens, cache)
    mx.eval(logits)
    pending = int(mx.argmax(logits[0, -1]).item())

    # History = prompt + pending (the first printed token, not yet in the cache).
    full = list(prompt)
    index = NGramDraft(max_w, min_w, mode, single_w, k)
    index.build(full)
    full.append(pending)
    index.add(full, len(full) - 1)

    emitted = 0
    verify_rounds = 0
    verify_tokens = 0
    ngram_ok = True
    printed_any = False

    def print_tok(tok):
        print(json.dumps({"t": tok}), flush=True)

    if pending != eos:
        print_tok(pending)
        emitted = 1
        printed_any = True

    try:
        while emitted < max_new_tokens:
            if pending == eos:
                break

            draft = index.draft(full, pending) if ngram_ok else []

            if not draft:
                # No usable draft: plain vanilla decode.
                next_tok = _plain_step(model, cache, pending)
                full.append(next_tok)
                index.add(full, len(full) - 1)
                if next_tok != eos:
                    if emitted < max_new_tokens:
                        print_tok(next_tok)
                        emitted += 1
                if next_tok == eos:
                    break
                pending = next_tok
                continue

            feed = [pending] + draft
            n_feed = len(feed)
            transaction = start_speculative_cache(cache, n_feed)
            try:
                feed_arr = mx.array(feed, dtype=mx.int32)[None]
                out = model(feed_arr, cache=cache)
                mx.eval(out)
                target = mx.argmax(out[0].astype(mx.float32), axis=-1).tolist()

                # Greedy walk: keep the longest prefix of the draft that
                # matches the target's argmax, plus one bonus token.
                accepted = 0
                for j, d in enumerate(draft):
                    if d == target[j]:
                        accepted = j + 1
                    else:
                        break
                bonus_tok = target[accepted]
                new_tokens = list(draft[:accepted]) + [bonus_tok]
                remaining = max_new_tokens - emitted
                new_tokens = new_tokens[:remaining]
                i_eos = next(
                    (i for i, t in enumerate(new_tokens) if t == eos), len(new_tokens)
                )
                printed_new = new_tokens[:i_eos]
                retained_drafts = min(i_eos, accepted)
                commit_speculative_round(
                    model, cache, transaction, retained_drafts, n_feed
                )
                transaction = None

                for tok in printed_new:
                    print_tok(tok)
                    full.append(tok)
                    index.add(full, len(full) - 1)
                    emitted += 1
                    if emitted >= max_new_tokens:
                        break

                verify_rounds += 1
                verify_tokens += len(printed_new)

                pending = full[-1] if printed_new else pending
                if verbose:
                    print(
                        f"ngram: accepted={accepted}/{len(draft)} "
                        f"printed={len(printed_new)} pending={pending}",
                        file=sys.stderr, flush=True,
                    )

                # Adaptive fallback: stop proposing drafts once the rolling
                # yield per verify round is not worth the extra pass.
                if adaptive and verify_rounds >= disable_after_rounds:
                    avg = verify_tokens / verify_rounds
                    if avg < min_yield:
                        ngram_ok = False

                if i_eos < len(new_tokens) or printed_new == []:
                    break
                if pending == eos:
                    break

            except BaseException as exc:
                if transaction is not None:
                    abort_speculative_round(transaction)
                if verbose:
                    print(f"ngram verify aborted: {exc}", file=sys.stderr, flush=True)
                transaction = None
                # Robust fallback: plain vanilla decode for this round.
                try:
                    next_tok = _plain_step(model, cache, pending)
                    full.append(next_tok)
                    index.add(full, len(full) - 1)
                    if next_tok != eos and emitted < max_new_tokens:
                        print_tok(next_tok)
                        emitted += 1
                    if next_tok == eos:
                        break
                    pending = next_tok
                except Exception:
                    raise
                continue

    except BaseException:
        # Re-raise only when nothing was printed yet (prefill failure), so the
        # caller can fall back to the vanilla plain path. Otherwise terminate
        # best-effort with done.
        if not printed_any:
            raise

    print(json.dumps({"done": True}), flush=True)
