#!/Users/Shared/inkling2/py/bin/python3
"""Measure n-gram (prompt-lookup) speculative-decode acceptance + verify timing.

Runs the dev prompt through the greedy loop twice:
  A) plain (token-at-a-time) vanilla loop
  B) n-gram verify loop (same weights; identical tokens expected)
and reports draft lengths, accepted lengths, per-round wall time, and token identity.

Env knobs:
  NGRAM_K           max draft tokens per round (default 8)
  NGRAM_W           max match (n-gram) length (default 5)
  NGRAM_W_MIN       min match length tried (default 2)
  NGRAM_MODE        "multi" (try longest first) or "single" (try one length)
  NGRAM_SINGLE_W    match length to force in single mode (default 3)
  MAX_NEW           tokens to generate (default 128)
"""
import json, sys, os, time, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_vlm.speculative.cache_state import (
    start_speculative_cache,
    abort_speculative_round,
    commit_speculative_round,
)

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
MAX_NEW = int(os.environ.get("MAX_NEW", "128"))
K = int(os.environ.get("NGRAM_K", "8"))
MAX_W = int(os.environ.get("NGRAM_W", "5"))
MIN_W = int(os.environ.get("NGRAM_W_MIN", "2"))
MODE = os.environ.get("NGRAM_MODE", "multi")
SINGLE_W = int(os.environ.get("NGRAM_SINGLE_W", "3"))
EOS = 200006

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

tokens_arr = mx.array(prompt_tokens, dtype=mx.int32)[None]


def prefill(cache):
    t0 = time.perf_counter()
    logits = model(tokens_arr, cache=cache)
    mx.eval(logits)
    dt = time.perf_counter() - t0
    return int(mx.argmax(logits[0, -1]).item()), dt


def vanilla_step(cache, tok):
    cur = mx.array([tok], dtype=mx.int32)[None]
    logits = model(cur, cache=cache)
    mx.eval(logits)
    return int(mx.argmax(logits[0, -1]).item())


class NGramDraft:
    """Llama.cpp ngram-simple over the current history (prompt + printed tokens).

    The draft history EXCLUDES the pending token; the pattern is
    [last (w-1) history tokens] + [pending], searched backwards over the history.
    """

    def __init__(self, max_w, min_w, mode, single_w, k):
        self.max_w = max_w
        self.min_w = min_w
        self.mode = mode
        self.single_w = single_w
        self.k = k
        self.index = collections.defaultdict(list)

    def add(self, full, pos):
        """Index the token at full[pos]: register the (w-1)-gram ending at pos-1."""
        for w in range(self.min_w, self.max_w + 1):
            start = pos - (w - 1)
            if start < 1:   # llama.cpp searches j > 0
                continue
            key = tuple(full[start:pos])
            self.index[key].append(start)

    def build(self, full):
        n = len(full)
        for pos in range(self.min_w, n):
            self.add(full, pos)

    def draft(self, full, pending):
        """full = prompt + printed tokens, full[-1] == pending."""
        n = len(full)
        halt = n - 1   # history length (excluding pending)
        if halt < self.min_w + self.k + 1:
            return []
        widths = ([self.single_w] if self.mode == "single"
                  else range(min(self.max_w, halt - 1), self.min_w - 1, -1))
        for w in widths:
            if w > halt - 1 or w > self.max_w:
                continue
            last_end = n - 2   # history token just before pending (index)
            if last_end - (w - 1) < 0:
                continue
            key = tuple(full[last_end - (w - 1) + 1 : last_end + 1])
            # candidates: start positions of the (w-1)-gram ending at last_end
            for j in reversed(self.index.get(key, [])):
                if j >= n - w - 1:        # past (w-1)-gram must not overlap the current pattern
                    continue
                if j < 1:
                    continue
                if full[j + w - 1] != pending:
                    continue   # last pattern token must equal the pending token
                copy_max = min(self.k, halt - (j + w))
                if copy_max >= w:
                    return list(full[j + w : j + w + copy_max])
        return []


# ---------------- plain (reference) loop ----------------
cache_plain = model.make_cache()
bonus0, t_prefill = prefill(cache_plain)
plain_seq = []
next_p = bonus0
t_plain0 = time.perf_counter()
while len(plain_seq) < MAX_NEW:
    if next_p == EOS:
        break
    plain_seq.append(next_p)
    if len(plain_seq) >= MAX_NEW:
        break
    next_p = vanilla_step(cache_plain, next_p)

plain_elapsed = time.perf_counter() - t_plain0

# ---------------- n-gram verify loop ----------------
cache = model.make_cache()
bonus0, _ = prefill(cache)
index = NGramDraft(MAX_W, MIN_W, MODE, SINGLE_W, K)
full = list(prompt_tokens)
index.build(full)

seq = []
printed = []         # = seq (tokens printed so far)
full_printed = list(prompt_tokens)  # = full (history including pending)
pending = bonus0
emitted = 0
fallbacks = 0
rounds_info = []
t_decode0 = time.perf_counter()

# first pending = bonus0: append it to full and index it
full_printed.append(pending)
index.add(full_printed, len(full_printed) - 1)
full = full_printed
seq.append(pending)
printed.append(pending)
emitted = 1

while emitted < MAX_NEW:
    if pending == EOS:
        break
    draft = index.draft(full, pending)
    if not draft:
        fallbacks += 1
        cur = mx.array([pending], dtype=mx.int32)[None]
        t0 = time.perf_counter()
        logits = model(cur, cache=cache)
        mx.eval(logits)
        dt = time.perf_counter() - t0
        next_tok = int(mx.argmax(logits[0, -1]).item())
        rounds_info.append((0, 0, 0, dt, "fallback"))
        if os.environ.get("NGRAM_DEBUG"):
            print(f"  round emitted_total={emitted}: fallback  pending={pending} next={next_tok}", flush=True)
        full.append(next_tok)
        index.add(full, len(full) - 1)
        seq.append(next_tok)
        printed.append(next_tok)
        emitted += 1
        pending = next_tok
        if pending == EOS:
            break
        continue

    feed = [pending] + draft
    n_feed = len(feed)
    transaction = start_speculative_cache(cache, n_feed)
    t0 = time.perf_counter()
    try:
        feed_arr = mx.array(feed, dtype=mx.int32)[None]
        out = model(feed_arr, cache=cache)
        mx.eval(out)
        dt = time.perf_counter() - t0
        target = mx.argmax(out[0].astype(mx.float32), axis=-1).tolist()
        # greedy walk
        accepted = 0
        for j, d in enumerate(draft):
            if d == target[j]:
                accepted = j + 1
            else:
                break
        bonus_tok = target[accepted]
        new_tokens = list(draft[:accepted]) + [bonus_tok]
        remaining = MAX_NEW - emitted
        new_tokens = new_tokens[:remaining]
        i_eos = next((i for i, t in enumerate(new_tokens) if t == EOS), len(new_tokens))
        printed_new = new_tokens[:i_eos]
        retained_drafts = min(i_eos, accepted)
        commit_speculative_round(model, cache, transaction, retained_drafts, n_feed)
        transaction = None

        for tok in printed_new:
            seq.append(tok)
            printed.append(tok)
            full.append(tok)
            index.add(full, len(full) - 1)
            emitted += 1
            if emitted >= MAX_NEW:
                break
        rounds_info.append((accepted, len(draft), 1 + len(printed_new), dt, "verify"))
        if os.environ.get("NGRAM_DEBUG"):
            print(f"  round emitted_total={emitted}: draft={draft}", flush=True)
            print(f"    target={target}", flush=True)
            print(f"    accepted={accepted} new_tokens={new_tokens}", flush=True)
        pending = full[-1] if printed_new else pending
        if i_eos < len(new_tokens) or printed_new == []:
            break
        if pending == EOS:
            break
    except BaseException:
        if transaction is not None:
            abort_speculative_round(transaction)
        raise

decode_elapsed = time.perf_counter() - t_decode0
verify_seq = seq

print(f"\n=== plain (reference) loop ===")
print(f"tokens emitted: {len(plain_seq)}  decode time: {plain_elapsed*1000:.1f} ms -> {plain_elapsed/max(1,len(plain_seq))*1000:.2f} ms/token")

print(f"\n=== n-gram verify loop (K={K}, W={MAX_W}, min_w={MIN_W}, mode={MODE}, single_w={SINGLE_W}) ===")
print(f"prefill: {t_prefill*1000:.1f} ms")
print(f"tokens emitted: {len(verify_seq)}  decode time: {decode_elapsed*1000:.1f} ms -> {decode_elapsed/max(1,len(verify_seq))*1000:.2f} ms/token")
print(f"fallbacks (plain steps): {fallbacks}")
n_verify = sum(1 for r in rounds_info if r[4] == "verify")
total_draft = sum(r[1] for r in rounds_info if r[4] == "verify")
total_accepted = sum(r[0] for r in rounds_info if r[4] == "verify")
print(f"verify rounds: {n_verify}  total drafts: {total_draft}  total accepted: {total_accepted}")
if n_verify:
    avg_tokens = (total_accepted + n_verify) / n_verify
    print(f"avg draft length: {total_draft/n_verify:.2f}  avg accepted: {total_accepted/n_verify:.2f}  avg tokens/round: {avg_tokens:.2f}")

for dt, n_dr, n_em, ms, kind in rounds_info[:60]:
    print(f"  {ms*1000:7.1f} ms  drafts={n_dr}  accepted-printed={n_em}  {kind}")

print(f"\n=== identity check ===")
print(f"plain seq len: {len(plain_seq)}")
print(f"ngram seq len: {len(verify_seq)}")
print(f"first 32 plain: {plain_seq[:32]}")
print(f"first 32 ngram: {verify_seq[:32]}")
match = verify_seq == plain_seq[: len(verify_seq)] and len(verify_seq) == len(plain_seq)
print(f"EXACT MATCH with plain loop: {match}")
if not match:
    for i, (a, b) in enumerate(zip(plain_seq, verify_seq)):
        if a != b:
            print(f"  first divergence at index {i}: plain={a} ngram={b}")
            print(f"  plain around: {plain_seq[max(0,i-8):i+8]}")
            print(f"  ngram around: {verify_seq[max(0,i-8):i+8]}")
            break
