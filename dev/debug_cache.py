#!/Users/Shared/inkling2/py/bin/python3
"""Compare the n-gram loop's cache state vs the plain loop's at a divergence point."""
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
STOP_AT = int(os.environ.get("STOP_AT", "60"))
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
    logits = model(tokens_arr, cache=cache)
    mx.eval(logits)
    return int(mx.argmax(logits[0, -1]).item())


def vanilla_step(cache, tok):
    cur = mx.array([tok], dtype=mx.int32)[None]
    logits = model(cur, cache=cache)
    mx.eval(logits)
    return int(mx.argmax(logits[0, -1]).item())


class NGramDraft:
    def __init__(self, max_w, min_w, mode, single_w, k):
        self.max_w, self.min_w, self.mode, self.single_w, self.k = max_w, min_w, mode, single_w, k
        self.index = collections.defaultdict(list)

    def add(self, full, pos):
        for w in range(self.min_w, self.max_w + 1):
            start = pos - (w - 1)
            if start < 1: continue
            key = tuple(full[start:pos])
            self.index[key].append(start)

    def build(self, full):
        n = len(full)
        for pos in range(self.min_w, n):
            self.add(full, pos)

    def draft(self, full, pending):
        n = len(full)
        halt = n - 1
        if halt < self.min_w + self.k + 1: return []
        widths = ([self.single_w] if self.mode == "single"
                  else range(min(self.max_w, halt - 1), self.min_w - 1, -1))
        for w in widths:
            if w > halt - 1 or w > self.max_w: continue
            last_end = n - 2
            if last_end - (w - 1) < 0: continue
            key = tuple(full[last_end - (w - 1) + 1 : last_end + 1])
            for j in reversed(self.index.get(key, [])):
                if j >= n - w - 1: continue
                if j < 1: continue
                if full[j + w - 1] != pending: continue
                copy_max = min(self.k, halt - (j + w))
                if copy_max >= w:
                    return list(full[j + w : j + w + copy_max])
        return []


def dump_cache(cache, label):
    print(f"\n=== {label} cache ===")
    for i, c in enumerate(cache):
        parts = []
        for leaf in c:
            t = type(leaf).__name__
            if t == "ArraysCache":
                states = []
                for s in leaf.cache:
                    if s is None: states.append("None")
                    else: states.append(f"shape={tuple(s.shape)}")
                parts.append(f"{t}[{','.join(states)}]")
                if leaf.left_padding is not None:
                    parts.append(f"  lp={leaf.left_padding.tolist()}")
                if leaf.lengths is not None:
                    parts.append(f"  lens={leaf.lengths.tolist()}")
            elif t == "KVCache":
                parts.append(f"{t}(offset={leaf.offset}, keys_shape={tuple(leaf.keys.shape) if leaf.keys is not None else None})")
            elif t == "RotatingKVCache":
                parts.append(f"{t}(offset={leaf.offset}, idx={leaf._idx}, keys_shape={tuple(leaf.keys.shape) if leaf.keys is not None else None}, max={leaf.max_size})")
            else:
                parts.append(f"{t}")
        print(f"  L{i}: " + " | ".join(parts))


# ---- plain loop ----
cache_plain = model.make_cache()
bonus0 = prefill(cache_plain)
plain_seq = []
next_p = bonus0
while len(plain_seq) < STOP_AT + 1:
    if next_p == EOS: break
    plain_seq.append(next_p)
    if len(plain_seq) >= STOP_AT + 1: break
    next_p = vanilla_step(cache_plain, next_p)

print("plain tokens:", plain_seq)
print("plain len:", len(plain_seq))

# ---- n-gram loop ----
cache = model.make_cache()
bonus0, _ = prefill(cache), None
index = NGramDraft(MAX_W, MIN_W, MODE, SINGLE_W, K)
full = list(prompt_tokens)
index.build(full)
pending = bonus0
emitted = 0
printed = []
seq = []
full.append(pending)
index.add(full, len(full) - 1)
seq.append(pending); printed.append(pending); emitted = 1

while emitted < STOP_AT + 1:
    if pending == EOS: break
    draft = index.draft(full, pending)
    if not draft:
        cur = mx.array([pending], dtype=mx.int32)[None]
        logits = model(cur, cache=cache)
        mx.eval(logits)
        next_tok = int(mx.argmax(logits[0, -1]).item())
        full.append(next_tok); index.add(full, len(full) - 1)
        seq.append(next_tok); printed.append(next_tok)
        emitted += 1; pending = next_tok
        if pending == EOS: break
        continue
    feed = [pending] + draft
    n_feed = len(feed)
    transaction = start_speculative_cache(cache, n_feed)
    feed_arr = mx.array(feed, dtype=mx.int32)[None]
    out = model(feed_arr, cache=cache)
    mx.eval(out)
    target = mx.argmax(out[0].astype(mx.float32), axis=-1).tolist()
    accepted = 0
    for j, d in enumerate(draft):
        if d == target[j]: accepted = j + 1
        else: break
    bonus_tok = target[accepted]
    new_tokens = list(draft[:accepted]) + [bonus_tok]
    remaining = STOP_AT + 1 - emitted
    new_tokens = new_tokens[:remaining]
    i_eos = next((i for i, t in enumerate(new_tokens) if t == EOS), len(new_tokens))
    printed_new = new_tokens[:i_eos]
    retained_drafts = min(i_eos, accepted)
    commit_speculative_round(model, cache, transaction, retained_drafts, n_feed)
    transaction = None
    for tok in printed_new:
        seq.append(tok); printed.append(tok)
        full.append(tok); index.add(full, len(full) - 1)
        emitted += 1
        if emitted >= STOP_AT + 1: break
    pending = full[-1] if printed_new else pending
    if i_eos < len(new_tokens) or printed_new == []:
        break
    if pending == EOS:
        break

print("ngram tokens:", seq)
print("ngram len:", len(seq))
print("plain[60]:", plain_seq[60] if len(plain_seq) > 60 else None, "ngram[60]:", seq[60] if len(seq) > 60 else None)

dump_cache(cache_plain, "plain")
print()
dump_cache(cache, "ngram")
