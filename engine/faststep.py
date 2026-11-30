"""Flat compiled decode step for the vendored mlx_lm Inkling-2-Mini model.

One B=1 decode step, traced once into a single compiled graph, with KV/conv
state held in pre-allocated fixed-size buffers and the write cursor held as a
dynamic 1-element int32 array (so the graph can be traced ahead of time and
re-executed per token). The model's own TextModel code is reused verbatim:
only the cache objects are swapped for flat-backed shims that implement the
same in-place semantics as mlx_lm's RotatingKVCache / KVCache / ArraysCache.

Two shim kinds are used, mirroring the two vanilla cache types:
  * sliding layers (RotatingKVCache): fixed circular buffer over
    max_size=window slots. Extract keeps the most recent window tokens
    front-loaded at slots 0..used-1 with the write cursor at the ring
    boundary, matching mlx_lm's post-trim state: slot 0 holds the oldest
    token and the next write goes to the next empty slot (wrapping to 0
    once the buffer is full).
  * global layers (KVCache): fixed front-loaded buffer over
    capacity=prompt+generation tokens, so no trim ever fires.

Both shims subclass RotatingKVCache so the model's key-position formula
`position[i] = (i - cursor) % num_keys + (end - num_keys)` applies, where
`end` is the post-step cursor and slots >= end hold zero-padding.
The check is verified numerically: slot i holds the token at temporal
position (i - used) + (end - win) == i for filled slots, and negative
positions (masked) beyond the fill point for both layouts.
"""

import mlx.core as mx
from mlx_lm.models.cache import CacheList, RotatingKVCache
from mlx_lm.models.inkling2.layers import SlidingDecoderLayer

_SRC_CACHE = {}


def _default_capacity(prompt_len, max_new_tokens, cap_ceiling=8192):
    need = int(prompt_len) + int(max_new_tokens) + 1
    if need > cap_ceiling:
        return None
    return max(1024, (need + 63) // 64 * 64)


def _visit_plans(text_model):
    visits = text_model.layer_visits
    plans = []
    sliding_idx = []
    for i, layer in enumerate(visits):
        if isinstance(layer, SlidingDecoderLayer):
            sliding_idx.append(i)
            plans.append((
                "ring",
                layer.self_attn.num_key_value_heads,
                layer.self_attn.head_dim,
                layer.self_attn.sliding_window,
            ))
        else:
            plans.append((
                "global",
                layer.self_attn.num_key_value_heads,
                layer.self_attn.head_dim,
                None,
            ))
    return plans, sliding_idx


class _RingKVShim(RotatingKVCache):
    """Fixed-size circular buffer over max_size slots (sliding layers).

    Invariant: slots [0, used) hold the most recent `used` tokens in temporal
    order (slot 0 = oldest), the write cursor is `used` (which means it wraps
    to slot 0 once the buffer is full).
    """

    def __init__(self, max_size, heads, head_dim, keys, values, offset, idx):
        self.max_size = max_size
        self.heads = heads
        self.head_dim = head_dim
        self.keys = keys
        self.values = values
        self.offset = offset
        self._idx = idx
        self.keep = 0

    def update_and_fetch(self, keys, values):
        # `keys` is (1, heads, 1, head_dim). The write cursor is the number of
        # filled slots, wrapping to 0 once the buffer is full.
        cursor = mx.where(
            self._idx >= self.max_size,
            mx.zeros_like(self._idx),
            self._idx,
        )
        cidx = mx.broadcast_to(cursor.reshape(1, 1, 1, 1), (1, self.heads, 1, 1))
        self.keys = mx.put_along_axis(self.keys, cidx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, cidx, values, axis=2)
        self.offset = self.offset + 1
        self._idx = cursor + 1
        return self.keys, self.values

    def keys_and_values(self):
        # The model indexes positions via the mask path rather than by
        # shape; returning the full buffer keeps traced shapes static.
        return self.keys, self.values


class _GlobalKVShim(RotatingKVCache):
    """Fixed-size front-loaded buffer over capacity slots (global layers).

    Invariant: slots [0, offset) hold tokens [0, offset) in temporal order.
    capacity is always >= the max fill, so the cursor never wraps.
    """

    def __init__(self, capacity, heads, head_dim, keys, values, offset, idx):
        self.capacity = capacity
        self.heads = heads
        self.head_dim = head_dim
        self.keys = keys
        self.values = values
        self.offset = offset
        self._idx = idx
        self.keep = 0

    def update_and_fetch(self, keys, values):
        # The cursor is the number of filled slots; it never exceeds
        # capacity by construction, so no wrap is needed (the where-guard
        # keeps the traced graph shape-stable).
        cursor = mx.where(
            self._idx >= self.capacity,
            mx.zeros_like(self._idx),
            self._idx,
        )
        cidx = mx.broadcast_to(cursor.reshape(1, 1, 1, 1), (1, self.heads, 1, 1))
        self.keys = mx.put_along_axis(self.keys, cidx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, cidx, values, axis=2)
        self.offset = self.offset + 1
        self._idx = cursor + 1
        return self.keys, self.values

    def keys_and_values(self):
        # See _RingKVShim.keys_and_values.
        return self.keys, self.values


class _FlatConvShim:
    """Thin ArraysCache-like shim over four fixed-slot conv states."""

    __slots__ = ("cache",)

    def __init__(self, slots):
        self.cache = list(slots)

    @property
    def lengths(self):
        return None

    @lengths.setter
    def lengths(self, value):
        pass

    def __getitem__(self, idx):
        return self.cache[idx]

    def __setitem__(self, idx, value):
        self.cache[idx] = value

    def advance(self, N):
        pass

    def make_mask(self, N):
        return None


def _extract_flat_state(text_model, caches, capacity, window):
    """Build initial flat state arrays from vanilla prefill caches."""
    visits = text_model.layer_visits
    conv_flat = []
    kv_flat = []
    off_flat = []
    idx_flat = []
    sliding_idx = []

    for i, layer in enumerate(visits):
        heads = layer.self_attn.num_key_value_heads
        dim = layer.self_attn.head_dim
        kv = caches[i][0]
        conv = caches[i][1]
        dtype = layer.self_attn.k_proj.weight.dtype
        is_sliding = isinstance(layer, SlidingDecoderLayer)

        if is_sliding:
            sliding_idx.append(i)
            win = layer.self_attn.sliding_window
            src_keys, src_values = kv.keys, kv.values
            L = src_keys.shape[2] if src_keys is not None else 0
            used = min(L, win)
            if used > 0:
                src_keys = src_keys[..., L - used:, :]
                src_values = src_values[..., L - used:, :]
            buf_k = mx.zeros((1, heads, win, dim), dtype=dtype)
            buf_v = mx.zeros((1, heads, win, dim), dtype=dtype)
            if used > 0:
                buf_k = mx.concatenate(
                    [src_keys, mx.zeros((1, heads, win - used, dim), dtype=dtype)],
                    axis=2,
                )
                buf_v = mx.concatenate(
                    [src_values, mx.zeros((1, heads, win - used, dim), dtype=dtype)],
                    axis=2,
                )
            kv_flat.append(buf_k)
            kv_flat.append(buf_v)
            off_flat.append(mx.array([int(kv.offset)], dtype=mx.int32))
            idx_flat.append(mx.array([used], dtype=mx.int32))
        else:
            cap = capacity
            src_keys, src_values = kv.keys, kv.values
            off_i = int(kv.offset)
            L = min(src_keys.shape[2] if src_keys is not None else 0, off_i)
            buf_k = mx.zeros((1, heads, cap, dim), dtype=dtype)
            buf_v = mx.zeros((1, heads, cap, dim), dtype=dtype)
            if L > 0:
                buf_k = mx.concatenate(
                    [src_keys[..., :L, :], mx.zeros((1, heads, cap - L, dim), dtype=dtype)],
                    axis=2,
                )
                buf_v = mx.concatenate(
                    [src_values[..., :L, :], mx.zeros((1, heads, cap - L, dim), dtype=dtype)],
                    axis=2,
                )
            kv_flat.append(buf_k)
            kv_flat.append(buf_v)
            off_flat.append(mx.array([off_i], dtype=mx.int32))

        hidden = text_model.args.hidden_size
        for j, s in enumerate(conv.cache):
            if s is None:
                slot_dim = heads * dim if j in (0, 1) else hidden
                conv_flat.append(mx.zeros((1, 3, slot_dim), dtype=dtype))
            else:
                conv_flat.append(s)

    return kv_flat, conv_flat, off_flat, idx_flat, sliding_idx


def _build_step(model, capacity, window, ring_full):
    text_model = model.model.language_model
    visits = text_model.layer_visits
    n_visits = len(visits)
    plans, sliding_idx = _visit_plans(text_model)
    sliding_set = set(sliding_idx)
    sliding_ids = {i: j for j, i in enumerate(sliding_idx)}

    unpadded = model.args.text.unpadded_vocab_size
    softcap = model.args.text.final_logit_softcapping
    lm_head = model.lm_head

    def step_fn(token, kv_flat, conv_flat, off_flat, idx_flat):
        # Sliding-layer distance: distance[j] = win - 1 - ((j - post) % win),
        # post = the write cursor after this step's write. All sliding caches
        # share one window size and cursor (same prompt, same window), so one
        # computation serves all of them.
        distance = None
        if sliding_idx:
            win = plans[sliding_idx[0]][3]
            first_idx = idx_flat[sliding_ids[sliding_idx[0]]]
            post = mx.where(first_idx >= win, mx.zeros_like(first_idx), first_idx) + 1
            distance = win - 1 - ((mx.arange(win) - post) % win)
        caches = []
        for i in range(n_visits):
            kind, heads, dim, size = plans[i]
            off = off_flat[i]
            if kind == "ring":
                shim = _RingKVShim(
                    size, heads, dim,
                    kv_flat[2 * i], kv_flat[2 * i + 1],
                    off, idx_flat[sliding_ids[i]],
                )
                shim._flat_kv = True
                shim._shared_distance = distance
                shim._ring_full = ring_full
            else:
                shim = _GlobalKVShim(
                    capacity, heads, dim,
                    kv_flat[2 * i], kv_flat[2 * i + 1],
                    off, off,
                )
                shim._flat_kv = True
                shim._flat_layout = True
            conv = _FlatConvShim([conv_flat[4 * i + j] for j in range(4)])
            caches.append(CacheList(shim, conv))

        hidden = text_model(token[None], cache=caches)

        logits = lm_head(hidden)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :unpadded]
        next_token = mx.argmax(logits[0, -1], axis=-1).astype(mx.int32)

        new_kv = []
        new_conv = []
        new_off = []
        new_idx = []
        for i in range(n_visits):
            kv = caches[i][0]
            conv = caches[i][1]
            new_kv.append(kv.keys)
            new_kv.append(kv.values)
            new_off.append(kv.offset)
            if i in sliding_set:
                new_idx.append(kv._idx)
            for s in conv.cache:
                new_conv.append(s)
        return next_token, new_kv, new_conv, new_off, new_idx

    compiled = mx.compile(step_fn)
    meta = {
        "sliding_idx": sliding_idx,
        "sliding_ids": sliding_ids,
        "n_visits": n_visits,
        "unpadded": unpadded,
        "softcap": softcap,
    }
    return compiled, meta


def _get_compiled(model, capacity, window, ring_full):
    key = (id(model), int(capacity), int(window), bool(ring_full))
    hit = _SRC_CACHE.get(key)
    if hit is not None:
        return hit
    compiled, meta = _build_step(model, capacity, window, ring_full)
    _SRC_CACHE[key] = (compiled, meta)
    return compiled, meta


class FlatSession:
    """Holds the flat state for one prompt and steps the compiled graph."""

    def __init__(self, model, caches, capacity, window):
        text_model = model.model.language_model
        self.capacity = int(capacity)
        self.window = int(window)
        ring_full = self._ring_full(text_model, caches, window)
        self.compiled, self.meta = _get_compiled(model, capacity, window, ring_full)
        kv_flat, conv_flat, off_flat, idx_flat, sliding_idx = _extract_flat_state(
            text_model, caches, capacity, window
        )
        self.kv_flat = kv_flat
        self.conv_flat = conv_flat
        self.off_flat = off_flat
        self.idx_flat = idx_flat
        self.sliding_idx = sliding_idx
        self.n_sliding = len(sliding_idx)
        # Derived from the caches' Python-int offsets directly, never from the
        # GPU-backed flat arrays: reading int(o[0]) per visit forces ~48
        # device syncs per request. The offsets in _extract_flat_state are
        # int(caches[i][0].offset), so this is identical and sync-free.
        self.max_offset = max(
            (int(caches[i][0].offset) for i in range(len(caches))), default=0
        )

    @staticmethod
    def _ring_full(text_model, caches, window):
        # Sliding rings hold at most `window` tokens; the mask-free fused
        # sliding path is only valid once the ring is full.
        from mlx_lm.models.inkling2.layers import SlidingDecoderLayer
        for visit, layer in enumerate(text_model.layer_visits):
            if isinstance(layer, SlidingDecoderLayer):
                src = caches[visit][0].keys
                if src is None:
                    return False
                return src.shape[2] >= window
        return False

    def step_next(self, token_idx):
        next_token = self.step_next_lazy(token_idx)
        return int(next_token.item())

    def step_next_lazy(self, token_idx):
        """Build and enqueue one decode step without waiting for the token.

        Returns the lazy (int32, shape (1,)) next_token; the state arrays are
        rebound to the lazy arrays produced by the compiled graph, exactly as
        the sync path does, so the caller can chain the next step off them.
        """
        next_token, kv_new, conv_new, off_new, idx_new = self.compiled(
            token_idx, self.kv_flat, self.conv_flat, self.off_flat, self.idx_flat
        )
        self.kv_flat = kv_new
        self.conv_flat = conv_new
        self.off_flat = off_new
        self.idx_flat = idx_new
        mx.async_eval(next_token)
        return next_token

    def can_handle(self, max_new_tokens):
        return self.max_offset + max_new_tokens <= self.capacity


def warm_compile(model, capacity, window=1024, ring_full=True):
    """Pre-trace and pre-execute the compiled decode step on a dummy state.

    Builds the same graph the first request would, then executes it once on
    zero-filled buffers of the same shapes (one decode step's worth of GPU
    work on a buffer nobody reads). This pre-pays the one-time graph compile
    and graph-init costs during engine startup, so the first request pays
    none. The dummy arrays are discarded immediately; no real state is read,
    written, or reused, and no tokens are generated or printed.

    Capacities are capacity-keyed, so each (capacity, window, ring_full)
    triple pays this cost at most once per process.
    """
    text_model = model.model.language_model
    visits = text_model.layer_visits
    sliding_idx = [i for i, layer in enumerate(visits) if isinstance(layer, SlidingDecoderLayer)]
    sliding_set = set(sliding_idx)
    sliding_ids = {i: j for j, i in enumerate(sliding_idx)}
    hidden = text_model.args.hidden_size

    kv_flat = []
    conv_flat = []
    off_flat = []
    idx_flat = []
    for i, layer in enumerate(visits):
        heads = layer.self_attn.num_key_value_heads
        dim = layer.self_attn.head_dim
        dtype = layer.self_attn.k_proj.weight.dtype
        if i in sliding_set:
            win = layer.self_attn.sliding_window
            kv_flat.append(mx.zeros((1, heads, win, dim), dtype=dtype))
            kv_flat.append(mx.zeros((1, heads, win, dim), dtype=dtype))
            off_flat.append(mx.zeros(1, dtype=mx.int32))
            idx_flat.append(mx.zeros(1, dtype=mx.int32))
        else:
            kv_flat.append(mx.zeros((1, heads, capacity, dim), dtype=dtype))
            kv_flat.append(mx.zeros((1, heads, capacity, dim), dtype=dtype))
            off_flat.append(mx.zeros(1, dtype=mx.int32))
        # conv states: k_sconv, v_sconv, post-attention, post-MLP
        for j in range(4):
            slot_dim = heads * dim if j in (0, 1) else hidden
            conv_flat.append(mx.zeros((1, 3, slot_dim), dtype=dtype))

    compiled, _meta = _get_compiled(model, capacity, window, ring_full)
    token = mx.zeros(1, dtype=mx.int32)
    out = compiled(token, kv_flat, conv_flat, off_flat, idx_flat)
    # Force execution so the graph-init is paid here, not on the first request.
    mx.eval(out)
    return len(kv_flat)
