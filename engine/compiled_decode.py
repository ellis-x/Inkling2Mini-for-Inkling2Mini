"""Flat-state compiled decode step for the Inkling-2-Mini model.

Reuses the vanilla mlx_lm TextModel computation verbatim (identical ops and
numerics) but with KV/conv state held in preallocated fixed-size buffers and
the offset held as a dynamic 1-element int32 array, so the whole B=1 decode
step compiles to a single graph. Shims replicate the in-place steady-state
semantics of mlx_vlm's RotatingKVCache / KVCache / ArraysCache.
"""

import mlx.core as mx
from mlx_lm.models.inkling2.model import TextModel
from mlx_lm.models.inkling2.layers import SlidingDecoderLayer
from mlx_vlm.models.cache import KVCache, RotatingKVCache, CacheList

_COMPILE_CACHE = {}


def fuse_attention_projections(model):
    """Merge the per-head q/r/gate/sink projections of each attention module
    into a single fused weight (q, r, gate, sink), installed at runtime.

    Uses the same rows (concatenated weights), so the projections are
    numerically close to the original separate Linear calls.  The fused path
    is only taken inside the compiled decode graph when this installed it.
    """
    for layer in model.model.language_model.layers:
        attn = layer.self_attn
        if attn._fused is not None or not hasattr(attn, "_project"):
            continue
        q_dim = attn.q_proj.weight.shape[0]
        r_dim = attn.r_proj.weight.shape[0]
        g_dim = attn.gate_proj.weight.shape[0]
        s_dim = attn.sink_proj.weight.shape[0]
        weight = mx.concatenate(
            [attn.q_proj.weight, attn.r_proj.weight, attn.gate_proj.weight, attn.sink_proj.weight],
            axis=0,
        )
        q0 = 0
        r0 = q0 + q_dim
        g0 = r0 + r_dim
        s0 = g0 + g_dim
        attn._fused = True
        attn._fused_w = weight
        attn._fused_layout = (q0, q_dim, r0, r_dim, g0, g_dim, s0, s_dim)


def _get_compiled(model, capacity, window):
    key = (id(model), capacity, window)
    hit = _COMPILE_CACHE.get(key)
    if hit is not None:
        return hit
    compiled, plans, meta = build_compiled_step(model, capacity, window)
    _COMPILE_CACHE[key] = (compiled, plans, meta)
    return compiled, plans, meta


class FlatGlobalCache(KVCache):
    """Global KV cache backed by a preallocated fixed buffer."""

    def __init__(self, capacity, heads, head_dim, dtype):
        super().__init__()
        self.capacity = capacity
        self.heads = heads
        self.head_dim = head_dim
        self.keys = None
        self.values = None
        self.offset = mx.array([0], dtype=mx.int32)

    def update_and_fetch(self, keys, values):
        t = self.offset
        take = (mx.arange(self.capacity) == t)[None, None, :, None]
        src_k = mx.broadcast_to(keys, (1, self.heads, self.capacity, self.head_dim))
        src_v = mx.broadcast_to(values, (1, self.heads, self.capacity, self.head_dim))
        self.keys = mx.where(take, src_k, self.keys)
        self.values = mx.where(take, src_v, self.values)
        self.offset = self.offset + 1
        return self.keys, self.values


class FlatRotatingCache(RotatingKVCache):
    """Sliding (ring-buffer) KV cache backed by a preallocated fixed buffer."""

    def __init__(self, max_size, heads, head_dim, dtype):
        super().__init__(max_size, keep=0)
        self.max_size = max_size
        self.heads = heads
        self.head_dim = head_dim
        self.keys = None
        self.values = None
        self.offset = mx.array([0], dtype=mx.int32)
        self._idx = mx.array([0], dtype=mx.int32)

    def update_and_fetch(self, keys, values):
        # Rotate if the write cursor reached the ring boundary.
        self._idx = mx.where(
            self._idx >= self.max_size, mx.zeros_like(self._idx), self._idx
        )
        take = (mx.arange(self.max_size) == self._idx)[None, None, :, None]
        src_k = mx.broadcast_to(keys, (1, self.heads, self.max_size, self.head_dim))
        src_v = mx.broadcast_to(values, (1, self.heads, self.max_size, self.head_dim))
        self.keys = mx.where(take, src_k, self.keys)
        self.values = mx.where(take, src_v, self.values)
        self.offset = self.offset + 1
        self._idx = self._idx + 1
        return self.keys, self.values


class FlatConvCache:
    """Replicates ArraysCache's decode interface with plain per-slot arrays."""

    def __init__(self, states):
        self.cache = list(states)

    @property
    def lengths(self):
        return None

    @lengths.setter
    def lengths(self, value):
        pass

    @property
    def is_speculating(self):
        return False

    def __getitem__(self, idx):
        return self.cache[idx]

    def __setitem__(self, idx, value):
        self.cache[idx] = value

    def advance(self, N):
        pass

    def make_mask(self, N):
        return None


def build_compiled_step(model, capacity, window):
    """Compile the whole B=1 decode step into a single graph.

    Returns (compiled, plans, meta) where plans is a list per layer visit of
    ('sliding'|'global', heads, dim, window_or_capacity) and meta carries the
    sliding-visit indices, vocab size, and softcap.
    """
    text_model = model.model.language_model
    visits = text_model.layer_visits
    n_visits = len(visits)
    sliding_idx = []
    plans = []
    for i, layer in enumerate(visits):
        if isinstance(layer, SlidingDecoderLayer):
            sliding_idx.append(i)
            assert layer.self_attn.sliding_window == window
            plans.append((
                "sliding",
                layer.self_attn.num_key_value_heads,
                layer.self_attn.head_dim,
                layer.self_attn.sliding_window,
            ))
        else:
            plans.append((
                "global",
                layer.self_attn.num_key_value_heads,
                layer.self_attn.head_dim,
                capacity,
            ))
    sliding_set = set(sliding_idx)
    sliding_ids = {i: k for k, i in enumerate(sliding_idx)}

    unpadded = model.args.text.unpadded_vocab_size
    softcap = model.args.text.final_logit_softcapping
    lm_head = model.lm_head

    def step_fn(token, kv_flat, conv_flat, off_flat, idx_flat):
        caches = []
        for i in range(n_visits):
            t, heads, dim, win = plans[i]
            keys = kv_flat[2 * i]
            values = kv_flat[2 * i + 1]
            off = off_flat[i]
            if t == "sliding":
                shim = FlatRotatingCache.__new__(FlatRotatingCache)
                shim.max_size = win
                shim.keep = 0
                shim.heads = heads
                shim.head_dim = dim
                shim.keys = keys
                shim.values = values
                shim.offset = off
                shim._idx = idx_flat[sliding_ids[i]]
            else:
                shim = FlatGlobalCache.__new__(FlatGlobalCache)
                shim.capacity = win
                shim.heads = heads
                shim.head_dim = dim
                shim.keys = keys
                shim.values = values
                shim.offset = off
                shim._flat_layout = True
            conv = FlatConvCache([conv_flat[4 * i + j] for j in range(4)])
            caches.append(CacheList(shim, conv))

        hidden = text_model(token[None], cache=caches)

        logits = lm_head(hidden)
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[..., :unpadded]
        next_token = mx.argmax(logits[0, -1], axis=-1)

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
        return logits, next_token, new_kv, new_conv, new_off, new_idx

    compiled = mx.compile(step_fn)
    meta = {
        "sliding_ids": sliding_ids,
        "sliding_idx": sliding_idx,
        "unpadded": unpadded,
        "softcap": softcap,
        "n_visits": n_visits,
    }
    return compiled, plans, meta


def extract_flat_state(text_model, caches, capacity, window):
    """Build the initial flat state (arrays) from vanilla (prefill) caches."""
    visits = text_model.layer_visits
    sliding_idx = [i for i, l in enumerate(visits) if isinstance(l, SlidingDecoderLayer)]

    kv_flat = []
    conv_flat = []
    off_flat = []
    idx_flat = []

    for i, layer in enumerate(visits):
        cache_list = caches[i]
        kv = cache_list[0]
        conv = cache_list[1]
        heads = layer.self_attn.num_key_value_heads
        dim = layer.self_attn.head_dim
        dtype = layer.self_attn.k_proj.weight.dtype
        is_sliding = isinstance(layer, SlidingDecoderLayer)

        off = kv.offset
        if is_sliding:
            win = layer.self_attn.sliding_window
            src_keys, src_values = kv.keys, kv.values
            if src_keys is None or src_keys.shape[2] == 0:
                buf_k = mx.zeros((1, heads, win, dim), dtype=dtype)
                buf_v = mx.zeros((1, heads, win, dim), dtype=dtype)
            else:
                if src_keys.shape[2] <= win:
                    buf_k = mx.concatenate(
                        [src_keys, mx.zeros((1, heads, win - src_keys.shape[2], dim), dtype=dtype)],
                        axis=2,
                    )
                    buf_v = mx.concatenate(
                        [src_values, mx.zeros((1, heads, win - src_values.shape[2], dim), dtype=dtype)],
                        axis=2,
                    )
                else:
                    buf_k = mx.contiguous(src_keys[..., -win:, :])
                    buf_v = mx.contiguous(src_values[..., -win:, :])
            kv_flat.append(buf_k)
            kv_flat.append(buf_v)
            off_flat.append(mx.array([off], dtype=mx.int32))
            if off >= win:
                # Match vanilla post-trim state: write cursor waits at boundary.
                idx_flat.append(mx.array([win], dtype=mx.int32))
            else:
                idx_flat.append(mx.array([off], dtype=mx.int32))
        else:
            cap = capacity
            off_i = int(off)
            src_keys = kv.keys
            src_values = kv.values
            buf_k = mx.zeros((1, heads, cap, dim), dtype=dtype)
            buf_v = mx.zeros((1, heads, cap, dim), dtype=dtype)
            if src_keys is not None and src_keys.shape[2] > 0:
                src_k = src_keys[..., :off_i, :]
                src_v = src_values[..., :off_i, :]
                buf_k = mx.concatenate(
                    [src_k, mx.zeros((1, heads, cap - off_i, dim), dtype=dtype)],
                    axis=2,
                )
                buf_v = mx.concatenate(
                    [src_v, mx.zeros((1, heads, cap - off_i, dim), dtype=dtype)],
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


class FlatRuntime:
    """Owns the flat state for one prompt and steps the compiled graph."""

    def __init__(self, model, caches, capacity=4096, window=1024):
        text_model = model.model.language_model
        self.capacity = capacity
        self.window = window
        self.compiled, self.plans, self.meta = _get_compiled(model, capacity, window)
        self.kv_flat, self.conv_flat, self.off_flat, self.idx_flat, self.sliding_idx = extract_flat_state(
            text_model, caches, capacity, window
        )
        self.max_offset = max(
            int(o) for o in (off for off in self.off_flat)
        ) if self.off_flat else 0

    def offset_now(self):
        return int(self.off_flat[0][0])

    def step(self, token_idx):
        """Run one decode step. token_idx: (1,) int32. Returns (logits, new temps)."""
        logits, next_token, kv_new, conv_new, off_new, idx_new = self.compiled(
            token_idx, self.kv_flat, self.conv_flat, self.off_flat, self.idx_flat
        )
        self.kv_flat = kv_new
        self.conv_flat = conv_new
        self.off_flat = off_new
        self.idx_flat = idx_new
        mx.eval(logits)
        return logits

    def step_next(self, token_idx):
        """Run one step and return the next token id, without materializing logits."""
        logits, next_token, kv_new, conv_new, off_new, idx_new = self.compiled(
            token_idx, self.kv_flat, self.conv_flat, self.off_flat, self.idx_flat
        )
        self.kv_flat = kv_new
        self.conv_flat = conv_new
        self.off_flat = off_new
        self.idx_flat = idx_new
        return int(next_token.item())

    def can_handle(self, max_new_tokens):
        return self.offset_now() + max_new_tokens <= self.capacity


def pick_capacity(prompt_len, max_new_tokens, max_capacity=8192):
    """Size the global-KV flat buffer for this prompt.

    Sliding layers keep their fixed window; only global layers grow. Returns
    None when the request obviously exceeds the supported range (callers fall
    back to the plain path).
    """
    need = prompt_len + max_new_tokens
    if need > max_capacity:
        return None
    capacity = max(1024, (need + 255) // 256 * 256)
    return capacity


def warm_compile(model, capacity=4096, window=1024):
    """Trigger the trace/compile of the flat step once at startup.

    Uses a small zero-state; the traced graph (and the compile cost) is what
    matters, not the values. Safe to call only once per process.
    """
    text_model = model.model.language_model
    visits = text_model.layer_visits
    n = len(visits)
    sliding_idx = [i for i, l in enumerate(visits) if isinstance(l, SlidingDecoderLayer)]
    sliding_set = set(sliding_idx)
    sliding_ids = {i: k for k, i in enumerate(sliding_idx)}
    cap = capacity
    kv_flat = []
    conv_flat = []
    off_flat = []
    idx_flat = []
    for i, layer in enumerate(visits):
        is_sliding = i in sliding_set
        heads = layer.self_attn.num_key_value_heads
        dim = layer.self_attn.head_dim
        win = layer.self_attn.sliding_window if is_sliding else cap
        off = mx.array([1], dtype=mx.int32)
        off_flat.append(off)
        if is_sliding:
            kv_flat.append(mx.zeros((1, heads, win, dim), dtype=mx.bfloat16))
            kv_flat.append(mx.zeros((1, heads, win, dim), dtype=mx.bfloat16))
            idx_flat.append(mx.array([1], dtype=mx.int32))
        else:
            kv_flat.append(mx.zeros((1, heads, cap, dim), dtype=mx.bfloat16))
            kv_flat.append(mx.zeros((1, heads, cap, dim), dtype=mx.bfloat16))
        hidden = text_model.args.hidden_size
        for j in range(4):
            slot_dim = heads * dim if j in (0, 1) else hidden
            conv_flat.append(mx.zeros((1, 3, slot_dim), dtype=mx.bfloat16))
    compiled, _, _ = _get_compiled(model, capacity, window)
    token = mx.array([0], dtype=mx.int32)
    logits, next_token, *_ = compiled(token, kv_flat, conv_flat, off_flat, idx_flat)
    mx.eval(logits)
    mx.eval(next_token)
