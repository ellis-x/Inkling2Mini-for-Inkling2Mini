#!/Users/Shared/inkling2/py/bin/python
"""Per-section timing of the vanilla prefill (L=2224 dev prompt).

Monkey-patches DecoderLayer.__call__ internals with mx.eval-bracketed timers.
"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
L = len(prompt_tokens)

# Timing accumulator
acc = {}
def tick(name, fn):
    acc[name] = acc.get(name, 0.0) + (time.time())  # will recompute later

# Use a global stopwatch and per-section markers by wrapping callables.
import mlx_lm.models.inkling2.layers as layers

orig_call = layers.DecoderLayer.__call__
section_time = {}

def wrap_fn(name, fn):
    def inner(*a, **k):
        mx.eval(a[0] if a else None) if False else None
        t0 = time.time()
        out = fn(*a, **k)
        return out
    return inner

# Simpler: use a context manager with mx.eval before/after each named section
import mlx.core as m

orig_lm_call = model.model.language_model.__class__.__call__
seg_times = {}
last_t = [time.time()]

def eval_mark():
    last_t[0] = time.time()

# Patch the three sections inside DecoderLayer.__call__ via timing of
# _self_attention / mlp / convs by wrapping the submodules.
orig_attn_call = layers.Attention._attend
normed_first = []

def timed_attend(self, hidden_states, *a, **k):
    t0 = time.time()
    out = orig_attn_call(self, hidden_states, *a, **k)
    mx.eval(out)
    section_time.setdefault("attention", 0.0)
    section_time["attention"] += time.time() - t0
    return out

# wrap _self_attention on SlidingDecoderLayer / FullDecoderLayer
from mlx_lm.models.inkling2.layers import SlidingDecoderLayer, FullDecoderLayer, DecoderLayer
orig_sld_call = SlidingDecoderLayer._self_attention
orig_fuld_call = FullDecoderLayer._self_attention

def timed_sld(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages):
    t0 = time.time()
    out = orig_sld_call(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages)
    mx.eval(out)
    section_time.setdefault("self_attn", 0.0)
    section_time["self_attn"] += time.time() - t0
    return out

def timed_fuld(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages):
    t0 = time.time()
    out = orig_fuld_call(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages)
    mx.eval(out)
    section_time.setdefault("self_attn", 0.0)
    section_time["self_attn"] += time.time() - t0
    return out

SlidingDecoderLayer._self_attention = timed_sld
FullDecoderLayer._self_attention = timed_fuld

orig_mlp_call = layers.SparseMoeBlock.__call__
def timed_mlp(self, hidden_states):
    t0 = time.time()
    out = orig_mlp_call(self, hidden_states)
    mx.eval(out)
    section_time.setdefault("mlp", 0.0)
    section_time["mlp"] += time.time() - t0
    return out
layers.SparseMoeBlock.__call__ = timed_mlp

orig_sc_call = layers.ShortConvolution.__call__
def timed_sc(self, hidden_states, conv_state, conv_mask):
    t0 = time.time()
    out = orig_sc_call(self, hidden_states, conv_state, conv_mask)
    mx.eval(out[0])
    section_time.setdefault("conv", 0.0)
    section_time["conv"] += time.time() - t0
    return out
layers.ShortConvolution.__call__ = timed_sc

orig_dyn_sc_call = layers.DynamicShortConvolution.__call__
def timed_dyn_sc(self, hidden_states, dynamic_input, conv_state, conv_mask):
    t0 = time.time()
    out = orig_dyn_sc_call(self, hidden_states, dynamic_input, conv_state, conv_mask)
    mx.eval(out[0])
    section_time.setdefault("conv", 0.0)
    section_time["conv"] += time.time() - t0
    return out
layers.DynamicShortConvolution.__call__ = timed_dyn_sc

orig_gate_call = layers.MessageGate.__call__
def timed_gate(self, hidden_states, message):
    t0 = time.time()
    out = orig_gate_call(self, hidden_states, message)
    mx.eval(out)
    section_time.setdefault("message_gate", 0.0)
    section_time["message_gate"] += time.time() - t0
    return out
layers.MessageGate.__call__ = timed_gate

orig_depth_call = layers.BlockAttentionResidual.__call__
def timed_depth(self, block_states, partial_block_states):
    t0 = time.time()
    out = orig_depth_call(self, block_states, partial_block_states)
    mx.eval(out)
    section_time.setdefault("depth_attn", 0.0)
    section_time["depth_attn"] += time.time() - t0
    return out
layers.BlockAttentionResidual.__call__ = timed_depth

orig_mi_call = layers.MessageInput.__call__
def timed_mi(self, bank, loop_layer_idx):
    t0 = time.time()
    out = orig_mi_call(self, bank, loop_layer_idx)
    mx.eval(out)
    section_time.setdefault("message_input", 0.0)
    section_time["message_input"] += time.time() - t0
    return out
layers.MessageInput.__call__ = timed_mi

# Run prefill
cache = model.make_cache()
tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
t0 = time.time()
h = model.model.language_model(tokens, cache=cache)
mx.eval(h)
t_full = time.time() - t0
print(f"full prefill: {t_full*1000:.1f} ms")
for k, v in sorted(section_time.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v*1000:.1f} ms ({100*v/t_full:.1f}%)")
