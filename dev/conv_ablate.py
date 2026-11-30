#!/Users/Shared/inkling2/py/bin/python
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx_lm.models.inkling2.layers as layers
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()

def run(label):
    cache = model.make_cache()
    tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
    out = model.model.language_model(tokens, cache=cache)
    mx.eval(out)
    times = []
    for _ in range(3):
        cache = model.make_cache()
        tokens = mx.array(prompt_tokens, dtype=mx.int32)[None]
        t0 = time.time()
        out = model.model.language_model(tokens, cache=cache)
        mx.eval(out)
        times.append(time.time() - t0)
    print(f"  {label}: {sum(times)/len(times)*1000:.1f} ms")

run("baseline")

orig = layers.ShortConvolution.__call__
def fake_conv(self, hidden_states, conv_state, conv_mask):
    return hidden_states, mx.zeros((hidden_states.shape[0], self.kernel_size - 1, hidden_states.shape[-1]), hidden_states.dtype)
layers.ShortConvolution.__call__ = fake_conv
run("no_conv")
layers.ShortConvolution.__call__ = orig

orig_sc = layers.DynamicShortConvolution.__call__
def fake_dyn(self, hidden_states, dynamic_input, conv_state, conv_mask):
    return hidden_states, mx.zeros((hidden_states.shape[0], self.kernel_size - 1, hidden_states.shape[-1]), hidden_states.dtype)
layers.DynamicShortConvolution.__call__ = fake_dyn
run("no_conv_dyn")
layers.DynamicShortConvolution.__call__ = orig_sc

print("done")
