#!/Users/Shared/inkling2/py/bin/python
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
import mlx.core as mx
from mlx_lm.utils import load_model

prompt_tokens = json.loads((ROOT / "dev/speed_prompts.jsonl").read_text().splitlines()[0])["tokens"]
model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
# find a SparseMoeBlock
from mlx_lm.models.inkling2.layers import SparseMoeBlock
blk = None
for lyr in model.model.language_model.layers:
    if isinstance(lyr.mlp, SparseMoeBlock):
        blk = lyr.mlp
        break

B, L, H = 1, len(prompt_tokens), model.args.text.hidden_size
hidden = mx.random.normal(shape=(B, L, H)).astype(mx.bfloat16)

t0 = time.time()
selected, w = blk.gate(hidden)
mx.eval(selected, w)
print("router:", (time.time()-t0)*1000, "ms; selected", selected.shape, "weights", w.shape)

for _ in range(3):
    t0 = time.time()
    out = blk.experts(hidden, selected)
    mx.eval(out)
    print(f"experts: {(time.time()-t0)*1000:.1f} ms")

for _ in range(3):
    t0 = time.time()
    out2 = blk(hidden)
    mx.eval(out2)
    print(f"full mlp: {(time.time()-t0)*1000:.1f} ms")

# memory stats
print("N experts", blk.experts.gate_up_proj.num_experts, "weight kind", blk.experts.gate_up_proj.mode)
print("gate_up weight shape", blk.experts.gate_up_proj.weight.shape)
print("scales shape", blk.experts.gate_up_proj.scales.shape)
