#!/Users/Shared/inkling2/py/bin/python
"""Unit-test the custom NVFP4 gather mat-vec kernel vs mx.gather_qmm on real weights."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.inkling2.nvfp4_kernel import nvfp4_gather_matvec

MODEL = "/Users/Shared/inkling2/model-stage"
model, _ = load_model(Path(MODEL))
model.eval()

# grab one decode-context gate_up/down projection module + real activation
text_model = model.model.language_model
visits = text_model.layer_visits
# layer visit 0 (sliding): get its MLP experts
layer = visits[0]
experts = layer.mlp.experts
gate_up = experts.gate_up_proj
down = experts.down_proj
print("gate_up weight:", gate_up["weight"].shape, gate_up["weight"].dtype, "scales:", gate_up["scales"].shape, gate_up["scales"].dtype, "global_scale:", gate_up.global_scale.shape if gate_up.global_scale is not None else None)
print("down weight:", down["weight"].shape, down["weight"].dtype, "scales:", down["scales"].shape)
print("num experts:", gate_up.num_experts)

# build a real-ish x: (1, 1, 1, 1, K) bf16
K = gate_up.scales.shape[2] * gate_up.group_size
print("K gate_up:", K, "K down:", down.scales.shape[2] * down.group_size)

for name, proj in [("gate_up", gate_up), ("down", down)]:
    K = proj.scales.shape[2] * proj.group_size
    rows = proj.weight.shape[1]
    # synthetic x from real-ish distribution, bf16
    x = mx.random.normal((1, 1, 1, 1, K), key=mx.random.key(0)).astype(mx.bfloat16)
    indices = mx.array([3, 17, 42, 88, 99, 120, 1, 65], dtype=mx.uint32)
    # vanilla
    ref = mx.gather_qmm(x, proj["weight"], proj["scales"], None, rhs_indices=indices,
                       transpose=True, group_size=proj.group_size, bits=proj.bits,
                       mode=proj.mode, global_scale=proj.global_scale)
    out = nvfp4_gather_matvec(x.reshape(-1), proj["weight"], proj["scales"], proj.global_scale, indices)
    out = out.reshape((1, 1, 8, 1, out.shape[-1]))
    ref_flat = ref.astype(mx.float32).reshape(-1, out.shape[-2])
    out_flat = out.astype(mx.float32).reshape(-1, out.shape[-2])
    diff = mx.max(mx.abs(ref_flat - out_flat))
    print(f"{name}: out shape {out.shape} ref shape {ref.shape} max abs diff {float(diff):.4e}")
    # relative
    rel = mx.max(mx.abs(ref_flat - out_flat) / (mx.abs(ref_flat) + 1e-6))
    print(f"   max rel diff {float(rel):.4e}")
