import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "engine"))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from mlx_lm.utils import load_model
import mlx.core as mx
import compiled_decode

model, _ = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
t0 = time.time()
compiled_decode.warm_compile(model)
print(f"warm_compile: {time.time() - t0:.1f}s")
