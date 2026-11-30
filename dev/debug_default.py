#!/Users/Shared/inkling2/py/bin/python
import json, os, sys
from pathlib import Path
import mlx.core as mx
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "engine" / "vendor"))
sys.path.insert(0, str(HERE / "engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from mlx_lm.utils import load_model
model, _config = load_model(Path("/Users/Shared/inkling2/model-stage"))
model.eval()
from client import jl, ROOT
p = jl(ROOT / "dev/speed_prompts.jsonl")[0]
toks = list(p["tokens"])
# replicate default path
cache = model.make_cache()
tokens = mx.array(toks, dtype=mx.int32)[None]
hidden = model.model.language_model(tokens, cache=cache)
last = hidden[:, -1:, :]
logits = model.lm_head(last)
text = model.args.text
logits = logits.astype(mx.float32)
logits = mx.tanh(logits / text.final_logit_softcapping) * text.final_logit_softcapping
logits = logits[..., : text.unpadded_vocab_size]
first = int(mx.argmax(logits[0, -1]).item())
print("default-path first token:", first, flush=True)
