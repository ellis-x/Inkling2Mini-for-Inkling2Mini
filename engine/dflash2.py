"""Greedy DFlash2 facade over the vendored Inkling-2 target model (mlx_lm backend).

The facade presents a minimal stand-in to the mlx_vlm DFlash2 machinery:
- ``.config``  — shim mirroring the target's text config (with
  ``num_layer_visits`` = 48, the number of target layer visits, since the
  checkpoint's ``target_layer_ids`` are visit indices and one of them is the
  post-final-norm state at visit 48),
- ``.lm_head`` — the target's own lm_head (full 201024-row vocab),
- ``.model``   — a view exposing the raw embedding (``embed_tokens``); the
  draft must borrow the target's embedding WITHOUT the target's embed_norm,
- ``.rollback_speculative_cache`` — delegated to mlx_vlm so the verify falls
  back to the shared cache-transaction path, and a ``__call__`` returning a
  namespace with ``.logits`` / ``.hidden_states`` / ``.gdn_states``.

Verification is exact-greedy, so the emitted tokens are identical to the
target model's greedy decoding (provided the L>1 verify forward agrees with
the one-token path on the dev prompt — measured in the session report).
"""
import mlx.core as mx

from mlx_vlm.models.inkling2.config import LoopConfig
from mlx_vlm.speculative.cache_state import (
    rollback_speculative_cache as _rollback_speculative_cache,
    start_speculative_cache,
)


class _Output:
    __slots__ = ("logits", "hidden_states", "gdn_states")

    def __init__(self, logits=None, hidden_states=None, gdn_states=None):
        self.logits = logits
        self.hidden_states = hidden_states
        self.gdn_states = gdn_states


class DFlash2Target:
    def __init__(self, model):
        self._model = model
        text = model.args.text
        loops = text.loop_config or {}
        self.config = _TextConfigShim(
            model_type="inkling2_loop_text",
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
            num_hidden_layers=text.num_hidden_layers,
            num_layer_visits=len(model.model.language_model.layer_visits),
            loop_config=LoopConfig(
                core_start=loops.get("core_start", 0),
                core_end=loops.get("core_end", 0),
                num_passes=loops.get("num_passes", 1),
                gate_rank=loops.get("gate_rank", 64),
                is_varloop=loops.get("is_varloop", False),
            ),
            final_logit_softcapping=text.final_logit_softcapping,
            unpadded_vocab_size=text.unpadded_vocab_size,
        )
        self.lm_head = model.lm_head
        text_model = model.model.language_model
        self.model = _ModelView(embed_tokens=text_model.embed_tokens)
        self._text_model = text_model
        self._lm_head_dim = text.hidden_size

    def rollback_speculative_cache(self, caches, transaction, accepted, block_size):
        return _rollback_speculative_cache(caches, transaction, accepted, block_size)

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        capture_layer_ids=None,
        speculative_verify=False,
        logits_last=False,
    ):
        text_model = self._text_model
        if capture_layer_ids is None and not speculative_verify:
            logits = self._model(
                inputs, cache=cache, input_embeddings=input_embeddings
            )
            return _Output(logits=logits)

        transaction = None
        if speculative_verify:
            transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            embs = (
                input_embeddings
                if input_embeddings is not None
                else text_model.embed(inputs)
            )
            h, captures = text_model(
                inputs,
                cache=cache,
                input_embeddings=embs,
                skip_final_norm=True,
                capture_layer_ids=capture_layer_ids,
                speculative_verify=speculative_verify,
            )
            ids = list(capture_layer_ids or [])
            hidden_states = [captures[i] for i in ids]
            # Same logits path as the target Model.__call__ (norm + lm_head +
            # softcap + unpadded vocab slice), restricted to the last row
            # when ``logits_last`` is set so large prefills avoid the full
            # (batch, prompt_len, vocab) allocation.
            if logits_last:
                normalized = text_model.norm(h[:, -1:, :]).astype(h.dtype)
                logits = self._softcap(self.lm_head(normalized))
            else:
                normalized = text_model.norm(h).astype(h.dtype)
                logits = self._softcap(self.lm_head(normalized))
        except BaseException:
            if transaction is not None:
                transaction.abort()
            raise
        return _Output(
            logits=logits, hidden_states=hidden_states, gdn_states=transaction
        )

    def _softcap(self, logits):
        softcap = self.config.final_logit_softcapping
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        return logits[..., : self.config.unpadded_vocab_size]


class _TextConfigShim:
    """Minimal stand-in for mlx_vlm's text config in target validation."""

    def __init__(self, **kwargs):
        self.model_type = kwargs["model_type"]
        self.hidden_size = kwargs["hidden_size"]
        self.vocab_size = kwargs["vocab_size"]
        self.num_hidden_layers = kwargs["num_hidden_layers"]
        self.num_layer_visits = kwargs["num_layer_visits"]
        self.loop_config = kwargs["loop_config"]
        self.final_logit_softcapping = kwargs["final_logit_softcapping"]
        self.unpadded_vocab_size = kwargs["unpadded_vocab_size"]


class _ModelView:
    """Mirror of the target model's raw-embedding view used by the drafter."""

    def __init__(self, embed_tokens):
        self.embed_tokens = embed_tokens
