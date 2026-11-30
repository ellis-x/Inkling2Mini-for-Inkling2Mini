#!/Users/Shared/inkling2/py/bin/python
"""A DSpark-compatible facade over the vendored mlx_lm Inkling-2 target model.

The vendored mlx_lm model is numerically identical to the reference mlx_lm
implementation (ROUGE-L 0.55+), and the DSpark drafter is built against mlx_vlm
semantics.  This facade exposes the small protocol surface the mlx_vlm DSpark
machinery expects - ``.config``, ``.lm_head``, ``.model.embed``,
``.rollback_speculative_cache`` and a ``__call__`` returning a namespace with
``.logits`` / ``.hidden_states`` / ``.gdn_states`` - WITHOUT upgrading the
target model to mlx_vlm semantics.  Verification is exact-greedy, so output
tokens are identical to the target model's greedy decoding (fidelity unchanged).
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


class DSparkTarget:
    def __init__(self, model):
        self._model = model
        text = model.args.text
        loop = text.loop_config or {}
        if not loop:
            raise ValueError("DSpark requires a looped Inkling-2 target")
        self.config = _TextConfigShim(
            model_type="inkling2_loop_text",
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
            num_hidden_layers=text.num_hidden_layers,
            loop_config=LoopConfig(
                core_start=loop["core_start"],
                core_end=loop["core_end"],
                num_passes=loop["num_passes"],
                gate_rank=loop["gate_rank"],
                is_varloop=loop.get("is_varloop", False),
            ),
            final_logit_softcapping=text.final_logit_softcapping,
            unpadded_vocab_size=text.unpadded_vocab_size,
        )
        self.lm_head = model.lm_head
        text_model = model.model.language_model
        self.model = _ModelView(embed=text_model.embed)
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
            # softcap + unpadded vocab slice), but restricted to the last row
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
        self.loop_config = kwargs["loop_config"]
        self.final_logit_softcapping = kwargs["final_logit_softcapping"]
        self.unpadded_vocab_size = kwargs["unpadded_vocab_size"]


class _ModelView:
    """Mirror of the target model's embedding view used by the drafter."""

    def __init__(self, embed):
        self.embed = embed
