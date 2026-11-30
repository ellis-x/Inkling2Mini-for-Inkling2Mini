# Excerpts from transformers 5.24.1 (Apache-2.0): how the original checkpoint tensors map onto the reference model.
# conversion_mapping.py, mapping["inkling2"] and mapping["inkling2_text"]:
        "inkling2": [
            WeightRenaming(source_patterns=r"model\.llm\.unembed\.", target_patterns=r"lm_head."),
            WeightConverter(
                source_patterns=r"lm_head\.weight",
                target_patterns=r"lm_head.weight",
                operations=[Inkling2UnpadVocab()],
            ),
            WeightRenaming(source_patterns=r"model\.llm\.", target_patterns=r"model.language_model."),
            WeightRenaming(source_patterns=r"model\.visual\.", target_patterns=r"model.vision_tower."),
            WeightRenaming(
                source_patterns=r"vision_tower\.backbone\.embeddings\.",
                target_patterns=r"vision_tower.embeddings.",
            ),
            WeightRenaming(
                source_patterns=r"vision_tower\.embeddings\.position_embedding",
                target_patterns=r"vision_tower.embeddings.position_embedding.weight",
            ),
            WeightRenaming(
                source_patterns=r"vision_tower\.backbone\.ln_pre\.",
                target_patterns=r"vision_tower.pre_layernorm.",
            ),
            WeightRenaming(
                source_patterns=r"vision_tower\.backbone\.layers\.",
                target_patterns=r"vision_tower.layers.",
            ),
            WeightRenaming(
                source_patterns=r"vision_tower\.proj_in\.",
                target_patterns=r"vision_tower.merger.linear_1.",
            ),
            WeightRenaming(
                source_patterns=r"vision_tower\.proj_out\.",
                target_patterns=r"vision_tower.merger.linear_2.",
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.ln_1\.", target_patterns=r"\1.layernorm_before."
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.ln_2\.", target_patterns=r"\1.layernorm_after."
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\.", target_patterns=r"\1.mlp.fc1."
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\.", target_patterns=r"\1.mlp.fc2."
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.ls_1\.gamma", target_patterns=r"\1.lambda_1"
            ),
            WeightRenaming(
                source_patterns=r"(vision_tower\.layers\.\d+)\.ls_2\.gamma", target_patterns=r"\1.lambda_2"
            ),
        ],
        "inkling2_text": [
            WeightRenaming(source_patterns=r"model\.llm\.unembed\.", target_patterns=r"lm_head."),
            WeightConverter(
                source_patterns=r"lm_head\.weight",
                target_patterns=r"lm_head.weight",
                operations=[Inkling2UnpadVocab()],
            ),
            WeightRenaming(source_patterns=r"model\.llm\.", target_patterns=r"model."),
            WeightRenaming(source_patterns=r"embed\.weight", target_patterns=r"embed_tokens.weight"),
            WeightRenaming(source_patterns=r"embed_norm\.", target_patterns=r"embed_tokens.embed_norm."),
            WeightConverter(
                source_patterns=r"mlp\.experts\.w13_weight",
                target_patterns=r"mlp.experts.gate_up_proj",
                operations=[Interleave(dim=1)],
            ),
            WeightConverter(
                source_patterns=r"mlp\.experts\.w13_weight_scale",
                target_patterns=r"mlp.experts.gate_up_proj_scale_inv",
                operations=[Interleave(dim=1)],
            ),
            WeightRenaming(source_patterns=r"mlp\.experts\.w2_weight", target_patterns=r"mlp.experts.down_proj"),
            WeightRenaming(
                source_patterns=r"mlp\.experts\.w2_weight_scale", target_patterns=r"mlp.experts.down_proj_scale_inv"
            ),
            WeightRenaming(source_patterns=r"mlp.gate.bias", target_patterns=r"mlp.gate.e_score_correction_bias"),
            WeightRenaming(source_patterns=r"\.attn\.", target_patterns=r".self_attn."),
            WeightRenaming(source_patterns=r"self_attn\.wq_du", target_patterns=r"self_attn.q_proj.linear"),
            WeightRenaming(source_patterns=r"self_attn\.wk_dv", target_patterns=r"self_attn.k_proj.linear"),
            WeightRenaming(source_patterns=r"self_attn\.wv_dv", target_patterns=r"self_attn.v_proj.linear"),
            WeightRenaming(source_patterns=r"self_attn\.k_sconv\.", target_patterns=r"self_attn.k_proj.sconv."),
            WeightRenaming(source_patterns=r"self_attn\.v_sconv\.", target_patterns=r"self_attn.v_proj.sconv."),
            WeightRenaming(
                source_patterns=r"self_attn\.rel_logits_proj\.", target_patterns=r"self_attn.relative_position_bias."
            ),
            WeightRenaming(
                source_patterns=r"self_attn\.wr_du", target_patterns=r"self_attn.relative_position_bias.linear"
            ),
            WeightRenaming(source_patterns=r"self_attn\.q_l2_clip\.", target_patterns=r"self_attn.q_proj.norm."),
            WeightRenaming(
                source_patterns=r"self_attn\.rel_l2_clip\.", target_patterns=r"self_attn.relative_position_bias.norm."
            ),
            WeightRenaming(source_patterns=r"self_attn\.wo_ud", target_patterns=r"self_attn.o_proj.linear"),
            WeightRenaming(source_patterns=r"self_attn\.gate_attn", target_patterns=r"self_attn.o_proj.gate_proj"),
            WeightRenaming(source_patterns=r"self_attn\.attn_sink_proj", target_patterns=r"self_attn.sink_proj"),
            WeightRenaming(source_patterns=r"attn_sconv\.", target_patterns=r"post_attention_convolution."),
            WeightRenaming(source_patterns=r"mlp_sconv\.", target_patterns=r"post_mlp_convolution."),
            WeightRenaming(source_patterns=r"(convolution|sconv)\.weight(?!_)", target_patterns=r"\1.conv1d.weight"),
            WeightRenaming(source_patterns=r"(convolution|sconv)\.static_w", target_patterns=r"\1.static_weight"),
            WeightRenaming(
                source_patterns=r"(convolution|sconv)\.weight_proj", target_patterns=r"\1.weight_proj.weight"
            ),
            WeightRenaming(source_patterns=r"mlp_norm", target_patterns=r"post_attention_layernorm"),
            WeightRenaming(source_patterns=r"attn_norm", target_patterns=r"input_layernorm"),
            WeightRenaming(source_patterns=r"(q|k|v)_input_norm", target_patterns=r"\1_input_layernorm"),
            Inkling2IndexOffsetWeightRename(
                source_patterns=r"attn_res\.attn_queries\.(\d+)",
                target_patterns=r"layers.\1.attention_input.query",
                offset=1,
            ),
            WeightRenaming(
                source_patterns=r"attn_res\.mlp_queries\.(\d+)", target_patterns=r"layers.\1.mlp_input.query"
            ),
            WeightRenaming(source_patterns=r"attn_res\.output_query", target_patterns=r"final_input.query"),
        ],
        "GPTNeoXForCausalLM": [
            WeightRenaming(source_patterns=r"^embed_out\.", target_patterns="lm_head."),
        ],
        "axk2": [

# conversion_mapping.py, the inkling2_loop additions:
    mapping["inkling2_loop"] = mapping["inkling2"].copy()
    # Temporary: the original Inkling2Loop checkpoints store NVFP4 and MXFP8 experts. They are dequantized on load and
    # replace the Inkling2 expert transforms, which keep MXFP8 experts quantized.
    inkling2_loop_experts = [
        WeightConverter(
            source_patterns=[
                r"mlp\.experts\.w13_weight",
                r"mlp\.experts\.w13_weight_scale",
                r"mlp\.experts\.w13_weight_amax",
                r"mlp\.experts\.w13_weight_outer_scale_denominator",
            ],
            target_patterns=r"mlp.experts.gate_up_proj",
            operations=[Inkling2LoopDequantizeExperts(), Interleave(dim=1)],
        ),
        WeightConverter(
            source_patterns=[
                r"mlp\.experts\.w2_weight",
                r"mlp\.experts\.w2_weight_scale",
                r"mlp\.experts\.w2_weight_amax",
                r"mlp\.experts\.w2_weight_outer_scale_denominator",
            ],
            target_patterns=r"mlp.experts.down_proj",
            operations=[Inkling2LoopDequantizeExperts()],
        ),
    ]
    inkling2_text = [
        transform
        for transform in mapping["inkling2_text"]
        if not transform._original_source_patterns[0].startswith(r"mlp\.experts\.w")
    ]
    mapping["inkling2_loop_text"] = [
        WeightRenaming(source_patterns=r"controllers\.attn\.", target_patterns=r"q_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.k\.", target_patterns=r"k_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.v\.", target_patterns=r"v_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.mlp\.", target_patterns=r"mlp_message_gate."),
        WeightRenaming(
            source_patterns=r"_message_gate\.down_weight", target_patterns=r"_message_gate.down_proj.weight"
        ),
        WeightRenaming(
            source_patterns=r"_message_gate\.gain_weight", target_patterns=r"_message_gate.message_gate_proj.weight"
        ),
        WeightRenaming(
            source_patterns=r"_message_gate\.forget_weight", target_patterns=r"_message_gate.forget_gate_proj.weight"
        ),
        # The original checkpoint stores two (2 * num_loop_layers, hidden_size) query parameters:
        # - middle_cycle_cross_pass_queries: the query and mlp queries of each loop layer
        # - middle_cycle_cross_pass_kv_queries: the key and value queries of each loop layer
        # We merge them into a single (num_loop_layers, 4, hidden_size) query param.
        WeightConverter(
            source_patterns=[r"middle_cycle_cross_pass_queries", r"middle_cycle_cross_pass_kv_queries"],
            target_patterns=r"message_input.query",
            operations=[Inkling2LoopMergeMessageQueries()],
        ),
        *inkling2_loop_experts,
    ] + inkling2_text

    for model_type, base_pattern in _MODEL_TO_CONVERSION_PATTERN.items():

# core_model_loading.py: Interleave, MergeModulelist
class Interleave(ConversionOps):
    """Deinterleaves a tensor along `dim` by splitting in two and transposing. Reshapes param back to its original size."""

    def __init__(self, dim: int = 0, inverse: bool = False):
        self.dim = dim
        self.inverse = inverse

    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor

        # Split into two in given dim and transpose to interleave along it
        shape = list(tensor.shape)
        if self.inverse:
            shape[self.dim : self.dim + 1] = [2, shape[self.dim] // 2]
        else:
            shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]

        tensor = tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        # can use the same dim and it will inverse it back
        return Interleave(self.dim, inverse=not self.inverse)


class MergeModulelist(ConversionOps):
    """
    Merge a list of tensors into a single tensor along the first dimension.
    We explicitly define this because for EP or TP you want to make sure you know what you are doing!

    """

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        input_size = len(input_dict)
        merged: dict[str, torch.Tensor] = {}
        for source_pattern in list(input_dict.keys()):
            # Immediately free the input dict, so that we do not keep many copies simultaneously - otherwise we have to
            # wait for this function to return to be able to clean-up, and if the size of the input_dict is larger than 1
            # (such as the MoEs' gate_proj/up_proj merging), we are wasting quite some memory
            tensors = input_dict.pop(source_pattern)
            target_pattern = self.get_target_pattern(input_size, source_pattern, target_patterns)
            # CompressedTensorsDequantize pre-allocates a stacked tensor to avoid holding N individual
            # decompressed tensors simultaneously.  Pass it through to skip the redundant copy
            # that torch.stack would otherwise make.
            if isinstance(tensors, torch.Tensor):
                merged[target_pattern] = tensors
            else:

# core_model_loading.py: Inkling2LoopDequantizeExperts, Inkling2LoopMergeMessageQueries, Inkling2UnpadVocab
class Inkling2LoopDequantizeExperts(ConversionOps):
    r"""
    Temporary op that dequantizes the NVFP4 and MXFP8 expert weights of the original Inkling2Loop checkpoints to the
    dtype of the model param, until these formats can be loaded quantized.

    - NVFP4 (`amax` present): two E2M1 codes per byte (even element in the low nibble), one float8 scale per 16 values
      and a per-expert factor `amax / outer_scale_denominator`.
    - MXFP8: float8 values with one power-of-two scale `2 ** (scale - 127)` per 32 values.
    """

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    EXPERTS_PER_CHUNK = 8

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kwargs):
        tensors = {key: value[0] if isinstance(value, list) else value for key, value in input_dict.items()}
        if len(tensors) == 1:
            return {target_patterns[0]: next(iter(tensors.values()))}
        weight, scale, amax, denominator = (tensors.get(pattern) for pattern in source_patterns)

        # Without a quantizer, the loader casts all sources to the param dtype, but don't rely on it
        try:
            dtype = model.get_parameter(full_layer_name).dtype
        except (AttributeError, TypeError):
            dtype = torch.bfloat16
        num_experts, rows = weight.shape[:2]
        columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        output = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
        if amax is not None:
            e2m1_values = torch.tensor(self.E2M1_VALUES, device=weight.device)
            byte = torch.arange(256, device=weight.device)
            byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
            expert_factor = amax.float() / denominator.float()
        for start in range(0, num_experts, self.EXPERTS_PER_CHUNK):
            experts = slice(start, start + self.EXPERTS_PER_CHUNK)
            block_scale = scale[experts].float()
            if amax is None:
                values = weight[experts].float().view(*block_scale.shape, 32)
                values = values * torch.exp2(block_scale - 127)[..., None]
            else:
                codes = weight[experts].to(torch.uint8).long()
                values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
                values = values * expert_factor[experts, None, None, None]
            output[experts] = values.reshape(-1, rows, columns).to(dtype)
        return {target_patterns[0]: output}

    @property
    def reverse_op(self) -> ConversionOps:
        return self


class Inkling2LoopMergeMessageQueries(ConversionOps):
    r"""
    Merges the message queries of the original Inkling2Loop checkpoints into one `(num_loop_layers, 4, hidden_size)`
    tensor, or splits them back with `inverse=True`. The checkpoints store them as two
    `(2 * num_loop_layers, hidden_size)` tensors: the query and MLP queries of each loop layer, then its key and value
    queries. The merged tensor holds the query, key, value and MLP queries of each loop layer, in that order.
    """

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if self.inverse:
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            queries = tensor[:, [0, 3]].flatten(0, 1)
            kv_queries = tensor[:, 1:3].flatten(0, 1)
            return {target_patterns[0]: queries.contiguous(), target_patterns[1]: kv_queries.contiguous()}

        queries, kv_queries = (input_dict[pattern] for pattern in source_patterns)
        queries = queries[0] if isinstance(queries, list) else queries
        kv_queries = kv_queries[0] if isinstance(kv_queries, list) else kv_queries
        # (num_loop_layers, 2, hidden_size): [query, mlp] and [key, value] of each loop layer
        queries = queries.unflatten(0, (-1, 2))
        kv_queries = kv_queries.unflatten(0, (-1, 2))
        return {target_patterns[0]: torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2LoopMergeMessageQueries(inverse=not self.inverse)


class Inkling2UnpadVocab(ConversionOps):
    r"""
    Drops the padded rows of the Inkling2 unembedding, which checkpoints store padded to `vocab_size`, keeping the first
    `unpadded_vocab_size` rows. With `inverse=True`, appends zero rows to pad it back to `vocab_size`.
    """

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(
        self, input_dict, source_patterns, target_patterns, config=None, model=None, full_layer_name=None, **kwargs
    ):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor
        text_config = config.get_text_config()
        if self.inverse:
            padding = tensor.new_zeros(text_config.vocab_size - tensor.shape[0], *tensor.shape[1:])
            tensor = torch.cat([tensor, padding], dim=0)
        else:
            dtype = model.get_parameter(full_layer_name).dtype
            tensor = tensor[: text_config.unpadded_vocab_size].to(dtype).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2UnpadVocab(inverse=not self.inverse)


