from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import PrivateAttr

from trainstation.config_utils import BuildableArgs
from trainstation.generation_cache import GenerationCache
from trainstation.metrics import ExtraMetrics, get_extra_metrics, reset_extra_metrics
from trainstation.modeling_utils.attention_mask_info import AttentionMaskInfo, resolve_attention_and_position_info
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.embedding import ParameterizedEmbedding
from trainstation.modeling_utils.init_utils import InitContext
from trainstation.modeling_utils.lm_head import LMHead
from trainstation.modeling_utils.mlp_blocks import MLP, MoE
from trainstation.modeling_utils.normalization import Normalization
from trainstation.modeling_utils.position_embedding import PositionInfo, RoPE, YaRNScaledRoPE
from trainstation.modeling_utils.sequence_mixer_blocks import SoftmaxAttention


@dataclass
class CausalLMOutputWithPast:
    loss: torch.Tensor | None = None
    extra_metrics: ExtraMetrics | None = None
    logits: torch.Tensor | None = None
    cache_params: tuple[tuple[torch.Tensor]] | None = None
    last_hidden_state: torch.Tensor | None = None


class TransformerBlock(BaseModule):
    class Config(BuildableArgs):
        # pre-norm of the sequence mixer and the sequence mixer
        sequence_mixer_norm: Normalization.Config
        sequence_mixer: SoftmaxAttention.Config
        # pre-norm of the MLP block and the MLP block (an MLP or a MoE)
        mlp_block_norm: Normalization.Config
        # the `type` key picks the block in the data
        mlp_block: MLP.Config | MoE.Config
        # multiplier of the sequence mixer and MLP block outputs before they are added to the residual
        m_residual: float | None = None
        # index of the layer (inferred by the Transformer, the config can be shared by every block)
        _layer_idx: int | None = PrivateAttr(None)

        def model_post_init(self, __context: Any) -> None:
            hidden_size = self.get_hidden_size()

            assert (
                self.sequence_mixer_norm.normalized_shape == hidden_size
            ), "sequence_mixer_norm should be of the sequence mixer's input size"
            assert (
                self.mlp_block_norm.normalized_shape == hidden_size
            ), "mlp_block_norm should be of the sequence mixer's input size"

            mlp_block_input_size = (
                self.mlp_block.router.in_features
                if isinstance(self.mlp_block, MoE.Config)
                else self.mlp_block.up_projection.in_features
            )
            assert mlp_block_input_size == hidden_size, "the mlp_block should take the sequence mixer's input size"

        def resolve(self, context: InitContext) -> TransformerBlock.Config:
            return self.model_copy(
                update=dict(
                    sequence_mixer_norm=self.sequence_mixer_norm.resolve(context),
                    sequence_mixer=self.sequence_mixer.resolve(context),
                    mlp_block_norm=self.mlp_block_norm.resolve(context),
                    mlp_block=self.mlp_block.resolve(context),
                )
            )

        def get_hidden_size(self) -> int:
            return self.sequence_mixer.input_projection.in_features

    def __init__(self, config: Config) -> TransformerBlock:
        super().__init__()

        self.config = config
        self.layer_idx = config._layer_idx
        self.m_residual = config.m_residual

        self.sequence_mixer_norm = config.sequence_mixer_norm()
        # the layer index picks the layer's state in the generation cache
        self.sequence_mixer = config.sequence_mixer.with_inferred(layer_idx=self.layer_idx)()
        self.mlp_block_norm = config.mlp_block_norm()
        # the layer index names the router metrics of a MoE
        self.mlp_block = (
            config.mlp_block.with_inferred(layer_idx=self.layer_idx)()
            if isinstance(config.mlp_block, MoE.Config)
            else config.mlp_block()
        )

    def forward(
        self,
        x: torch.Tensor,
        cache_params: GenerationCache | None = None,
        attention_mask_info: AttentionMaskInfo | None = None,
        position_info: PositionInfo | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input of shape (batch_size, sequence_length, hidden_size)
            cache_params (GenerationCache | None): generation cache, updated in place
            attention_mask_info (AttentionMaskInfo | None): padding mask
            position_info (PositionInfo | None): position ids and the RoPE cos / sin

        Returns:
            torch.Tensor: output of shape (batch_size, sequence_length, hidden_size)
        """

        r = x
        x = self.sequence_mixer_norm(x)
        x = self.sequence_mixer(
            x, cache_params=cache_params, attention_mask_info=attention_mask_info, position_info=position_info
        )

        if self.m_residual is not None:
            x = x * self.m_residual

        x = x + r

        r = x
        x = self.mlp_block_norm(x)
        x = self.mlp_block(x)

        if self.m_residual is not None:
            x = x * self.m_residual

        x = x + r

        return x


class Transformer(BaseModule):
    class Config(BuildableArgs):
        # token embedding
        embedding: ParameterizedEmbedding.Config
        # learned absolute position embedding, None to have none (with RoPE in the attention for example)
        position_embedding: ParameterizedEmbedding.Config | None = None
        embedding_dropout: Dropout.Config = Dropout.Config()
        # multiplier of the embedding output
        m_emb: float | None = None
        blocks: list[TransformerBlock.Config]
        # norm of the last block's output
        norm: Normalization.Config
        # None ties the LM head to the token embedding
        lm_head: LMHead.Config | None = None
        # the logits are divided by `m_width`
        m_width: float | None = None
        # positions the RoPE cos / sin are precomputed for, longer sequences grow the cache
        max_position_embeddings: int = 4096
        # needed when an attention uses RoPE
        rope_theta: float | None = None
        # YaRN scaling of RoPE: `factor` and `original_max_position_embeddings`
        rope_scaling: dict | None = None

        def model_post_init(self, __context: Any) -> None:
            vocab_size = self.embedding.num_embeddings
            hidden_size = self.embedding.embedding_dim

            assert len(self.blocks) > 0, "the transformer needs a block"

            for i, block in enumerate(self.blocks):
                assert block.get_hidden_size() == hidden_size, f"block {i} should take the embedding size"

            assert self.norm.normalized_shape == hidden_size, "norm should be of the embedding size"

            if self.position_embedding is not None:
                assert (
                    self.position_embedding.embedding_dim == hidden_size
                ), "position_embedding should be of the embedding size"

            if self.lm_head is not None:
                assert self.lm_head.num_embeddings == vocab_size, "lm_head should output the vocabulary"
                assert self.lm_head.embedding_dim == hidden_size, "lm_head should take the embedding size"

            rope_head_dims = {
                block.sequence_mixer.get_head_dim() for block in self.blocks if block.sequence_mixer.use_rope
            }

            if len(rope_head_dims) > 0:
                assert self.rope_theta is not None, "rope_theta is needed since an attention uses RoPE"
                assert len(rope_head_dims) == 1, "every attention using RoPE should have the same head_dim"

            if self.rope_scaling is not None:
                assert set(self.rope_scaling) == {
                    "factor",
                    "original_max_position_embeddings",
                }, "rope_scaling should have `factor` and `original_max_position_embeddings`"

        def resolve(self, context: InitContext) -> Transformer.Config:
            return self.model_copy(
                update=dict(
                    embedding=self.embedding.resolve(context),
                    position_embedding=(
                        None if self.position_embedding is None else self.position_embedding.resolve(context)
                    ),
                    blocks=[block.resolve(context) for block in self.blocks],
                    norm=self.norm.resolve(context),
                    lm_head=None if self.lm_head is None else self.lm_head.resolve(context),
                )
            )

        def get_rope_dim(self) -> int | None:
            for block in self.blocks:
                if block.sequence_mixer.use_rope:
                    return block.sequence_mixer.get_head_dim()

            return None

    def __init__(self, config: Config) -> Transformer:
        super().__init__()

        self.config = config
        self.m_emb = config.m_emb
        self.m_width = config.m_width

        # the initializers are resolved with the values of the model, the modules are built from the resolved config
        # (`self.config` stays as given, like in a saved checkpoint)
        config = config.resolve(InitContext(num_layers=len(config.blocks), m_width=config.m_width))

        self.embedding = config.embedding()
        if config.position_embedding is not None:
            self.position_embedding = config.position_embedding()

        self.embedding_dropout = config.embedding_dropout()

        self.blocks = nn.ModuleList([block.with_inferred(layer_idx=i)() for i, block in enumerate(config.blocks)])
        self.norm = config.norm()

        if config.lm_head is not None:
            self.lm_head = config.lm_head()

        rope_dim = config.get_rope_dim()
        if rope_dim is not None:
            if config.rope_scaling is None:
                self.rope = RoPE.Config(
                    head_dim=rope_dim, max_position_embeddings=config.max_position_embeddings, base=config.rope_theta
                )()
            else:
                self.rope = YaRNScaledRoPE.Config(
                    head_dim=rope_dim,
                    max_position_embeddings=config.max_position_embeddings,
                    base=config.rope_theta,
                    scale=config.rope_scaling["factor"],
                    original_max_position_embeddings=config.rope_scaling["original_max_position_embeddings"],
                )()

    def get_num_flops_per_token(self, sequence_length: int) -> int:
        """training FLOPs per token, with torchtitan's (and PaLM's) MFU convention: 6 times the parameters every
        token goes through in matmuls (forward and backward) plus the attention's matmuls, the causal sparsity of the
        attention and any recomputation are not counted

        Args:
            sequence_length (int): number of tokens attended to

        Returns:
            int: FLOPs per token
        """

        # the embedding lookups aren't matmuls, unless the LM head is tied to the token embedding
        not_matmul = set()
        if self.config.lm_head is not None:
            not_matmul.add(id(self.embedding.weight))
        if self.config.position_embedding is not None:
            not_matmul.add(id(self.position_embedding.weight))

        # a token goes through `num_experts_per_tok` of the experts
        active_fraction = {}
        for module in self.modules():
            if isinstance(module, MoE):
                fraction = module.config.num_experts_per_tok / module.config.router.out_features
                for experts in [module.up_projection, module.down_projection]:
                    active_fraction.update({id(parameter): fraction for parameter in experts.parameters()})

        num_active_parameters = sum(
            parameter.numel() * active_fraction.get(id(parameter), 1)
            for parameter in self.parameters()
            if id(parameter) not in not_matmul
        )

        # q @ k^T and the attention weights @ v for every head, multiply-adds (2) in forward and backward (3)
        attention_flops = sum(
            6 * block.sequence_mixer.num_attention_heads * 2 * block.sequence_mixer.get_head_dim() * sequence_length
            for block in self.config.blocks
        )

        return int(6 * num_active_parameters + attention_flops)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_params: GenerationCache | None = None,
        attention_mask_info: AttentionMaskInfo | None = None,
        position_info: PositionInfo | None = None,
        compute_logits: bool = True,
    ) -> CausalLMOutputWithPast:
        """
        Args:
            input_ids (torch.Tensor): token ids of shape (batch_size, sequence_length)
            cache_params (GenerationCache | None): generation cache, updated in place
            attention_mask_info (AttentionMaskInfo | None): padding mask of shape (batch_size, key_length)
            position_info (PositionInfo | None): position ids, computed from the padding mask and the cache if None
            compute_logits (bool): whether to apply the LM head, training doesn't (the loss applies it to chunks of
                tokens, see `get_autoregressive_language_modeling_loss`)

        Returns:
            CausalLMOutputWithPast: logits of shape (batch_size, sequence_length, vocab_size) (None without
                `compute_logits`), the input of the LM head of shape (batch_size, sequence_length, hidden_size) as the
                last hidden state, the cache and the extra metrics (the MoE losses)
        """

        attention_mask_info, position_info = resolve_attention_and_position_info(attention_mask_info, position_info)

        reset_extra_metrics()

        past_length = 0 if cache_params is None else cache_params.get_seq_length()
        query_length = input_ids.size(1)
        key_length = past_length + query_length

        position_info.reset_parameters(
            attention_mask=attention_mask_info.attention_mask,
            past_length=past_length,
            query_length=query_length,
            key_length=key_length,
            device=input_ids.device,
        )

        x = self.embedding(input_ids)

        if self.config.position_embedding is not None:
            x = x + self.position_embedding(position_info.position_ids)

        x = self.embedding_dropout(x)

        if self.m_emb is not None:
            x = x * self.m_emb

        if hasattr(self, "rope"):
            cos, sin = self.rope(key_length)
            position_info.rope_cos_sin = (cos[position_info.position_ids], sin[position_info.position_ids])

        for block in self.blocks:
            x = block(
                x, cache_params=cache_params, attention_mask_info=attention_mask_info, position_info=position_info
            )

        x = self.norm(x)

        # dividing the input of the LM head by `m_width` divides the logits by it
        if self.m_width is not None:
            x = x / self.m_width

        logits = None
        if compute_logits:
            # a tied LM head is the token embedding's weight
            logits = F.linear(x, self.embedding.weight) if self.config.lm_head is None else self.lm_head(x)

        return CausalLMOutputWithPast(
            logits=logits, cache_params=cache_params, extra_metrics=get_extra_metrics(), last_hidden_state=x
        )

    def get_lm_head_weight(self) -> torch.Tensor:
        """weight of the LM head (the token embedding's with a tied LM head), with FSDP it is only gathered from the
        model's forward till its backward"""

        return self.embedding.weight if self.config.lm_head is None else self.lm_head.weight
