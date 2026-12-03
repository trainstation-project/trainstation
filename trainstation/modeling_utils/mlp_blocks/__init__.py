from typing import Annotated

from pydantic import Field

from trainstation.modeling_utils.mlp_blocks.mlp import (
    MLP,
    interleave_up_gate_tensor_for_mlp,
    split_up_gate_tensor_for_mlp,
)
from trainstation.modeling_utils.mlp_blocks.moe import MoE, ParameterizedExperts


MLPBlockConfig = Annotated[MLP.Config | MoE.Config, Field(discriminator="mlp_type")]
