from typing import Annotated

from pydantic import Field

from trainstation.modeling_utils.normalization.layernorm import LayerNorm
from trainstation.modeling_utils.normalization.p_norm import PNorm
from trainstation.modeling_utils.normalization.rmsnorm import RMSNorm


NormalizationConfig = Annotated[
    LayerNorm.Config | RMSNorm.Config | PNorm.Config, Field(discriminator="normalization_type")
]
