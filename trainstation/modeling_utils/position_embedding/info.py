from dataclasses import dataclass

import torch

from trainstation.accelerator import Accelerator


# computed once (not in forward, the accelerator can't be detected in a compiled graph)
_POSITION_IDS_DTYPE = torch.int32 if Accelerator.get_accelerator() == Accelerator.trainium else torch.int64


@dataclass
class PositionInfo:
    position_ids: torch.Tensor | None = None
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None

    def reset_parameters(
        self,
        attention_mask: torch.Tensor | None,
        past_length: int,
        key_length: int,
        input_ids: torch.Tensor,
    ) -> None:
        if self.position_ids is not None:
            return

        dtype = _POSITION_IDS_DTYPE

        if attention_mask is not None and attention_mask.dim() == 2:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.to(dtype).cumsum(-1) - 1

            position_ids.masked_fill_(attention_mask == 0, 0)
            if past_length > 0:
                position_ids = position_ids[:, past_length:key_length:]
        else:
            # counted over the input ids (instead of `torch.arange`) so the position ids are distributed like them
            position_ids = torch.ones_like(input_ids, dtype=dtype).cumsum(-1) - 1 + past_length

        self.position_ids = position_ids
