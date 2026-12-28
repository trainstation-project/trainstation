import torch
from torch.distributed.tensor import DTensor


def get_gradient_norm(gradients: list[torch.Tensor]) -> torch.Tensor:
    """the norm of the gradients together (the 2-norm of the norm of every gradient)

    Args:
        gradients (list[torch.Tensor]): gradients, DTensors (like the gradients with FSDP) or tensors

    Returns:
        torch.Tensor: the norm, reduced across the ranks the DTensors are distributed on (the same on every rank)
    """

    norm = torch.nn.utils.get_total_norm(gradients, foreach=True)

    # the gradients are DTensors so this reduces the norm across the data parallel ranks
    if isinstance(norm, DTensor):
        norm = norm.full_tensor()

    return norm
