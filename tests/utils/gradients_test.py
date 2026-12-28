import torch

from tests.helpers import distribute_like_fsdp, single_rank_data_parallel_mesh
from trainstation.utils import get_gradient_norm


def test_the_norm_of_the_gradients_together() -> None:
    torch.manual_seed(0)
    gradients = [torch.randn(4, 3), torch.randn(5)]
    expected = torch.cat([gradient.flatten() for gradient in gradients]).norm()

    torch.testing.assert_close(get_gradient_norm(gradients), expected)


def test_the_norm_of_distributed_gradients_is_a_tensor() -> None:
    torch.manual_seed(0)
    gradients = [torch.randn(4, 3), torch.randn(6, 2)]
    expected = torch.cat([gradient.flatten() for gradient in gradients]).norm()

    with single_rank_data_parallel_mesh() as mesh:
        norm = get_gradient_norm([distribute_like_fsdp(gradient, mesh) for gradient in gradients])

    # reduced across the ranks (a plain tensor, the same on every rank)
    assert type(norm) is torch.Tensor
    torch.testing.assert_close(norm, expected)
