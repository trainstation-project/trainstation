import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.modeling_utils import ConstantInit, Embedding, LMHead, NormalInit


def test_embedding_initializer() -> None:
    embedding = Embedding.Config(
        num_embeddings=1000, embedding_dim=64, weight_initializer=NormalInit.Config(std=0.02)
    )()
    assert abs(embedding.weight.std().item() - 0.02) < 0.002

    # the default initializer is PyTorch's initialization of nn.Embedding
    torch.manual_seed(0)
    default = nn.Embedding(1000, 64)
    torch.manual_seed(0)
    embedding = Embedding.Config(num_embeddings=1000, embedding_dim=64)()

    assert torch.equal(embedding.weight, default.weight)


def test_embedding_forward() -> None:
    embedding = Embedding.Config(num_embeddings=16, embedding_dim=8)()
    x = torch.randint(0, 16, (2, 3))

    assert torch.equal(embedding(x), embedding.weight[x])


def test_lm_head() -> None:
    config = LMHead.Config(num_embeddings=16, embedding_dim=8)
    lm_head = config()

    # calling the LM head's config builds the LM head, not the embedding it inherits from
    assert type(lm_head) is LMHead
    assert lm_head.weight.size() == (16, 8)

    x = torch.randn(2, 3, 8)
    assert torch.equal(lm_head(x), F.linear(x, lm_head.weight))


def test_embedding_efficient_initialization() -> None:
    config = Embedding.Config(num_embeddings=16, embedding_dim=8, weight_initializer=ConstantInit.Config(value=0.5))

    with torch.device("meta"):
        embedding = config()

    embedding = embedding.to_empty(device="cpu")
    embedding.reset_parameters()

    assert torch.equal(embedding.weight, torch.full((16, 8), 0.5))


def test_embedding_flops() -> None:
    # the embedding is a lookup, the LM head a matmul
    for backward in [False, True]:
        assert Embedding.Config(num_embeddings=32, embedding_dim=8).get_num_flops(16, backward=backward) == 0

    lm_head = LMHead.Config(num_embeddings=32, embedding_dim=8)
    assert lm_head.get_num_flops(16, backward=False) == 2 * 16 * 32 * 8
    assert lm_head.get_num_flops(16, backward=True) == 4 * 16 * 32 * 8
