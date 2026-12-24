import pytest
from pydantic import ValidationError

from tests.arguments_test import _training_config
from tests.helpers import get_toy_transformer_config
from tests.modeling_utils.mlp_blocks.moe_test import _moe_config
from trainstation.arguments import (
    SaveArgs,
    TrainingArgs,
)
from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.logging_utils import set_logger
from trainstation.modeling_utils import (
    GLU,
    MLP,
    DepthwiseCausalConvolution,
    Embedding,
    LayerNorm,
    Linear,
    MoE,
    PNorm,
    PReLU,
    RMSNorm,
    SiLU,
    SoftplusDecayGate,
    Transformer,
)
from trainstation.modeling_utils.lm_head import LMHead


def test_temporary_argument_value_restores_on_exception() -> None:
    args = SaveArgs(save_path="checkpoints", save_interval=100)

    with args.temporary_argument_value("save_interval", 5):
        assert args.save_interval == 5

    assert args.save_interval == 100

    with pytest.raises(RuntimeError):
        with args.temporary_argument_value("save_interval", 5):
            raise RuntimeError

    assert args.save_interval == 100


def test_log_args(capsys: pytest.CaptureFixture) -> None:
    # set_logger replaces the root handlers (including pytest's caplog handler) with a stderr stream handler
    set_logger()
    TrainingArgs(**_training_config()).log_args()

    lines = capsys.readouterr().err.splitlines()

    assert lines[0].endswith("------------------------ arguments ------------------------")
    assert any(line.endswith("    save_interval ............................... 100") for line in lines)
    assert lines[-1].endswith("-------------------- end of arguments ---------------------")


def test_buildable_args_build_their_owner() -> None:
    class Component(Buildable):
        class Config(BuildableArgs):
            size: int

        def __init__(self, config: Config, scale: int) -> None:
            self.value = config.size * scale

    class SubComponent(Component):
        class Config(Component.Config):
            offset: int = 1

        def __init__(self, config: Config, scale: int) -> None:
            self.value = config.size * scale + config.offset

    assert Component.Config(size=2)(scale=3).value == 6
    # a subclassed config builds its own owner
    assert isinstance(SubComponent.Config(size=2)(scale=3), SubComponent)

    class Unowned(BuildableArgs):
        size: int

    # a config without an owner (a base config) needs a `type` naming a component
    with pytest.raises(ValidationError, match="`type` is needed"):
        Unowned(size=2)


def test_buildable_names_are_unique() -> None:
    def _define() -> type:
        class SameName(Buildable):
            class Config(BuildableArgs):
                pass

        return SameName

    # the same class can be defined again (the `type` of its config keeps picking it)
    _define()
    _define()

    with pytest.raises(ValueError, match="already a Buildable"):

        class SameName(Buildable):
            class Config(BuildableArgs):
                pass


def _transformer_config(**kwargs) -> Transformer.Config:
    config = get_toy_transformer_config(vocab_size=32)
    config.pop("model_type")
    return Transformer.Config(**{**config, **kwargs})


@pytest.mark.parametrize(
    "config",
    [
        Linear.Config(in_features=8, out_features=4),
        Linear.Config(in_features=8, out_features=4, bias=False),
        Embedding.Config(num_embeddings=10, embedding_dim=4),
        LMHead.Config(num_embeddings=10, embedding_dim=4),
        RMSNorm.Config(normalized_shape=8),
        RMSNorm.Config(normalized_shape=8, elementwise_affine=False),
        PNorm.Config(normalized_shape=8, p=2),
        LayerNorm.Config(normalized_shape=8),
        LayerNorm.Config(normalized_shape=8, bias=False),
        PReLU.Config(num_parameters=8),
        DepthwiseCausalConvolution.Config(hidden_size=8, kernel_size=4, activation=PReLU.Config(num_parameters=8)),
        DepthwiseCausalConvolution.Config(hidden_size=8, kernel_size=4, bias=False),
        SoftplusDecayGate.Config(output_size=4, projection=Linear.Config(in_features=8, out_features=4)),
        MLP.Config(
            up_projection=Linear.Config(in_features=8, out_features=32),
            down_projection=Linear.Config(in_features=16, out_features=8),
            activation=GLU.Config(activation=SiLU.Config()),
        ),
        MoE.Config(**_moe_config(bias=True)).with_inferred(layer_idx=0),
        _transformer_config(),
        _transformer_config(lm_head=LMHead.Config(num_embeddings=32, embedding_dim=16)),
    ],
    ids=lambda config: type(config).__qualname__,
)
def test_config_counts_the_parameters_of_its_component(config: BuildableArgs) -> None:
    assert config.get_num_parameters(active=False) == sum(parameter.numel() for parameter in config().parameters())


@pytest.mark.parametrize("backward", [False, True])
def test_config_counts_the_flops_of_its_children(backward: bool) -> None:
    up_projection = Linear.Config(in_features=8, out_features=32)
    down_projection = Linear.Config(in_features=16, out_features=8)
    mlp = MLP.Config(
        up_projection=up_projection, down_projection=down_projection, activation=GLU.Config(activation=SiLU.Config())
    )

    # the activation does no matmul
    assert mlp.get_num_flops(16, backward=backward) == (
        up_projection.get_num_flops(16, backward=backward) + down_projection.get_num_flops(16, backward=backward)
    )
    # nor does a config without children
    assert RMSNorm.Config(normalized_shape=8).get_num_flops(16, backward=backward) == 0
