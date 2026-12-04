import pytest
from pydantic import ValidationError

from tests.arguments_test import _training_config
from trainstation.arguments import (
    SaveArgs,
    TrainingArgs,
)
from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.logging_utils import set_logger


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
