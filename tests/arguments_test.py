import logging
import sys
from copy import deepcopy

import pytest
from pydantic import ValidationError

from trainstation.arguments import (
    Buildable,
    BuildableArgs,
    DatasetArgs,
    DistributedArgs,
    KernelArgs,
    LoadArgs,
    LRSchedulerArgs,
    MixedPrecisionArgs,
    ModelArgs,
    OptimizerArgs,
    ParamsGroup,
    SaveArgs,
    TrainingArgs,
    TrainingParameters,
    UnshardingArgs,
    WandBArgs,
    ZeroTopologyArgs,
    get_args,
)
from trainstation.enums import Kernel, LRDecaySchedule
from trainstation.logging_utils import set_logger


_PARAM_GROUPS = [{"name": "no_weight_decay", "patterns": ["*.bias"], "params_group_kwargs": {"weight_decay": 0}}]

_TRAINING_CONFIG = {
    "model_args": {"pretrained_config": {"model_type": "gpt_base"}},
    "optimizer_args": {"param_groups": _PARAM_GROUPS},
    "datasets": [{"class_name": "MegatronDataset"}],
    "save_args": {"save_path": "checkpoints", "save_interval": 100},
    "training_parameters": {
        "num_training_steps": 1000,
        "eval_interval": 100,
        "micro_batch_size": 4,
        "gradient_accumulation_steps": 2,
    },
}


def _training_config(**overrides) -> dict:
    config = deepcopy(_TRAINING_CONFIG)
    config.update(overrides)
    return config


def _raises(match: str):
    # pydantic wraps errors raised in model_post_init (including assertions) in a ValidationError
    return pytest.raises(ValidationError, match=match)


# TrainingArgs


def test_minimal_training_config() -> None:
    args = TrainingArgs(**_training_config())

    assert args.random_args.seed == 42
    assert args.lr_scheduler_args.lr_decay_style == LRDecaySchedule.cosine
    assert args.mixed_precision_args.dtype == "fp32"
    assert args.distributed_args.stage == 3
    assert args.optimizer_args[0].param_groups[0].patterns == ["*.bias"]


def test_to_dict_roundtrip() -> None:
    args = TrainingArgs(**_training_config(kernel_args={"kernels": ["rmsnorm"]}))
    config = args.to_dict()

    # enums are serialized to their values
    assert config["lr_scheduler_args"]["lr_decay_style"] == "cosine"
    assert config["kernel_args"]["kernels"] == ["rmsnorm"]
    assert TrainingArgs(**config) == args


@pytest.mark.parametrize(
    "removed_field",
    [
        {"tuning_args": {"tuning_method": "pretraining"}},
        {"teacher_args": {"model_name": "teacher", "kl_divergence_method": "forward"}},
    ],
    ids=["tuning_args", "teacher_args"],
)
def test_removed_training_fields_are_rejected(removed_field: dict) -> None:
    with _raises("Extra inputs are not permitted"):
        TrainingArgs(**_training_config(**removed_field))


@pytest.mark.parametrize("field", ["input_format", "output_format", "data_name"])
def test_removed_dataset_fields_are_rejected(field: str) -> None:
    with _raises("Extra inputs are not permitted"):
        DatasetArgs(class_name="MegatronDataset", **{field: "x"})


@pytest.mark.parametrize("field", ["model_args", "optimizer_args", "save_args"])
def test_training_required_fields(field: str) -> None:
    config = _training_config()
    del config[field]

    with _raises(f"{field} cannot be None"):
        TrainingArgs(**config)


def test_training_requires_datasets() -> None:
    with _raises("datasets cannot be an empty list"):
        TrainingArgs(**_training_config(datasets=[]))


def test_pipeline_parallel_rejects_eval_during_training() -> None:
    config = _training_config(
        distributed_args={"num_pipeline_stages": 2, "pipeline_parallel_schedule": "1F1B"},
    )

    # NotImplementedError isn't wrapped in a ValidationError by pydantic
    with pytest.raises(NotImplementedError, match="evaluation is not supported with pipeline parallel"):
        TrainingArgs(**config)

    config["training_parameters"]["eval_during_training"] = False
    TrainingArgs(**config)


def test_single_optimizer_args_is_wrapped_in_a_list() -> None:
    args = TrainingArgs(**_training_config())

    assert len(args.optimizer_args) == 1
    assert args.optimizer_args[0].param_groups[0].patterns == ["*.bias"]


def test_multiple_optimizers() -> None:
    config = _training_config()
    config["optimizer_args"] = [
        {
            "class_name": "TorchSGD",
            "class_args": {"lr": 0.1},
            "param_groups": [{"name": "w", "patterns": ["*.weight"]}],
        },
        {"class_name": "TorchAdamW", "param_groups": [{"name": "normal", "patterns": ["*"]}]},
    ]
    args = TrainingArgs(**config)

    assert [optimizer_args.class_name for optimizer_args in args.optimizer_args] == ["TorchSGD", "TorchAdamW"]
    assert args.optimizer_args[0].class_args == {"lr": 0.1}


def test_optimizer_args_cannot_be_empty() -> None:
    config = _training_config()
    config["optimizer_args"] = []

    with _raises("optimizer_args cannot be an empty list"):
        TrainingArgs(**config)


# ModelArgs


def test_model_args_need_model_name_or_pretrained_config() -> None:
    ModelArgs(model_name="gpt2")
    ModelArgs(pretrained_config={})

    with _raises("pretrained_config cannot be None"):
        ModelArgs()

    with _raises("pretrained_config shouldn't be specified with model_name"):
        ModelArgs(model_name="gpt2", pretrained_config={})


def test_efficient_initialization_unsupported_with_hf_models() -> None:
    ModelArgs(pretrained_config={}, efficient_initialization=True)

    with _raises("efficient_initialization is not supported with HF models"):
        ModelArgs(model_name="gpt2", efficient_initialization=True)


# TrainingParameters


def test_training_parameters_required_fields() -> None:
    with _raises("num_training_steps cannot be None"):
        TrainingParameters(eval_during_training=False, global_batch_size=8, gradient_accumulation_steps=1)

    with _raises("eval_interval cannot be None"):
        TrainingParameters(num_training_steps=10, global_batch_size=8, gradient_accumulation_steps=1)

    TrainingParameters(
        num_training_steps=10, eval_during_training=False, global_batch_size=8, gradient_accumulation_steps=1
    )


@pytest.mark.parametrize(
    "batch_args, missing",
    [
        ({"global_batch_size": 8}, "gradient_accumulation_steps"),
        ({"gradient_accumulation_steps": 2}, "global_batch_size"),
        ({"micro_batch_size": 2}, "global_batch_size"),
    ],
)
def test_training_parameters_need_two_batch_sizes(batch_args: dict, missing: str) -> None:
    with _raises(f"{missing} cannot be None"):
        TrainingParameters(num_training_steps=10, eval_during_training=False, **batch_args)


@pytest.mark.parametrize(
    "batch_args, expected",
    [
        ({"global_batch_size": 32, "gradient_accumulation_steps": 2}, (4, 2, 32)),
        ({"global_batch_size": 32, "micro_batch_size": 2}, (2, 4, 32)),
        ({"micro_batch_size": 2, "gradient_accumulation_steps": 4}, (2, 4, 32)),
        ({"micro_batch_size": 2, "gradient_accumulation_steps": 4, "global_batch_size": 32}, (2, 4, 32)),
    ],
    ids=["infer-micro", "infer-accumulation", "infer-global", "all-consistent"],
)
def test_reset_training_parameters(batch_args: dict, expected: tuple[int, int, int]) -> None:
    params = TrainingParameters(num_training_steps=10, eval_during_training=False, **batch_args)
    params.reset_training_parameters(data_loading_world_size=4)

    assert (params.micro_batch_size, params.gradient_accumulation_steps, params.global_batch_size) == expected


def test_reset_training_parameters_rejects_inconsistent_sizes() -> None:
    params = TrainingParameters(
        num_training_steps=10,
        eval_during_training=False,
        micro_batch_size=2,
        gradient_accumulation_steps=4,
        global_batch_size=64,
    )

    with pytest.raises(AssertionError):
        params.reset_training_parameters(data_loading_world_size=4)


def test_reset_training_parameters_rejects_indivisible_global_batch_size() -> None:
    params = TrainingParameters(
        num_training_steps=10, eval_during_training=False, global_batch_size=30, gradient_accumulation_steps=2
    )

    with pytest.raises(AssertionError):
        params.reset_training_parameters(data_loading_world_size=4)


# SaveArgs / LoadArgs


def test_save_args_required_fields() -> None:
    with _raises("save_interval cannot be None"):
        SaveArgs(save_path="checkpoints")

    with _raises("save_path cannot be None"):
        SaveArgs(save_interval=100)


def test_load_args() -> None:
    LoadArgs(load_path="checkpoints")
    LoadArgs(load_path="checkpoints", load_optimizer=False, load_lr_scheduler=False)

    with _raises("load_path cannot be None"):
        LoadArgs()

    with _raises("lr_scheduler loading doesn't make sense if you aren't loading optimizer"):
        LoadArgs(load_path="checkpoints", load_optimizer=False)

    with _raises("resume learning rate needs to be True when reloading LR scheduler"):
        LoadArgs(load_path="checkpoints", resume_learning_rate=False)


# DatasetArgs


def test_dataset_args() -> None:
    DatasetArgs(class_name="MegatronDataset", data_sampling_ratio=1)

    with _raises("dataset class_name cannot be None"):
        DatasetArgs()

    with _raises("data_sampling_ratio should be a positive integer"):
        DatasetArgs(class_name="MegatronDataset", data_sampling_ratio=0)


# OptimizerArgs / ParamsGroup


def test_params_group_needs_module_matches_or_patterns() -> None:
    ParamsGroup(name="a", patterns=["*.bias"])
    ParamsGroup(name="b", module_matches=[{"class_name": "MLP", "parameter_names": ["weight"]}])

    with _raises("atleast one of module_matches or patterns should be passed"):
        ParamsGroup(name="c")


def test_optimizer_param_groups_are_required() -> None:
    with _raises("param_groups"):
        OptimizerArgs()


def test_optimizer_param_groups_from_yaml_path(tmp_path) -> None:
    path = tmp_path / "param_groups.yml"
    path.write_text(
        "- name: no_weight_decay\n  patterns: ['*.bias', '*norm*']\n  params_group_kwargs:\n    weight_decay: 0\n"
    )

    args = OptimizerArgs(param_groups=str(path))

    assert (
        args.param_groups
        == OptimizerArgs(
            param_groups=[
                {
                    "name": "no_weight_decay",
                    "patterns": ["*.bias", "*norm*"],
                    "params_group_kwargs": {"weight_decay": 0},
                }
            ]
        ).param_groups
    )


# MixedPrecisionArgs


@pytest.mark.parametrize(
    "dtype, expected",
    [("fp32", "fp32"), ("float32", "fp32"), ("float16", "fp16"), ("bfloat16", "bf16"), ("float8", "fp8")],
)
def test_mixed_precision_dtype_is_normalized(dtype: str, expected: str) -> None:
    assert MixedPrecisionArgs(dtype=dtype).dtype == expected


def test_mixed_precision_rejects_unknown_dtype() -> None:
    with _raises("is not a supported torch dtype"):
        MixedPrecisionArgs(dtype="int8")


# ZeroTopologyArgs / DistributedArgs


def test_zero_topology_needs_both_or_neither() -> None:
    ZeroTopologyArgs()
    ZeroTopologyArgs(data_parallel_replication_world_size=2, data_parallel_sharding_world_size=4)

    with _raises("data_parallel_sharding_world_size needs to be specified"):
        ZeroTopologyArgs(data_parallel_replication_world_size=2)

    with _raises("data_parallel_replication_world_size needs to be specified"):
        ZeroTopologyArgs(data_parallel_sharding_world_size=4)


def test_distributed_args_normalizes_communication_dtype() -> None:
    assert DistributedArgs().communication_dtype == "fp32"
    assert DistributedArgs(communication_dtype="bfloat16").communication_dtype == "bf16"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sequence_parallel": True}, "tensor parallel needs to be enabled for sequence parallel"),
        (
            {"tensor_parallel_world_size": 2, "use_async_tensor_parallel": True},
            "sequence parallel should be enabled for using async-TP",
        ),
        (
            {"pipeline_parallel_world_size": 2, "num_pipeline_stages": 3, "pipeline_parallel_schedule": "1F1B"},
            "num_pipeline_stages should be a multiple of pipeline_parallel_world_size",
        ),
        ({"num_pipeline_stages": 2}, "pipeline_parallel_schedule cannot be None"),
        ({"fsdp_bucket_cap_mb": 0}, "fsdp_bucket_cap_mb should be positive"),
    ],
    ids=["sp-without-tp", "async-tp-without-sp", "uneven-pipeline-stages", "pp-without-schedule", "bucket-cap"],
)
def test_distributed_args_validation(kwargs: dict, match: str) -> None:
    with _raises(match):
        DistributedArgs(**kwargs)


def test_distributed_args_valid_combinations() -> None:
    DistributedArgs(tensor_parallel_world_size=2, sequence_parallel=True, use_async_tensor_parallel=True)
    DistributedArgs(pipeline_parallel_world_size=2, num_pipeline_stages=4, pipeline_parallel_schedule="1F1B")


# LRSchedulerArgs / WandBArgs / KernelArgs


def test_lr_decay_style_parses_from_string() -> None:
    assert LRSchedulerArgs(lr_decay_style="linear").lr_decay_style == LRDecaySchedule.linear

    with _raises("lr_decay_style"):
        LRSchedulerArgs(lr_decay_style="step")


def test_wandb_args_need_project() -> None:
    WandBArgs(project="trainstation")

    with _raises("project cannot be None"):
        WandBArgs()


@pytest.mark.parametrize(
    "kernels, match",
    [
        (["quack_rmsnorm", "rmsnorm"], "quack_rmsnorm cannot be enabled with XMA RMSNorm kernels"),
        (["quack_gemm_act", "quack_gemm_gated"], "quack_gemm_act cannot be enabled with quack_gemm_gated"),
    ],
)
def test_conflicting_kernels_are_rejected(kernels: list[str], match: str) -> None:
    with _raises(match):
        KernelArgs(kernels=kernels)


def test_kernel_args_parse_from_strings() -> None:
    assert KernelArgs(kernels=["rmsnorm", "swiglu_packed"]).kernels == [Kernel.rmsnorm, Kernel.swiglu_packed]


# UnshardingArgs


def test_unsharding_args() -> None:
    UnshardingArgs(load_args={"load_path": "checkpoints"}, unsharded_path="unsharded")

    with _raises("unsharded_path cannot be None"):
        UnshardingArgs(load_args={"load_path": "checkpoints"})

    with _raises("load_args cannot be None"):
        UnshardingArgs(unsharded_path="unsharded")


# BaseArgs helpers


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


# get_args


def test_get_args_loads_yaml_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "unshard.yml"
    path.write_text(
        "load_args:\n  load_path: checkpoints\nunsharded_path: unsharded\nlogging_args:\n  logging_level: DEBUG\n"
    )
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(path)])

    args = get_args(UnshardingArgs)

    assert isinstance(args, UnshardingArgs)
    assert args.load_args.load_path == "checkpoints"
    assert args.unsharded_path == "unsharded"
    assert logging.getLogger().level == logging.DEBUG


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
