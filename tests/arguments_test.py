import logging
import sys
from copy import deepcopy

import pytest
import yaml
from pydantic import ValidationError

from trainstation.arguments import (
    DistributedArgs,
    KernelArgs,
    LoadArgs,
    MixedPrecisionArgs,
    ModelArgs,
    OptimizerArgs,
    SaveArgs,
    TrainingArgs,
    TrainingParameters,
    UnshardingArgs,
    WandBArgs,
    ZeroTopologyArgs,
    get_args,
)
from trainstation.data import MegatronDatasetBuilder
from trainstation.kernels import Kernel
from trainstation.optimization import CosineScheduler, LinearScheduler
from trainstation.optimization.optimizer import SGD, Adam


_TRAINING_CONFIG = {
    "model_args": {"pretrained_config": {"model_type": "gpt_base"}},
    "optimizer_args": {"name": "no_weight_decay", "patterns": ["*.bias"], "config": {"type": "Adam", "lr": 1e-3}},
    "dataset": {"train_data_path": ["data_text"], "sequence_length": 2048},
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


def test_minimal_training_config() -> None:
    args = TrainingArgs(**_training_config())

    assert args.random_args.seed == 42
    # a linear warmup, then a cosine decay
    assert type(args.lr_scheduler_args) is CosineScheduler.Config
    assert args.lr_scheduler_args.num_warmup_steps == 200
    assert args.mixed_precision_args.dtype == "fp32"
    assert args.distributed_args.stage == 3
    assert args.optimizer_args[0].patterns == ["*.bias"]


def test_to_dict_roundtrip() -> None:
    args = TrainingArgs(**_training_config(kernel_args={"kernels": ["rmsnorm"]}))
    config = args.to_dict()

    # the configs of components are serialized with the type that picks them
    assert config["lr_scheduler_args"]["type"] == "CosineScheduler"
    assert config["kernel_args"]["kernels"] == ["rmsnorm"]
    assert TrainingArgs(**config) == args


def test_to_dict_is_safe_yaml() -> None:
    # the config is saved with the checkpoints and loaded with yaml.safe_load when resuming, the tuples (like the
    # betas of Adam) are dumped as lists
    args = TrainingArgs(**_training_config())
    config = args.to_dict()

    assert config["optimizer_args"][0]["config"]["betas"] == [0.9, 0.999]
    assert TrainingArgs(**yaml.safe_load(yaml.dump(config))) == args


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


@pytest.mark.parametrize(
    "field", ["class_name", "class_args", "data_sampling_ratio", "data_path", "split", "eval_steps"]
)
def test_removed_dataset_fields_are_rejected(field: str) -> None:
    with _raises("Extra inputs are not permitted"):
        MegatronDatasetBuilder.Config(train_data_path=["data_text"], sequence_length=8, **{field: "x"})


@pytest.mark.parametrize("field", ["model_args", "optimizer_args", "save_args"])
def test_training_required_fields(field: str) -> None:
    config = _training_config()
    del config[field]

    with _raises(f"{field} cannot be None"):
        TrainingArgs(**config)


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
    assert args.optimizer_args[0].patterns == ["*.bias"]


def test_multiple_optimizers() -> None:
    config = _training_config()
    config["optimizer_args"] = [
        {"name": "w", "patterns": ["*.weight"], "config": {"type": "SGD", "lr": 0.1}},
        {"name": "normal", "patterns": ["*"], "config": {"type": "Adam", "lr": 0.1}},
    ]
    args = TrainingArgs(**config)

    # the `type` picks the config of the optimizer
    assert [type(optimizer_args.config) for optimizer_args in args.optimizer_args] == [SGD.Config, Adam.Config]
    assert args.optimizer_args[0].config.lr == 0.1


def test_optimizer_args_cannot_be_empty() -> None:
    config = _training_config()
    config["optimizer_args"] = []

    with _raises("optimizer_args cannot be an empty list"):
        TrainingArgs(**config)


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


def test_dataset_config() -> None:
    args = TrainingArgs(
        **_training_config(
            dataset={
                # a blend of 2 prefixes, weights and prefixes
                "train_data_path": [0.3, "a_text", 0.7, "b_text"],
                "val_data_path": [{"a_text_val": ["a_text_val"]}],
                "sequence_length": 8,
            }
        )
    )

    assert type(args.dataset) is MegatronDatasetBuilder.Config
    assert args.dataset.train_data_path == [0.3, "a_text", 0.7, "b_text"]
    assert args.dataset.test_data_path == [] and args.dataset.seed is None

    # the type key names the dataset
    assert TrainingArgs(**_training_config(dataset={**_TRAINING_CONFIG["dataset"], "type": "MegatronDatasetBuilder"}))

    with _raises("dataset cannot be None"):
        TrainingArgs(**_training_config(dataset=None))

    with _raises("train_data_path"):
        TrainingArgs(**_training_config(dataset={"sequence_length": 8}))


_SGD = {"type": "SGD", "lr": 0.1}


def test_optimizer_args_need_module_matches_or_patterns() -> None:
    OptimizerArgs(name="a", patterns=["*.bias"], config=_SGD)
    OptimizerArgs(name="b", module_matches=[{"class_name": "MLP", "parameter_names": ["weight"]}], config=_SGD)

    with _raises("atleast one of module_matches or patterns should be passed"):
        OptimizerArgs(name="c", config=_SGD)


def test_optimizer_args_need_a_name_and_a_config() -> None:
    with _raises("name"):
        OptimizerArgs(patterns=["*"], config=_SGD)

    with _raises("config"):
        OptimizerArgs(name="a", patterns=["*"])


def test_optimizer_args_reject_an_unknown_optimizer() -> None:
    with _raises(r"unexpected type \(Lion\)"):
        OptimizerArgs(name="a", patterns=["*"], config={"type": "Lion", "lr": 0.1})


def test_optimizer_names_are_unique() -> None:
    config = _training_config()
    config["optimizer_args"] = [
        {"name": "normal", "patterns": ["*.bias"], "config": {"type": "SGD", "lr": 0.1}},
        {"name": "normal", "patterns": ["*"], "config": {"type": "SGD", "lr": 0.1}},
    ]

    with _raises("the names of the optimizers should be unique"):
        TrainingArgs(**config)


def test_muon_max_grad_norm_is_rejected_with_pipeline_parallel() -> None:
    muon = {
        "name": "muon",
        "patterns": ["*"],
        "config": {"type": "Muon", "lr": 0.02, "coefficient_type": "quintic", "max_grad_norm": 1},
    }
    distributed_args = {
        "pipeline_parallel_world_size": 2,
        "num_pipeline_stages": 2,
        "pipeline_parallel_schedule": "1F1B",
    }
    training_parameters = {**_TRAINING_CONFIG["training_parameters"], "eval_during_training": False}

    # every pipeline rank has a single stage, the norm of an optimizer's gradients would only be of its stage
    with pytest.raises(NotImplementedError, match="max_grad_norm of muon is not supported with pipeline parallel"):
        TrainingArgs(
            **_training_config(
                optimizer_args=[muon], distributed_args=distributed_args, training_parameters=training_parameters
            )
        )

    # without pipeline parallel or without clipping
    TrainingArgs(**_training_config(optimizer_args=[muon]))
    no_clipping = deepcopy(muon)
    del no_clipping["config"]["max_grad_norm"]
    TrainingArgs(
        **_training_config(
            optimizer_args=[no_clipping], distributed_args=distributed_args, training_parameters=training_parameters
        )
    )


@pytest.mark.parametrize(
    "dtype, expected",
    [("fp32", "fp32"), ("float32", "fp32"), ("float16", "fp16"), ("bfloat16", "bf16"), ("float8", "fp8")],
)
def test_mixed_precision_dtype_is_normalized(dtype: str, expected: str) -> None:
    assert MixedPrecisionArgs(dtype=dtype).dtype == expected


def test_mixed_precision_rejects_unknown_dtype() -> None:
    with _raises("is not a supported torch dtype"):
        MixedPrecisionArgs(dtype="int8")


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
    ],
    ids=["sp-without-tp", "async-tp-without-sp", "uneven-pipeline-stages", "pp-without-schedule"],
)
def test_distributed_args_validation(kwargs: dict, match: str) -> None:
    with _raises(match):
        DistributedArgs(**kwargs)


def test_distributed_args_valid_combinations() -> None:
    DistributedArgs(tensor_parallel_world_size=2, sequence_parallel=True, use_async_tensor_parallel=True)
    DistributedArgs(pipeline_parallel_world_size=2, num_pipeline_stages=4, pipeline_parallel_schedule="1F1B")


def test_lr_scheduler_args_pick_the_scheduler_by_type() -> None:
    linear = {"type": "LinearScheduler", "num_warmup_steps": 2, "lr_decay_factor": 0}
    args = TrainingArgs(**_training_config(lr_scheduler_args=linear))
    assert type(args.lr_scheduler_args) is LinearScheduler.Config
    assert args.lr_scheduler_args.lr_decay_factor == 0
    assert TrainingArgs(**args.to_dict()) == args

    with _raises("unexpected type"):
        TrainingArgs(**_training_config(lr_scheduler_args={"type": "StepScheduler"}))

    # the settings of another schedule are rejected
    with _raises("a\n"):
        TrainingArgs(**_training_config(lr_scheduler_args={**linear, "a": 1e-3}))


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


def test_unsharding_args() -> None:
    UnshardingArgs(load_args={"load_path": "checkpoints"}, unsharded_path="unsharded")

    with _raises("unsharded_path cannot be None"):
        UnshardingArgs(load_args={"load_path": "checkpoints"})

    with _raises("load_args cannot be None"):
        UnshardingArgs(unsharded_path="unsharded")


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
