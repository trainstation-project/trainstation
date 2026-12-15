from argparse import ArgumentParser
from typing import Any

from pydantic import field_validator

from trainstation.activation_checkpointing import ActivationCheckpointingMethod
from trainstation.config_utils import BaseArgs
from trainstation.kernels import Kernel
from trainstation.logging_utils import set_logger
from trainstation.math import divide_if_divisible
from trainstation.optimization import LRDecaySchedule
from trainstation.parallel import ContextParallelLoadBalancerMethod
from trainstation.utils import load_yaml, normalize_dtype_string


def _check_not_None(object_name_list: list[tuple[Any, str]]) -> None:
    for obj, name in object_name_list:
        assert obj is not None, f"{name} cannot be None"


class RandomArgs(BaseArgs):
    # random seed
    seed: int = 42


class TokenizerArgs(BaseArgs):
    # override model's tokenizer with this
    tokenizer_name: str | None = None
    # add special tokens to the tokenizer
    additional_special_tokens: list[str] | None = None


class ModelArgs(BaseArgs):
    # model name on huggingface hub
    model_name: str | None = None
    # config class to load the model from
    pretrained_config: dict | None = None
    # trust remote code for models that are not directly supported by HuggingFace yet
    trust_remote_code: bool = False
    # whether to use padding free transformer: https://huggingface.co/blog/mayank-mishra/padding-free-transformer
    use_padding_free_transformer: bool = False
    # use lower memory to initialize model
    efficient_initialization: bool = False
    # whether to reset attention masks for pretraining
    reset_attention_mask: bool = False
    # whether to reset position ids for pretraining
    reset_position_ids: bool = False

    def model_post_init(self, __context: Any) -> None:
        # model_name
        if self.model_name is None:
            _check_not_None([(self.pretrained_config, "pretrained_config")])
        else:
            assert not self.efficient_initialization, "efficient_initialization is not supported with HF models"
            assert self.pretrained_config is None, "pretrained_config shouldn't be specified with model_name"


class TrainingParameters(BaseArgs):
    # whether to use sequential sampler for validation
    ignore_sampling_proportion_for_validation: bool = False
    # number of training steps
    num_training_steps: int | None = None
    # batch size per accelerator for ZeRO-DP
    micro_batch_size: int | None = None
    # gradient accumulation steps
    gradient_accumulation_steps: int | None = None
    # global batch size
    global_batch_size: int | None = None
    # interval for evaluation
    eval_interval: int | None = None
    # whether to use val dataset for validation during training
    eval_during_training: bool = True
    # gradient clip value
    gradient_clipping: float | None = 1

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.num_training_steps, "num_training_steps")])

        # eval_interval
        if self.eval_during_training:
            _check_not_None([(self.eval_interval, "eval_interval")])

        if self.micro_batch_size is None:
            _check_not_None(
                [
                    (self.gradient_accumulation_steps, "gradient_accumulation_steps"),
                    (self.global_batch_size, "global_batch_size"),
                ]
            )
        elif self.gradient_accumulation_steps is None:
            _check_not_None(
                [(self.micro_batch_size, "micro_batch_size"), (self.global_batch_size, "global_batch_size")]
            )
        else:
            _check_not_None(
                [
                    (self.micro_batch_size, "micro_batch_size"),
                    (self.gradient_accumulation_steps, "gradient_accumulation_steps"),
                ]
            )

    def reset_training_parameters(self, data_loading_world_size: int) -> None:
        if self.micro_batch_size is None:
            self.micro_batch_size = divide_if_divisible(
                self.global_batch_size, self.gradient_accumulation_steps * data_loading_world_size
            )
        elif self.gradient_accumulation_steps is None:
            self.gradient_accumulation_steps = divide_if_divisible(
                self.global_batch_size, self.micro_batch_size * data_loading_world_size
            )
        elif self.global_batch_size is None:
            self.global_batch_size = self.micro_batch_size * self.gradient_accumulation_steps * data_loading_world_size
        else:
            assert (
                self.global_batch_size
                == self.micro_batch_size * self.gradient_accumulation_steps * data_loading_world_size
            )


class SaveArgs(BaseArgs):
    # path to save checkpoints
    save_path: str = None
    # interval for checkpointing
    save_interval: int = None
    # whether to save optimizer
    save_optimizer: bool = True
    # whether to use async checkpointing
    async_checkpointing: bool = False

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.save_path, "save_path"), (self.save_interval, "save_interval")])


class LoadArgs(BaseArgs):
    # path to load checkpoints
    load_path: str = None
    # iteration to load
    iteration: int | None = None
    # whether to load optimizer
    load_optimizer: bool = True
    # whether to load lr_scheduler
    load_lr_scheduler: bool = True
    # whether to load rng state
    load_rng_state: bool = True
    # whether to resume dataloader
    load_dataloader_state: bool = True
    # whether to resume experiments tracker
    load_experiments_tracker_state: bool = True
    # whether to load starting iteration
    load_starting_iteration: bool = True
    # whether to resume learning rate during training
    # this is a NO-OP if we are loading LR scheduler
    resume_learning_rate: bool = True

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.load_path, "load_path")])

        if not self.load_optimizer:
            assert (
                not self.load_lr_scheduler
            ), "lr_scheduler loading doesn't make sense if you aren't loading optimizer"

        if self.load_lr_scheduler:
            assert self.resume_learning_rate, "resume learning rate needs to be True when reloading LR scheduler"


class DatasetArgs(BaseArgs):
    # dataset class
    class_name: str = None
    # class args for dataset
    class_args: dict = {}
    # data sampling proportions
    data_sampling_ratio: int | None = None
    # max tokens for input text
    max_input_tokens: int | None = None
    # max tokens for output text
    max_output_tokens: int | None = None

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.class_name, "dataset class_name")])

        # data_sampling_ratios
        if self.data_sampling_ratio is not None:
            assert self.data_sampling_ratio > 0, "data_sampling_ratio should be a positive integer"


class ModuleParameterMatch(BaseArgs):
    # nn.Module subclass name, e.g. "MLP", "SoftmaxAttention" etc
    class_name: str
    # parameter path(s) relative to a matched module instance, e.g. ["weight", "bias"]
    parameter_names: list[str]


class ParamsGroup(BaseArgs):
    name: str
    # matched first (in list order) against module_matches
    module_matches: list[ModuleParameterMatch] = []
    # fallback: matched (in list order) via fnmatch against the full dotted parameter name, for
    # whatever isn't claimed by any group's module_matches
    patterns: list[str] = []
    params_group_kwargs: dict = {}

    def model_post_init(self, __context: Any) -> None:
        assert self.module_matches or self.patterns, "atleast one of module_matches or patterns should be passed"


class OptimizerArgs(BaseArgs):
    # custom params groups checked (in order) before the catch-all "normal" group
    param_groups: list[ParamsGroup]

    @field_validator("param_groups", mode="before")
    @classmethod
    def _resolve_param_groups_path(cls, value: Any) -> Any:
        return load_yaml(value) if isinstance(value, str) else value

    # config of the optimizer, the `type` key picks the optimizer (like the normalizations of the model), validated
    # when the optimizer is built
    config: dict = {
        "type": "AdamW",
        "lr": 1e-5,
        "weight_decay": 0.1,
        "betas": [0.9, 0.95],
        "eps": 1e-10,
    }


class LRSchedulerArgs(BaseArgs):
    # warmup steps
    num_warmup_steps: int = 200
    # constant steps after warmup and before decay
    num_constant_steps: int = 0
    # decays steps after constant steps, if None then all remaining steps are for decay
    num_decay_steps: int | None = None
    # lr scheduler for decay
    lr_decay_style: LRDecaySchedule = LRDecaySchedule.cosine
    # decay factor * max_lr = min_lr (ratio of min_lr and max_lr)
    lr_decay_factor: float = 0.1
    # coefficients to use in advanced LR schedules, including power
    # {"a": batch_size, "b": -0.51, "c": batch_size * sequence_length}
    extra_lr_scheduler_args: dict = {}


class MixedPrecisionArgs(BaseArgs):
    # dtype to use for training / inference
    dtype: str = "fp32"
    # fp8
    scaling_type_input: str = "dynamic"
    scaling_type_weight: str = "dynamic"
    scaling_type_grad_output: str = "dynamic"

    def model_post_init(self, __context: Any) -> None:
        # dtype
        self.dtype = normalize_dtype_string(self.dtype)


class ZeroTopologyArgs(BaseArgs):
    # accelerators to use for replication
    data_parallel_replication_world_size: int | None = None
    # accelerators to use for sharding
    data_parallel_sharding_world_size: int | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.data_parallel_replication_world_size is None:
            assert (
                self.data_parallel_sharding_world_size is None
            ), "data_parallel_replication_world_size needs to be specified with data_parallel_sharding_world_size"
        else:
            assert (
                self.data_parallel_sharding_world_size is not None
            ), "data_parallel_sharding_world_size needs to be specified with data_parallel_replication_world_size"


class DistributedArgs(BaseArgs):
    # ZeRO stage, 0 replicates the parameters on every data parallel rank and 3 shards them
    stage: int = 3
    # whether to use activation checkpointing, enabling leads to lower memory usage with increased step time
    activation_checkpointing_method: ActivationCheckpointingMethod | None = None
    # activation checkpointing args
    activation_checkpointing_args: dict = {}
    # zero topology
    zero_topology: ZeroTopologyArgs = ZeroTopologyArgs()
    # dtype for the gradient reduction, fp32 by default so the gradients are not rounded during the reduction even
    # with mixed precision training
    communication_dtype: str = "fp32"
    # size cap (in MB) of the buckets inductor groups the FSDP all-gathers and reduce-scatters into (with torch compile
    # on NVIDIA and AMD GPUs), None lets inductor pick it, smaller buckets use less memory and can be a bit slower
    fsdp_bucket_cap_mb: float | None = None
    # tensor parallel world size
    tensor_parallel_world_size: int = 1
    # whether to use sequence parallel
    sequence_parallel: bool = False
    # pipeline parallel world size
    pipeline_parallel_world_size: int = 1
    # context parallel world size
    context_parallel_world_size: int = 1
    # load balancing method for context parallelism
    context_parallel_load_balancing_method: ContextParallelLoadBalancerMethod | None = None
    # distributed timeout for NCCL in minutes
    timeout_minutes: int | None = None
    # whether to sync every gradient accumulation step
    sync_every_gradient_accumulation_step: bool = False
    # total number of pipeline stages
    num_pipeline_stages: int = 1
    # pipeline parallel shedule to use
    pipeline_parallel_schedule: str | None = None
    # whether to use async-TP
    use_async_tensor_parallel: bool = False

    def model_post_init(self, __context: Any) -> None:
        assert self.stage in [0, 3], "only ZeRO-0 (replicated) and ZeRO-3 (sharded) are supported"

        if self.fsdp_bucket_cap_mb is not None:
            assert self.fsdp_bucket_cap_mb > 0, "fsdp_bucket_cap_mb should be positive"

        # communication dtype
        self.communication_dtype = normalize_dtype_string(self.communication_dtype)

        if self.sequence_parallel:
            assert self.tensor_parallel_world_size > 1, "tensor parallel needs to be enabled for sequence parallel"

        if self.use_async_tensor_parallel:
            assert self.sequence_parallel, "sequence parallel should be enabled for using async-TP"

        assert (
            self.num_pipeline_stages % self.pipeline_parallel_world_size == 0
        ), "num_pipeline_stages should be a multiple of pipeline_parallel_world_size"

        if self.num_pipeline_stages > 1:
            _check_not_None([(self.pipeline_parallel_schedule, "pipeline_parallel_schedule")])


class WandBArgs(BaseArgs):
    # wandb project, experiment logs are saved here
    project: str = None
    # name of the experiment; None lets wandb auto-generate a name
    name: str | None = None
    # run hash for the experiment
    entity: str | None = None
    # wandb tags
    tags: list[str] | None = None
    # wandb group
    group: str | None = None
    # wandb notes
    notes: str | None = None

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.project, "project")])


class LoggingArgs(BaseArgs):
    # logging level
    logging_level: str = "INFO"
    # log interval
    log_interval: int = 10
    # wandb args
    wandb_args: WandBArgs | None = None
    # whether to use colored logs
    use_colored_logs: bool = False
    # torch profiler trace path, specifying a path will enable the torch profiler
    # this can cause some performance impact so use sparingly
    torch_profiler_trace_path: str | None = None
    # whether to log per-parameter and per-gradient norms, at the same cadence as log_interval
    track_model_statistics: bool = False
    # cost per accelerator per hour in USD; if set, training cost is tracked and logged
    cost_per_accelerator_per_hour: float | None = None


class KernelArgs(BaseArgs):
    # custom kernels
    kernels: list[Kernel] = []
    # whether to use torch.compile
    torch_compile: bool = False
    # capture the forward and backward of a micro batch in a graph (after 2 eager optimizer steps) and replay it,
    # NVIDIA and AMD GPUs only (CUDA graphs on NVIDIA, HIP graphs on AMD), the gradients are reduced after every micro
    # batch and MoEs aren't supported (they synchronize with the CPU)
    graph_capture: bool = False

    def model_post_init(self, __context: Any) -> None:
        Kernel.validate_enabled(self.kernels)


class GarbageCollectionArgs(BaseArgs):
    # interval (in steps) for Python's garbage collection, the automatic garbage collection is disabled to avoid
    # stragglers
    interval: int = 50

    def model_post_init(self, __context: Any) -> None:
        assert self.interval > 0, "interval should be a positive integer"


class TrainingArgs(BaseArgs):
    # randomization related arguments
    random_args: RandomArgs = RandomArgs()
    # tokenizer related arguments
    tokenizer_args: TokenizerArgs = TokenizerArgs()
    # model related arguments
    model_args: ModelArgs = None
    # optimizer related arguments, multiple optimizers claim parameters (in order) through their param_groups
    optimizer_args: list[OptimizerArgs] = None
    # lr_scheduler related arguments
    lr_scheduler_args: LRSchedulerArgs = LRSchedulerArgs()
    # list of datasets to use
    datasets: list[DatasetArgs] = []
    # save related arguments
    save_args: SaveArgs = None
    # load related arguments
    load_args: LoadArgs | None = None
    # training parameters
    training_parameters: TrainingParameters | None = None
    # logging related arguments
    logging_args: LoggingArgs = LoggingArgs()
    # mixed precision related arguments
    mixed_precision_args: MixedPrecisionArgs = MixedPrecisionArgs()
    # distributed training related arguments
    distributed_args: DistributedArgs = DistributedArgs()
    # kernels, torch compile and graph capture
    kernel_args: KernelArgs = KernelArgs()
    # garbage collection related arguments
    garbage_collection_args: GarbageCollectionArgs = GarbageCollectionArgs()

    @field_validator("optimizer_args", mode="before")
    @classmethod
    def _wrap_single_optimizer_args(cls, value: Any) -> Any:
        return [value] if isinstance(value, (dict, OptimizerArgs)) else value

    def model_post_init(self, __context: Any) -> None:
        _check_not_None(
            [
                (self.model_args, "model_args"),
                (self.optimizer_args, "optimizer_args"),
                (self.save_args, "save_args"),
                (self.datasets, "datasets"),
            ]
        )

        # datasets
        assert len(self.datasets) != 0, "datasets cannot be an empty list"

        # optimizers
        assert len(self.optimizer_args) != 0, "optimizer_args cannot be an empty list"

        if self.distributed_args.num_pipeline_stages > 1 and self.training_parameters.eval_during_training:
            raise NotImplementedError("evaluation is not supported with pipeline parallel")


class UnshardingArgs(BaseArgs):
    # load related arguments
    load_args: LoadArgs = None
    # unsharded path
    unsharded_path: str = None
    # mixed precision related arguments
    mixed_precision_args: MixedPrecisionArgs = MixedPrecisionArgs()
    # logging related arguments
    logging_args: LoggingArgs = LoggingArgs()
    # kernel args
    kernel_args: KernelArgs = KernelArgs()

    def model_post_init(self, __context: Any) -> None:
        _check_not_None([(self.load_args, "load_args"), (self.unsharded_path, "unsharded_path")])


def get_args(
    args_class: type[TrainingArgs | UnshardingArgs],
) -> TrainingArgs | UnshardingArgs:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="path for the config")
    args = parser.parse_args()

    config: dict = load_yaml(args.config)
    args: TrainingArgs | UnshardingArgs = args_class(**config)

    set_logger(args.logging_args.logging_level, colored_log=args.logging_args.use_colored_logs)

    return args
