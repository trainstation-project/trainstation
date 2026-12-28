from argparse import ArgumentParser
from typing import Any

from pydantic import field_validator

from trainstation.activation_checkpointing import ActivationCheckpointingMethod
from trainstation.config_utils import BaseArgs
from trainstation.data import MegatronDatasetBuilder
from trainstation.kernels import Kernel
from trainstation.logging_utils import set_logger
from trainstation.math import divide_if_divisible
from trainstation.optimization import CosineScheduler, LRScheduler
from trainstation.optimization.optimizer import Muon, Optimizer
from trainstation.parallel import ContextParallelLoadBalancerMethod
from trainstation.tokenizer import Tokenizer
from trainstation.utils import load_yaml, normalize_dtype_string


def _check_not_None(object_name_list: list[tuple[Any, str]]) -> None:
    for obj, name in object_name_list:
        assert obj is not None, f"{name} cannot be None"


class RandomArgs(BaseArgs):
    # random seed
    seed: int = 42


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
    # whether to also validate before the first training step (with eval_during_training)
    eval_at_start: bool = False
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


class ModuleParameterMatch(BaseArgs):
    # nn.Module subclass name, e.g. "MLP", "SoftmaxAttention" etc
    class_name: str
    # parameter path(s) relative to a matched module instance, e.g. ["weight", "bias"]
    parameter_names: list[str]


class OptimizerArgs(BaseArgs):
    # name of the optimizer (its key in the OptimizerContainer)
    name: str
    # the parameters the optimizer trains, matched first (in list order) against module_matches
    module_matches: list[ModuleParameterMatch] = []
    # fallback: matched via fnmatch against the full dotted parameter name, for whatever module_matches didn't claim
    patterns: list[str] = []
    # the optimizer, the `type` key picks it (SGD, Adam, Muon) like the lr scheduler
    config: Optimizer.Config

    def model_post_init(self, __context: Any) -> None:
        assert self.module_matches or self.patterns, "atleast one of module_matches or patterns should be passed"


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
    # ZeRO stage
    stage: int = 3
    # train with CPU offloading to save accelerator memory
    cpu_offload: bool = False
    # whether to use activation checkpointing, enabling leads to lower memory usage with increased step time
    activation_checkpointing_method: ActivationCheckpointingMethod | None = None
    # activation checkpointing args
    activation_checkpointing_args: dict = {}
    # zero topology
    zero_topology: ZeroTopologyArgs = ZeroTopologyArgs()
    # dtype for the gradient reduction, fp32 by default so the gradients are not rounded during the reduction even
    # with mixed precision training
    communication_dtype: str = "fp32"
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
    track_model_statistics: bool = True
    # cost per accelerator per hour in USD; if set, training cost is tracked and logged
    cost_per_accelerator_per_hour: float | None = None


class KernelArgs(BaseArgs):
    # custom kernels
    kernels: list[Kernel] = []
    # whether to use torch.compile
    torch_compile: bool = False
    # capture the forward and backward of a micro batch in a graph (after 2 eager optimizer steps) and replay it,
    # NVIDIA and AMD GPUs only (CUDA graphs on NVIDIA, HIP graphs on AMD), the gradients are reduced after every micro
    # batch and MoEs need the scattermoe kernel (the others synchronize with the CPU)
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
    # tokenizer, only needed for FIM (the data is already tokenized)
    tokenizer_args: Tokenizer.Config | None = None
    # model related arguments
    model_args: ModelArgs = None
    # the optimizers (or a path to a YAML file with them), every optimizer trains the parameters it claims (in list
    # order, every parameter is claimed by a single optimizer) with its own config
    optimizer_args: list[OptimizerArgs] = None
    # the lr scheduler, the `type` key picks it (ConstantScheduler, LinearScheduler, CosineScheduler,
    # ExponentialScheduler, PowerScheduler) like the optimizer
    lr_scheduler_args: LRScheduler.Config = CosineScheduler.Config()

    # the pretraining data
    dataset: MegatronDatasetBuilder.Config | None = None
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
    def _resolve_optimizer_args(cls, value: Any) -> Any:
        # a path to a YAML file with the list of optimizers (like configs/optimizers/adam.yml)
        if isinstance(value, str):
            value = load_yaml(value)

        return [value] if isinstance(value, (dict, OptimizerArgs)) else value

    def model_post_init(self, __context: Any) -> None:
        _check_not_None(
            [
                (self.model_args, "model_args"),
                (self.optimizer_args, "optimizer_args"),
                (self.save_args, "save_args"),
                (self.dataset, "dataset"),
            ]
        )

        # optimizers
        assert len(self.optimizer_args) != 0, "optimizer_args cannot be an empty list"
        names = [optimizer_args.name for optimizer_args in self.optimizer_args]
        assert len(set(names)) == len(names), f"the names of the optimizers should be unique ({names})"

        # the optimizer of a pipeline rank only has the parameters of its stages, the norm of its gradients isn't the
        # norm of the whole group
        if self.distributed_args.pipeline_parallel_world_size > 1:
            for optimizer_args in self.optimizer_args:
                if isinstance(optimizer_args.config, Muon.Config) and optimizer_args.config.max_grad_norm is not None:
                    raise NotImplementedError(
                        f"max_grad_norm of {optimizer_args.name} is not supported with pipeline parallel"
                    )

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
