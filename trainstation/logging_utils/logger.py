import logging
from importlib.metadata import distributions
from warnings import warn

from trainstation.logging_utils.color import Color, NoColor
from trainstation.packages import (
    is_causal_conv1d_available,
    is_cute_dsl_available,
    is_flash_attention_2_available,
    is_flash_attention_3_available,
    is_flash_attention_4_available,
    is_huggingface_hub_available,
    is_mamba_2_ssm_available,
    is_multi_storage_client_available,
    is_safetensors_available,
    is_sonicmoe_available,
    is_torch_neuronx_available,
    is_transformers_available,
    is_triton_available,
    is_wandb_available,
    is_zstandard_available,
)
from trainstation.parallel import ProcessGroupManager, is_tracking_rank, run_rank_n


_LOGGER: logging.Logger = None
_COLOR: Color | NoColor = NoColor()


def set_logger(level: int = logging.INFO, colored_log: bool = False) -> None:
    stream = logging.StreamHandler()
    logging.basicConfig(
        level=level, handlers=[stream], format="%(asctime)s - [%(levelname)-8s] ▶ %(message)s", force=True
    )

    global _LOGGER, _COLOR
    _LOGGER = logging.getLogger()
    _COLOR = Color() if colored_log else NoColor()


def get_logger() -> logging.Logger:
    return _LOGGER


def get_color() -> Color | NoColor:
    """ANSI colors for the metrics logs, all of them are empty strings if colored logs are disabled"""
    return _COLOR


@run_rank_n
def log_rank_0(level: int, msg: str) -> None:
    logger = get_logger()

    if logger is None:
        set_logger()
        log_rank_0(logging.WARN, "logger is not initialized yet, initializing now")
    else:
        logger.log(level=level, msg=msg, stacklevel=3)


def log_metrics(level: int, msg: str) -> None:
    if not is_tracking_rank():
        return

    get_logger().log(level=level, msg=msg, stacklevel=3)


@run_rank_n
def print_rank_0(*args, **kwargs) -> None:
    """print on a single process"""

    print(*args, **kwargs)


def print_ranks_all(*args, **kwargs) -> None:
    """print on all processes sequentially, blocks other process and is slow. Please us sparingly."""

    for rank in range(ProcessGroupManager.get_world_size()):
        run_rank_n(print, rank=rank, barrier=True)(f"rank {rank}:", *args, **kwargs)


@run_rank_n
def warn_rank_0(*args, **kwargs) -> None:
    """warn on a single process"""

    warn(*args, **kwargs, stacklevel=3)


@run_rank_n
def log_environment() -> None:
    """logs every installed package with its version and warns about the optional packages that are missing"""

    packages = sorted(f"{distribution.metadata['Name']}=={distribution.version}" for distribution in distributions())

    for function, message in [
        (is_causal_conv1d_available, "causal-conv1d is not installed"),
        (is_cute_dsl_available, "CuTe DSL is not installed"),
        (is_flash_attention_2_available, "Flash Attention 2 is not installed"),
        (is_flash_attention_3_available, "Flash Attention 3 is not installed"),
        (is_flash_attention_4_available, "Flash Attention 4 is not installed"),
        (is_huggingface_hub_available, "huggingface-hub is not installed"),
        (is_mamba_2_ssm_available, "mamba-ssm is not installed"),
        (is_multi_storage_client_available, "multi-storage-client is not installed"),
        (is_safetensors_available, "safetensors is not installed"),
        (is_sonicmoe_available, "sonicmoe is not installed"),
        (is_torch_neuronx_available, "torch-neuronx is not installed"),
        (is_transformers_available, "transformers is not installed"),
        (is_triton_available, "triton is not installed"),
        (is_wandb_available, "wandb is not installed"),
        (is_zstandard_available, "zstandard is not installed"),
    ]:
        if not function():
            warn_rank_0(message)

    log_rank_0(logging.INFO, "------------------------ packages ------------------------")
    for package in packages:
        log_rank_0(logging.INFO, package)
    log_rank_0(logging.INFO, "-------------------- end of packages ---------------------")
