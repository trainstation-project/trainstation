import torch


try:
    import causal_conv1d

    _IS_CAUSAL_CONV1D_AVAILABLE = True
except ImportError:
    _IS_CAUSAL_CONV1D_AVAILABLE = False


def is_causal_conv1d_available() -> bool:
    return _IS_CAUSAL_CONV1D_AVAILABLE


try:
    import cutlass.cute

    _IS_CUTE_DSL_AVAILABLE = True
except ImportError:
    _IS_CUTE_DSL_AVAILABLE = False


def is_cute_dsl_available() -> bool:
    return _IS_CUTE_DSL_AVAILABLE


try:
    import flash_attn

    _IS_FLASH_ATTENTION_2_AVAILABLE = True
except ImportError:
    _IS_FLASH_ATTENTION_2_AVAILABLE = False


def is_flash_attention_2_available() -> bool:
    return _IS_FLASH_ATTENTION_2_AVAILABLE


try:
    from flash_attn_interface import flash_attn_func

    _IS_FLASH_ATTENTION_3_AVAILABLE = True
except ImportError:
    _IS_FLASH_ATTENTION_3_AVAILABLE = False


def is_flash_attention_3_available() -> bool:
    return _IS_FLASH_ATTENTION_3_AVAILABLE


try:
    from flash_attn.cute import flash_attn_func

    _IS_FLASH_ATTENTION_4_AVAILABLE = True
except ImportError:
    _IS_FLASH_ATTENTION_4_AVAILABLE = False


def is_flash_attention_4_available() -> bool:
    return _IS_FLASH_ATTENTION_4_AVAILABLE


try:
    import huggingface_hub

    _IS_HUGGINGFACE_HUB_AVAILABLE = True
except ImportError:
    _IS_HUGGINGFACE_HUB_AVAILABLE = False


def is_huggingface_hub_available() -> bool:
    return _IS_HUGGINGFACE_HUB_AVAILABLE


try:
    import mamba_ssm

    _IS_MAMBA_2_SSM_AVAILABLE = True
except ImportError:
    _IS_MAMBA_2_SSM_AVAILABLE = False


def is_mamba_2_ssm_available() -> bool:
    return _IS_MAMBA_2_SSM_AVAILABLE


try:
    import multistorageclient

    _IS_MULTI_STORAGE_CLIENT_AVAILABLE = True
except ImportError:
    _IS_MULTI_STORAGE_CLIENT_AVAILABLE = False


def is_multi_storage_client_available() -> bool:
    return _IS_MULTI_STORAGE_CLIENT_AVAILABLE


try:
    import primus_turbo

    _IS_PRIMUS_TURBO_AVAILABLE = True
except ImportError:
    _IS_PRIMUS_TURBO_AVAILABLE = False


def is_primus_turbo_available() -> bool:
    return _IS_PRIMUS_TURBO_AVAILABLE


try:
    import safetensors

    _IS_SAFETENSORS_AVAILABLE = True
except ImportError:
    _IS_SAFETENSORS_AVAILABLE = False


def is_safetensors_available() -> bool:
    return _IS_SAFETENSORS_AVAILABLE


try:
    import sonicmoe

    _IS_SONIC_MOE_AVAILABLE = True
except ImportError:
    _IS_SONIC_MOE_AVAILABLE = False


def is_sonicmoe_available() -> bool:
    return _IS_SONIC_MOE_AVAILABLE


try:
    import torch_neuronx

    _IS_TORCH_NEURONX_AVAILABLE = True
except ImportError:
    _IS_TORCH_NEURONX_AVAILABLE = False


def is_torch_neuronx_available() -> bool:
    return _IS_TORCH_NEURONX_AVAILABLE


try:
    import transformers

    _IS_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _IS_TRANSFORMERS_AVAILABLE = False


def is_transformers_available() -> bool:
    return _IS_TRANSFORMERS_AVAILABLE


try:
    import triton

    _IS_TRITON_AVAILABLE = True
except ImportError:
    _IS_TRITON_AVAILABLE = False


def is_triton_available() -> bool:
    return _IS_TRITON_AVAILABLE


try:
    import wandb

    _IS_WANDB_AVAILABLE = True
except ImportError:
    _IS_WANDB_AVAILABLE = False


def is_wandb_available() -> bool:
    return _IS_WANDB_AVAILABLE


try:
    import zstandard

    _IS_ZSTANDARD_AVAILABLE = True
except ImportError:
    _IS_ZSTANDARD_AVAILABLE = False


def is_zstandard_available() -> bool:
    return _IS_ZSTANDARD_AVAILABLE
