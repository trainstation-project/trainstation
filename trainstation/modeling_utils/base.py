import torch.nn as nn

from trainstation.config_utils import Buildable


class BaseModule(nn.Module, Buildable):
    """base of every module of trainstation, a module configured by a nested `Config(BuildableArgs)` is built by
    calling its config (`Component.Config(...)()`), a module subclassing a torch module lists the torch module
    first (`class GELU(nn.GELU, BaseModule)`)"""
