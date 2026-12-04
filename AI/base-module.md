---
name: base-module
description: Use whenever adding or changing an nn.Module in trainstation/. Every module subclasses BaseModule (nn.Module + Buildable), is configured by a nested Config and is built by calling that config.
---

# Modules: subclass BaseModule

## Rules

1. **Every module is a `BaseModule`.** `BaseModule` (`trainstation/modeling_utils/base.py`) is `nn.Module` plus
   `Buildable`. Every `nn.Module` in `trainstation/` subclasses it, directly or through another trainstation
   module (`LMHead(ParameterizedEmbedding)`). Never subclass `nn.Module` or `Buildable` directly for a module;
   `Buildable` alone is for components that aren't modules (the optimizers).
2. **Torch class first.** A module that extends a torch module lists it before `BaseModule`
   (`class ParameterizedLinear(nn.Linear, BaseModule)`), so the torch class's `__init__`, `forward` and
   `reset_parameters` come first in the MRO. A module that only needs `nn.Module` is `class MLP(BaseModule)`.
3. **Import path.** Inside `trainstation/modeling_utils` import it from its submodule
   (`from trainstation.modeling_utils.base import BaseModule`) to avoid import cycles; elsewhere use
   `from trainstation.modeling_utils import BaseModule`.
4. **Configured by a nested `Config`.** A configurable module defines `class Config(BuildableArgs)` (or a
   subclass of a shared base config like `Normalization.Config` or `Activation.Config`, so a `type` key can
   pick it). Its `__init__` takes `config: Config` plus only runtime values that aren't configuration, and
   stores `self.config = config`. When the torch class's `__init__` calls `reset_parameters` (which reads the
   config, like `nn.Linear`), set it before `super().__init__(...)`.
5. **Build by calling the config.** Construct modules as `Component.Config(...)()`, children included
   (`self.up_projection = config.up_projection()`), never `Component(config=...)`. A module without a `Config`
   (like `RoPE`) is constructed directly.
6. **Unique class names.** Configs are registered by the class name for the `type` key, so two modules can't
   share a name.

## Example

```python
from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule


class ReLUSquared(BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> ReLUSquared:
        super().__init__()
        self.config = config


class ParameterizedLinear(nn.Linear, BaseModule):
    class Config(BuildableArgs):
        in_features: int
        out_features: int
        bias: bool = True

    def __init__(self, config: Config) -> ParameterizedLinear:
        # nn.Linear's __init__ calls reset_parameters, which reads the config
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)
```

## Checklist

- [ ] The module subclasses `BaseModule` (torch class first if it extends one).
- [ ] Its `Config` subclasses `BuildableArgs` or the shared base config of its kind.
- [ ] It is built by calling its config, children too.
- [ ] `tests/modeling_utils/base_test.py` passes (it fails for any `nn.Module` in `trainstation/` that isn't a
      `BaseModule`).
