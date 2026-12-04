---
name: base-module
description: Use whenever adding or changing an nn.Module in trainstation/. Every module subclasses BaseModule (nn.Module + Buildable), takes only its nested Config and is built by calling that config.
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
4. **Every module has a nested `Config`.** It defines `class Config(BuildableArgs)` (or a subclass of a shared
   base config like `Normalization.Config` or `Activation.Config`, so a `type` key can pick it), even a module
   with few settings (`RoPE.Config(head_dim=..., max_position_embeddings=..., base=...)`).
5. **`__init__` takes only the config.** The signature is `def __init__(self, config: Config)`, with no other
   arguments. It stores `self.config = config`; when the torch class's `__init__` calls `reset_parameters` (which
   reads the config, like `nn.Linear`), set it before `super().__init__(...)`.
6. **Inferred values aren't configuration.** A value the parent infers or that the model fixes (the layer index
   of a block, attention and MoE; the attention being causal in a causal language model) is a private attribute
   of the child's config, `_layer_idx: int | None = PrivateAttr(None)`, so it can't be given in Python or YAML and
   isn't dumped. The parent sets it with `with_inferred`, which returns a
   copy (a config shared by every layer stays untouched): `block.with_inferred(layer_idx=i)()`. The module reads
   it from `config._layer_idx`. A value needed deeper down (the number of layers, `m_width`) is passed the same way
   at every hop: the Transformer to the blocks, each block to its attention and MLP block, each of those to its
   linears.
   `with_inferred` fails on a config that doesn't declare the value, so a missing hop is an error, never a silent
   default. The Transformer passes the number of layers and `m_width` this way, and the linears build their
   initializers with `get_initializer`, passing the depth scale 1 / sqrt(2 * num_layers) (`get_depth_scale`) and the
   width scale 1 / sqrt(m_width) (`get_width_scale`): a `ScaledNormalInit` multiplies its std by a private `_scale`,
   `DepthScaledNormalInit` gets the depth scale, `MupNormalInit` the width scale and `DepthScaledMupNormalInit`
   both, the other initializers have none. Building them gives the plain `NormalInit` of the scaled std. Only make a value a config field if a user
   should choose it.
7. **Build by calling the config.** Construct modules as `Component.Config(...)()`, children included
   (`self.up_projection = config.up_projection()`), never `Component(config=...)` or `config(some_value=...)`.
   A config the parent fills in entirely from its own settings (`RoPE.Config` from the transformer's
   `rope_theta`) is built inside the parent and isn't a field of the parent's config.
8. **Unique class names.** Configs are registered by the class name for the `type` key, so two modules can't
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
- [ ] It has a `Config` subclassing `BuildableArgs` or the shared base config of its kind.
- [ ] `__init__(self, config: Config)` takes nothing else.
- [ ] Values the parent infers are private attributes of the config set with `with_inferred`, not fields.
- [ ] It is built by calling its config, children too.
- [ ] `tests/modeling_utils/base_test.py` passes (it fails for any `nn.Module` in `trainstation/` that isn't a
      `BaseModule`, has no `Config` or whose `__init__` takes more than the config).
