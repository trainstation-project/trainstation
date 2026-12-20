---
name: base-module
description: Use whenever adding or changing an nn.Module in trainstation/. Every module subclasses BaseModule (nn.Module + Buildable), takes only its nested Config and is built by calling that config.
---

# Modules: subclass BaseModule

## Rules

1. **Every module is a `BaseModule`.** `BaseModule` (`trainstation/modeling_utils/base.py`) is `nn.Module` plus
   `Buildable`. Every `nn.Module` in `trainstation/` subclasses it, directly or through another trainstation
   module (`LMHead(Embedding)`). Never subclass `nn.Module` or `Buildable` directly for a module;
   `Buildable` alone is for components that aren't modules (the optimizers).
2. **Torch class first.** A module that extends a torch module lists it before `BaseModule`
   (`class Linear(nn.Linear, BaseModule)`), so the torch class's `__init__`, `forward` and
   `reset_parameters` come first in the MRO. A module that only needs `nn.Module` is `class MLP(BaseModule)`.
3. **Import path.** Inside `trainstation/modeling_utils` import it from its submodule
   (`from trainstation.modeling_utils.base import BaseModule`) to avoid import cycles; elsewhere use
   `from trainstation.modeling_utils import BaseModule`.
4. **Every module has a nested `Config`.** It defines `class Config(BuildableArgs)` (or a subclass of a shared
   base config like `Normalization.Config` or `Activation.Config`, so a `type` key can pick it), even a module
   with few settings (`RoPE.Config(max_position_embeddings=..., base=...)`).
5. **`__init__` takes only the config.** The signature is `def __init__(self, config: Config)`, with no other
   arguments. It stores `self.config = config`; when the torch class's `__init__` calls `reset_parameters` (which
   reads the config, like `nn.Linear`), set it before `super().__init__(...)`.
6. **Inferred values aren't configuration.** A value the parent infers (the layer index of a block, attention
   and MoE) is a private attribute of the child's config, `_layer_idx: int | None = PrivateAttr(None)`, so it can't
   be given in Python or YAML and isn't dumped. The parent sets it with `with_inferred`, which returns a copy (a
   config shared by every layer stays untouched): `block.with_inferred(layer_idx=i)()`. The module reads it from
   `config._layer_idx`. `with_inferred` fails on a config that doesn't declare the value, so a missing hop
   is an error, never a silent default. Only make a value a config field if a user should choose it.
7. **Initializers are resolved by the model.** A module only applies the initializers of its config
   (`self.config.weight_initializer(self.weight)`), it never computes an std from the model. A config with
   initializers or children implements `resolve(context)`, returning a copy with its initializers resolved (with the
   fan-in of each parameter: the input size of a linear, the embedding size of an embedding) and its children's
   `resolve`d, the default returns the config unchanged. The Transformer resolves its config once with an
   `InitContext(num_layers=..., m_width=...)` and builds its modules from the result (its `self.config` stays as
   given). `NormalInit(std=..., scale_by=[...])` multiplies the std by 1 / sqrt(2 * num_layers) (`depth`),
   1 / sqrt(m_width) (`width`) and 1 / sqrt(fan_in) (`fan_in`) when resolved, an unresolved `scale_by` fails when
   applied.
8. **Build by calling the config.** Construct modules as `Component.Config(...)()`, children included
   (`self.up_projection = config.up_projection()`), never `Component(config=...)` or `config(some_value=...)`.
   A config the parent fills in entirely from its own settings is built inside the parent and isn't a field of
   the parent's config; a config with settings of its own is a field, its inferred values set by the parent
   (`RoPE.Config` is the transformer's `position_embedding`, its `head_dim` is inferred from the attentions).
9. **Unique class names.** Configs are registered by the class name for the `type` key, so two modules can't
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


class Linear(nn.Linear, BaseModule):
    class Config(BuildableArgs):
        in_features: int
        out_features: int
        bias: bool = True
        weight_initializer: BaseInit.Config = Field(default_factory=get_torch_linear_weight_initializer)

        def resolve(self, context: InitContext) -> Linear.Config:
            return self.model_copy(
                update=dict(weight_initializer=self.weight_initializer.resolve(context, fan_in=self.in_features))
            )

    def __init__(self, config: Config) -> Linear:
        # nn.Linear's __init__ calls reset_parameters, which reads the config
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)
```

## Checklist

- [ ] The module subclasses `BaseModule` (torch class first if it extends one).
- [ ] It has a `Config` subclassing `BuildableArgs` or the shared base config of its kind.
- [ ] `__init__(self, config: Config)` takes nothing else.
- [ ] Values the parent infers are private attributes of the config set with `with_inferred`, not fields.
- [ ] Its initializers are applied as given and resolved by its config's `resolve` (children too).
- [ ] It is built by calling its config, children too.
- [ ] `tests/modeling_utils/base_test.py` passes (it fails for any `nn.Module` in `trainstation/` that isn't a
      `BaseModule`, has no `Config` or whose `__init__` takes more than the config).
