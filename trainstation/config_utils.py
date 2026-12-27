from __future__ import annotations

import logging
from contextlib import contextmanager
from copy import deepcopy
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_serializer, model_validator

from trainstation.logging_utils import log_rank_0


class BaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    def model_dump(self, **kwargs) -> dict[str, Any]:
        # a field typed with a base config can hold a subclass config, dump all of its fields (pydantic dumps only
        # the fields of the annotated class by default)
        kwargs.setdefault("serialize_as_any", True)
        return super().model_dump(**kwargs)

    def model_dump_json(self, **kwargs) -> str:
        kwargs.setdefault("serialize_as_any", True)
        return super().model_dump_json(**kwargs)

    def to_dict(self) -> dict:
        copied = deepcopy(self)

        for key, value in copied:
            if isinstance(value, BaseArgs):
                result = value.to_dict()
            elif isinstance(value, list):
                result = []
                for v in value:
                    if isinstance(v, BaseArgs):
                        result.append(v.to_dict())
                    elif isinstance(v, Enum):
                        result.append(v.value)
                    elif isinstance(v, type):
                        result.append(v.__name__)
                    else:
                        result.append(v)
            elif isinstance(value, Enum):
                result = value.value
            elif isinstance(value, type):
                result = value.__name__
            elif isinstance(value, tuple):
                result = list(value)
            else:
                result = value

            setattr(copied, key, result)

        return vars(copied)

    @contextmanager
    def temporary_argument_value(self, name: str, value: Any):
        original_value = getattr(self, name)
        setattr(self, name, value)

        try:
            yield
        finally:
            setattr(self, name, original_value)

    def log_args(self) -> None:
        def _iterate_args_recursively(args: BaseArgs, prefix: str = "") -> None:
            result = []

            if isinstance(args, BaseArgs):
                args = vars(args)

            p = len(prefix)

            for k, v in args.items():
                suffix = "." * (48 - len(k) - p)

                if isinstance(v, (BaseArgs, dict)):
                    if isinstance(v, dict) and len(v) == 0:
                        result.append(f"{prefix}{k} {suffix} " + r"{}")
                    else:
                        kv_list_subargs = _iterate_args_recursively(v, prefix + " " * 4)
                        result.append(f"{prefix}{k}:\n" + "\n".join(kv_list_subargs))
                elif isinstance(v, list) and all([isinstance(v_, (BaseArgs, dict)) for v_ in v]):
                    kv_list_subargs = []
                    for v_ in v:
                        v_ = _iterate_args_recursively(v_, prefix + " " * 4)
                        kv_list_subargs.append(f"\n".join(v_))
                    result.append(
                        f"{prefix}{k}:\n" + ("\n" + " " * (p + 4) + "*" * (44 - p) + "\n").join(kv_list_subargs)
                    )
                else:
                    result.append(f"{prefix}{k} {suffix} " + str(v))

            result.sort(key=lambda x: x.lower())
            return result

        log_rank_0(logging.INFO, "------------------------ arguments ------------------------")
        for line in _iterate_args_recursively(self):
            line = line.split("\n")
            for l in line:
                log_rank_0(logging.INFO, l)
        log_rank_0(logging.INFO, "-------------------- end of arguments ---------------------")


# the configs of the `Buildable` classes, by the name of the class, to pick the config class of a `type` key
_BUILDABLE_CONFIGS: dict[str, type[BuildableArgs]] = {}


class BuildableArgs(BaseArgs):
    """config of a component, defined as the nested `Config` of the component's class (which subclasses `Buildable`)

    calling the config constructs the component as `owner(config=self, **kwargs)`, modules take only the config, the
    kwargs are for components built around objects that aren't configuration (like the parameters of an optimizer)

    configs of different components can share a base config (e.g. `PNorm.Config` subclasses `RMSNorm.Config`, both
    subclass `Normalization.Config`), a field typed with the base accepts any of them: a config object as is, or data
    (from YAML) with a `type` key naming the component (`{"type": "PNorm", ...}`), dumping a config adds the key
    """

    _owner: ClassVar[type | None] = None

    def __call__(self, **kwargs) -> Any:
        if self._owner is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no owner, define it as the `Config` of a `Buildable`"
            )

        return self._owner(config=self, **kwargs)

    def to_dict(self) -> dict:
        # the `type` key picks the component again when the dict is loaded (like `model_dump`)
        data = super().to_dict()
        return data if self._owner is None else {"type": self._owner.__name__, **data}

    def with_inferred(self, **values) -> BaseArgs:
        """copy of the config with the values the parent infers (like the index of a layer), they are
        private attributes (`_layer_idx: int | None = PrivateAttr(None)`) so they can't be set from the data and aren't
        dumped, the config itself is unchanged (it can be shared by every layer)

        Returns:
            BaseArgs: the copy
        """

        config = self.model_copy()
        for name, value in values.items():
            assert f"_{name}" in self.__private_attributes__, f"{name} isn't inferred by {type(self).__qualname__}"
            setattr(config, f"_{name}", value)

        return config

    def resolve(self, context: Any) -> BuildableArgs:
        """copy of the config with the initializers of its parameters (and of its children's) resolved with the
        values of the model (an `InitContext`), the model resolves its config once before building its modules, a
        config without initializers is unchanged

        Args:
            context (InitContext): values of the model

        Returns:
            BuildableArgs: the resolved config
        """

        return self

    def get_num_parameters(self, active: bool) -> int:
        """number of parameters of the component, or with `active` the parameters a token goes through, without
        building it: the sum of its child configs' counts, a config owning parameters adds its own

        Args:
            active (bool): count only the parameters a token goes through (a MoE's token goes through some experts)

        Returns:
            int: number of parameters
        """

        num_parameters = 0
        for name in type(self).model_fields:
            value = getattr(self, name)
            for child in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(child, BuildableArgs):
                    num_parameters += child.get_num_parameters(active=active)

        return num_parameters

    def get_num_flops(self, sequence_length: int, backward: bool) -> float:
        """FLOPs of the matmuls of the component on a sequence in forward, or with `backward` in backward, without
        building it: the sum of its child configs' counts, a config doing matmuls adds its own, the recomputation of
        activation checkpointing isn't counted

        Args:
            sequence_length (int): number of tokens of a sequence
            backward (bool): count the FLOPs of the backward instead of the forward

        Returns:
            float: FLOPs
        """

        num_flops = 0
        for name in type(self).model_fields:
            value = getattr(self, name)
            for child in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(child, BuildableArgs):
                    num_flops += child.get_num_flops(sequence_length, backward=backward)

        return num_flops

    @model_validator(mode="wrap")
    @classmethod
    def _validate_as_type(cls, data: Any, handler: Any) -> BuildableArgs:
        if not isinstance(data, dict) or "type" not in data:
            # a base config (e.g. `Normalization.Config`) builds nothing, the data has to name a component
            if isinstance(data, dict) and cls._owner is None:
                raise ValueError(f"`type` is needed to pick the {cls.__qualname__}")

            return handler(data)

        data = dict(data)
        name = data.pop("type")

        config_class = _BUILDABLE_CONFIGS.get(name)
        if config_class is None:
            raise ValueError(f"unexpected type ({name}), expected one of {sorted(_BUILDABLE_CONFIGS)}")

        if not issubclass(config_class, cls):
            raise ValueError(f"type ({name}) is not a {cls.__qualname__}")

        return handler(data) if config_class is cls else config_class.model_validate(data)

    @model_serializer(mode="wrap")
    def _serialize_with_type(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        return data if self._owner is None else {"type": self._owner.__name__, **data}


class Buildable:
    """mixin for a component configured by a nested `Config(BuildableArgs)`, makes calling the config construct it,
    components should always be constructed by calling their config (`Component.Config(...)()`)"""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        config_class = cls.__dict__.get("Config")
        if config_class is None:
            return

        assert issubclass(config_class, BuildableArgs), f"{cls.__name__}.Config should subclass BuildableArgs"
        config_class._owner = cls

        # the same class can be defined again (e.g. in a test), different classes can't share a name
        registered = _BUILDABLE_CONFIGS.get(cls.__name__)
        if registered is not None and registered._owner.__qualname__ != cls.__qualname__:
            raise ValueError(f"{cls.__name__} is already a Buildable ({registered._owner.__module__})")

        _BUILDABLE_CONFIGS[cls.__name__] = config_class
