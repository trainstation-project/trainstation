import logging
from contextlib import contextmanager
from copy import deepcopy
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from trainstation.logging_utils import log_rank_0


class BaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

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


class BuildableArgs(BaseArgs):
    """config of a component, defined as the nested `Config` of the component's class (which subclasses `Buildable`)

    calling the config constructs the component as `owner(config=self, **kwargs)`, the kwargs are runtime values that
    aren't part of the configuration (like the sizes and the initialization of the parent model)
    """

    _owner: ClassVar[type | None] = None

    def __call__(self, **kwargs) -> Any:
        if self._owner is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no owner, define it as the `Config` of a `Buildable`"
            )

        return self._owner(config=self, **kwargs)


class Buildable:
    """mixin for a component configured by a nested `Config(BuildableArgs)`, makes calling the config construct it,
    components should always be constructed by calling their config (`Component.Config(...)()`)"""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        config_class = cls.__dict__.get("Config")
        if config_class is not None:
            assert issubclass(config_class, BuildableArgs), f"{cls.__name__}.Config should subclass BuildableArgs"
            config_class._owner = cls
