from __future__ import annotations

import torch
from torch.distributed import ReduceOp
from torch.utils._pytree import register_pytree_node

from trainstation.parallel import ProcessGroupManager


class MetricsTrackingDict:
    def __init__(self, data: dict) -> MetricsTrackingDict:
        self.data = data

    def __add__(self, x: MetricsTrackingDict | dict | float | int) -> MetricsTrackingDict:
        if isinstance(x, (MetricsTrackingDict, dict)):
            if isinstance(x, MetricsTrackingDict):
                x = x.data

            for key, value in x.items():
                self.data[key] = self.data.get(key, 0) + value
        elif isinstance(x, (int, float)):
            for key in self.data:
                self.data[key] += x
        else:
            raise ValueError()

        return self

    def __truediv__(self, x: MetricsTrackingDict | dict | float | int) -> MetricsTrackingDict:
        if isinstance(x, (MetricsTrackingDict, dict)):
            if isinstance(x, MetricsTrackingDict):
                x = x.data

            for key, value in x.items():
                self.data[key] = self.data.get(key, 0) / value
        elif isinstance(x, (int, float)):
            for key in self.data:
                self.data[key] = self.data[key] / x
        else:
            raise ValueError()

        return self

    def all_reduce(self, average: bool = True) -> MetricsTrackingDict:
        """averages (or sums) the metrics across the data parallel ranks, values need to be tensors

        Args:
            average (bool, optional): average the metrics if True, sum them otherwise. Defaults to True.

        Returns:
            MetricsTrackingDict: the reduced metrics
        """

        if ProcessGroupManager.get_data_parallel_world_size() == 1:
            return self

        # stack the values with the same shape so they share a single all-reduce
        keys_by_shape: dict[torch.Size, list[str]] = {}
        for key in self:
            keys_by_shape.setdefault(self[key].shape, []).append(key)

        for keys in keys_by_shape.values():
            tensor = torch.stack([self[key] for key in keys])

            torch.distributed.all_reduce(tensor, op=ReduceOp.SUM, group=ProcessGroupManager.get_data_parallel_group())
            if average:
                tensor = tensor * (1 / ProcessGroupManager.get_data_parallel_world_size())

            for i, key in enumerate(keys):
                self[key] = tensor[i]

        return self

    def get_dict(self) -> dict:
        return self.data

    def __iter__(self):
        for key in self.data:
            yield key

    def __getitem__(self, key: str) -> float:
        return self.data[key]

    def __setitem__(self, key: str, value: float) -> None:
        self.data[key] = value

    def __repr__(self) -> str:
        x = ""
        for key in self.data:
            x += f"{key} = {self[key]}\n"
        return x.rstrip()


# FSDP2 relies on pytree to find the tensors in a module's forward output so it can attach the
# hook that re-gathers root-level parameters before backward. Without this registration, tensors
# nested inside a MetricsTrackingDict (e.g. the loss) are invisible to FSDP2, and root parameters
# that aren't part of a nested fully_shard'd block (e.g. tied embeddings, lm_head) stay resharded
# with zero-size storage when backward runs, raising a `setStorage ... storage size 0` error.
register_pytree_node(
    MetricsTrackingDict,
    lambda instance: (list(instance.data.values()), list(instance.data.keys())),
    lambda values, keys: MetricsTrackingDict(dict(zip(keys, values))),
)
