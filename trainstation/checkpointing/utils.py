from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict


def _load_without_distributed(checkpoint_id: str, keys: set[str] | None = None) -> dict:
    state_dict = {}
    _load_state_dict(
        state_dict,
        storage_reader=FileSystemReader(checkpoint_id),
        planner=_EmptyStateDictLoadPlanner(keys=keys),
        no_dist=True,
    )

    return state_dict
