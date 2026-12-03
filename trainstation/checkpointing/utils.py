import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
from torch.distributed.checkpoint.stateful import Stateful


def _dcp_load(saver: Stateful, checkpoint_id: str) -> None:
    # DCP loads in place into the tensors of the state dict
    state_dict = {"state": saver.state_dict()}
    dcp.load(state_dict, checkpoint_id=checkpoint_id)
    saver.load_state_dict(state_dict["state"])


def _load_without_distributed(checkpoint_id: str) -> dict:
    """loads a whole (unsharded) state dict saved with DCP on a single process"""

    state_dict = {}
    _load_state_dict(
        state_dict,
        storage_reader=FileSystemReader(checkpoint_id),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )

    return state_dict["state"]
