import torch

from tests.helpers import get_toy_transformer_config
from trainstation.containers import ModelContainer
from trainstation.eval import evaluate
from trainstation.modeling_utils import Transformer
from trainstation.parallel import ProcessGroupManager


_VOCAB_SIZE = 16


class _Dataloader:
    """a single batch of samples of the datasets of dataset_ids"""

    def __init__(self, dataset_ids: list[int]) -> None:
        self.dataset_ids = dataset_ids

    def reset(self) -> None:
        pass

    def __iter__(self):
        yield {
            "text": torch.randint(0, _VOCAB_SIZE, (len(self.dataset_ids), 7)),
            "is_padding": torch.zeros(len(self.dataset_ids), dtype=torch.bool),
            "dataset_id": torch.tensor(self.dataset_ids),
        }


class _Tracker:
    def __init__(self) -> None:
        self.tracked = []

    def track(self, values: dict, step: int, context: str) -> None:
        self.tracked.append((context, step, values))


def test_evaluate_tracks_the_progress_of_the_training_once() -> None:
    config = get_toy_transformer_config(vocab_size=_VOCAB_SIZE)
    config.pop("model_type")
    torch.manual_seed(0)
    model_container = ModelContainer([Transformer.Config(**config)()])
    experiments_tracker = _Tracker()

    # a single process, the totals aren't summed across ranks
    with ProcessGroupManager.set_dummy_data_parallel_world_size(1):
        evaluate(
            val_dataloaders=[_Dataloader([0, 1]), _Dataloader([0])],
            groups=[("web", ["web/a", "web/b"]), ("code", ["code/a"])],
            model_container=model_container,
            global_step=20,
            global_step_in_tokens=1280,
            global_step_in_model_flops=3.5e12,
            global_step_in_hardware_flops=4.5e12,
            experiments_tracker=experiments_tracker,
            context="val",
            torch_compile=False,
        )

    tracked = {key: value for context, step, values in experiments_tracker.tracked for key, value in values.items()}
    assert {context for context, _, _ in experiments_tracker.tracked} == {"val"}
    assert {step for _, step, _ in experiments_tracker.tracked} == {20}

    # every dataset, every group and all of them
    assert {key for key in tracked if key.endswith("loss")} == {
        "web/a-loss",
        "web/b-loss",
        "web-loss",
        "code-loss",
        "loss",
    }
    # the progress once, not for every group
    assert tracked["tokens"] == 1280
    assert tracked["model_flops"] == 3.5e12
    assert tracked["hardware_flops"] == 4.5e12
    assert not any(key.endswith(("-tokens", "-model_flops", "-hardware_flops")) for key in tracked)
