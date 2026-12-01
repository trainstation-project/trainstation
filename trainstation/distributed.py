from torch.distributed.fsdp import fully_shard

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.parallel import ProcessGroupManager


def wrap_model_container_for_distributed_training(
    args: TrainingArgs, model_container: ModelContainer
) -> ModelContainer:
    """moves the models to the accelerator and shards them across the data parallel ranks with FSDP-2, models are
    always sharded (even with a single data parallel rank) so parameters and gradients are always DTensors

    only data parallel training is supported at the moment, tensor and pipeline parallel need the model wrappers

    Args:
        args (TrainingArgs): training args
        model_container (ModelContainer): model container

    Returns:
        ModelContainer: the wrapped model container
    """

    assert args.distributed_args.tensor_parallel_world_size == 1, "tensor parallel is not supported yet"
    assert args.distributed_args.num_pipeline_stages == 1, "pipeline parallel is not supported yet"

    device = Accelerator.get_current_device()

    for i, model in enumerate(model_container):
        model = model.to(device)

        # ZeRO-3 frees the gathered parameters after forward, ZeRO-2 keeps them till backward
        fully_shard(
            model,
            mesh=ProcessGroupManager.get_data_parallel_mesh(),
            reshard_after_forward=args.distributed_args.stage == 3,
        )

        model_container[i] = model

    return model_container
