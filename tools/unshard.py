from trainstation.arguments import UnshardingArgs, get_args
from trainstation.checkpointing import load_checkpoint_and_unshard
from trainstation.model_conversion import save_pretrained
from trainstation.utils import string_to_torch_dtype


def unshard(args: UnshardingArgs) -> None:
    """saves the model of a checkpoint as a trainstation model (`config.yml` and `model.safetensors`) in
    `unsharded_path`, in the dtype of `mixed_precision_args`, it can be exported to HF with `export_to_huggingface`

    Args:
        args (UnshardingArgs): arguments
    """

    _, args_from_checkpoint, state = load_checkpoint_and_unshard(args)
    dtype = string_to_torch_dtype(args.mixed_precision_args.dtype)

    save_pretrained(
        args.unsharded_path,
        config=args_from_checkpoint.model_args.pretrained_config,
        state_dict={name: tensor.to(dtype) for name, tensor in state.items()},
    )


def main() -> None:
    unshard(get_args(UnshardingArgs))


if __name__ == "__main__":
    main()
