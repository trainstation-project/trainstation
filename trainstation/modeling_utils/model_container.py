from contextlib import nullcontext

import torch

from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.modeling_utils.transformer import Transformer


def get_model_container(args: TrainingArgs) -> ModelContainer:
    config = dict(args.model_args.pretrained_config)
    model_type = config.pop("model_type", None)
    assert model_type == "transformer", f"only model_type = transformer is supported at the moment, got ({model_type})"

    config = Transformer.Config(**config)

    # with efficient initialization, the parameters are materialized after the model is sharded
    with torch.device("meta") if args.model_args.efficient_initialization else nullcontext():
        model = config()

    return ModelContainer([model])
