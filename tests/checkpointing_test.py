import json
import os

import pytest
import torch
from torch.utils.cpp_extension import is_ninja_available

from tests.train_test import _get_losses, _run_pretraining, _training_config
from trainstation.arguments import UnshardingArgs
from trainstation.checkpointing import load_checkpoint_and_unshard
from trainstation.model_conversion import export_to_huggingface, load_pretrained
from trainstation.packages import is_transformers_available
from trainstation.unshard import unshard


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
@pytest.mark.parametrize("nproc", [1, 2])
def test_resumed_training_matches_uninterrupted_training(tmp_path, nproc: int) -> None:
    config = _training_config(tmp_path)
    config["save_args"]["save_interval"] = 20

    # 40 steps, checkpointed at 20 and 40
    output = _run_pretraining(tmp_path, nproc=nproc, config=config)
    train_losses = _get_losses(output, "train")

    save_path = config["save_args"]["save_path"]
    for iteration in [20, 40]:
        checkpoint = os.path.join(save_path, f"global_step{iteration}")
        # the model and the optimizer in a single DCP checkpoint (like the async save)
        assert os.path.isfile(os.path.join(checkpoint, "model_optimizer", ".metadata"))
        assert not os.path.exists(os.path.join(checkpoint, "model"))
        assert os.path.isfile(os.path.join(checkpoint, "lr_scheduler.pt"))
        assert os.path.isfile(os.path.join(checkpoint, "training_config.yml"))
        assert sorted(os.listdir(os.path.join(checkpoint, "rng_state"))) == [
            f"rng_state-{rank}.pt" for rank in range(nproc)
        ]

        with open(os.path.join(checkpoint, "metadata.json")) as f:
            metadata = json.load(f)

        # the dataloader's position is global, rank 0 saves it once
        with open(os.path.join(checkpoint, "dataloader.json")) as f:
            dataloader_state = json.load(f)

        global_batch_size = nproc * 2 * 2
        assert dataloader_state["consumed_samples"] == iteration * global_batch_size
        assert "consumed_samples" not in metadata
        assert metadata["accelerator"] == "cpu"
        assert metadata["world_size"] == nproc

    with open(os.path.join(save_path, "latest_checkpointed_iteration.json")) as f:
        assert json.load(f)["latest_checkpointed_iteration"] == 40

    # resumed from step 20 into a new save path, the steps 30 and 40 match the uninterrupted training
    config["load_args"] = {"load_path": save_path, "iteration": 20}
    config["save_args"]["save_path"] = f"{tmp_path}/resumed-checkpoints"

    resumed_output = _run_pretraining(tmp_path, nproc=nproc, config=config)
    resumed_train_losses = _get_losses(resumed_output, "train")

    assert "loading checkpoint saved at" in resumed_output
    assert "checkpoint loaded in" in resumed_output
    assert "checkpoint saved at 40 in" in resumed_output
    assert len(resumed_train_losses) == 2
    assert resumed_train_losses == pytest.approx(train_losses[2:], abs=1e-3)

    # unsharded on a single process, the model matches the checkpoint
    model, args_from_checkpoint, state = load_checkpoint_and_unshard(
        UnshardingArgs(load_args={"load_path": save_path}, unsharded_path=f"{tmp_path}/unsharded")
    )

    assert args_from_checkpoint.save_args.save_interval == 20
    assert state.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key]), key

    # the unsharded model is saved as a trainstation model, the toy model can be exported to llama
    unshard(UnshardingArgs(load_args={"load_path": save_path}, unsharded_path=f"{tmp_path}/unsharded"))
    unsharded_config, unsharded_state = load_pretrained(f"{tmp_path}/unsharded")

    assert unsharded_config == config["model_args"]["pretrained_config"]
    assert unsharded_state.keys() == state.keys()
    for key, value in state.items():
        assert torch.equal(unsharded_state[key], value), key

    if is_transformers_available():
        export_to_huggingface(f"{tmp_path}/unsharded", "llama", f"{tmp_path}/hf")


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_checkpoint_resumes_on_a_different_number_of_ranks(tmp_path) -> None:
    # saved on 2 ranks with 2 gradient accumulation steps, resumed on 1 rank with 4 (the same global batch, so the
    # same samples at every step)
    config = _training_config(tmp_path)
    config["save_args"]["save_interval"] = 20

    output = _run_pretraining(tmp_path, nproc=2, config=config)
    train_losses = _get_losses(output, "train")

    config["load_args"] = {"load_path": config["save_args"]["save_path"], "iteration": 20}
    config["save_args"]["save_path"] = f"{tmp_path}/resumed-checkpoints"
    config["training_parameters"]["gradient_accumulation_steps"] = 4

    resumed_output = _run_pretraining(tmp_path, nproc=1, config=config)
    resumed_train_losses = _get_losses(resumed_output, "train")

    assert "the RNG states aren't loaded" in resumed_output
    assert resumed_train_losses == pytest.approx(train_losses[2:], abs=1e-3)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_killswitch_stops_training_after_the_checkpoint(tmp_path) -> None:
    config = _training_config(tmp_path)
    config["save_args"]["save_interval"] = 20

    save_path = config["save_args"]["save_path"]
    os.makedirs(save_path)
    open(os.path.join(save_path, "KILLSWITCH"), "w").close()

    output = _run_pretraining(tmp_path, nproc=2, config=config)

    assert "KILLSWITCH found, stopping training after the checkpoint at 20" in output
    # logged at steps 10 and 20, no test evaluation after the killswitch
    assert len(_get_losses(output, "train")) == 2
    assert len(_get_losses(output, "test")) == 0

    assert os.path.isdir(os.path.join(save_path, "global_step20"))
    assert not os.path.exists(os.path.join(save_path, "global_step40"))
    with open(os.path.join(save_path, "latest_checkpointed_iteration.json")) as f:
        assert json.load(f)["latest_checkpointed_iteration"] == 20


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_resume_loads_only_the_model_from_a_checkpoint_with_the_optimizer(tmp_path) -> None:
    config = _training_config(tmp_path)
    config["save_args"]["save_interval"] = 20
    _run_pretraining(tmp_path, nproc=2, config=config)

    config["load_args"] = {
        "load_path": config["save_args"]["save_path"],
        "iteration": 20,
        "load_optimizer": False,
        "load_lr_scheduler": False,
    }
    config["save_args"]["save_path"] = f"{tmp_path}/resumed-checkpoints"

    output = _run_pretraining(tmp_path, nproc=2, config=config)

    assert "loading checkpoint saved at" in output
    assert len(_get_losses(output, "train")) == 2
