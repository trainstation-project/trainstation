import pytest

from tests.train_test import _training_config
from trainstation.arguments import TrainingArgs
from trainstation.checkpointing.lr_scheduler import _resume_learning_rate
from trainstation.modeling_utils import get_model_container
from trainstation.optimization import get_optimizer_container, get_scheduler_container


def _scheduler(args: TrainingArgs, optimizers):
    return get_scheduler_container(
        optimizer_container=optimizers,
        config=args.lr_scheduler_args,
        num_training_steps=args.training_parameters.num_training_steps,
    )


def _optimizers_and_schedulers(args: TrainingArgs):
    optimizers = get_optimizer_container(args.optimizer_args, get_model_container(args))
    return optimizers, _scheduler(args, optimizers)


def test_lr_scheduler_saver_round_trip(tmp_path) -> None:
    args = TrainingArgs(**_training_config(tmp_path))

    optimizers, schedulers = _optimizers_and_schedulers(args)
    for _ in range(5):
        optimizers.step()
        schedulers.step()

    new_optimizers, new_schedulers = _optimizers_and_schedulers(args)
    new_schedulers.load_state_dict(schedulers.state_dict())

    assert [scheduler.get_last_lr() for scheduler in new_schedulers] == [
        scheduler.get_last_lr() for scheduler in schedulers
    ]

    optimizers.step()
    schedulers.step()
    new_optimizers.step()
    new_schedulers.step()

    assert [scheduler.get_last_lr() for scheduler in new_schedulers] == [
        scheduler.get_last_lr() for scheduler in schedulers
    ]


def _resume(args: TrainingArgs, iteration: int | None):
    """trains 5 steps, then a new optimizer loads the optimizer's state but the lr scheduler isn't loaded, its schedule
    is restarted from the loaded learning rate"""

    optimizers, schedulers = _optimizers_and_schedulers(args)
    for _ in range(5):
        optimizers.step()
        schedulers.step()

    new_optimizers, new_schedulers = _optimizers_and_schedulers(args)
    list(new_optimizers)[0].load_state_dict(list(optimizers)[0].state_dict())
    _resume_learning_rate(args, lr_scheduler=new_schedulers[0], iteration=iteration)

    return optimizers, schedulers, new_optimizers, new_schedulers


def test_resume_learning_rate_restarts_the_schedule_from_the_loaded_learning_rate(tmp_path) -> None:
    args = TrainingArgs(**_training_config(tmp_path))
    _, schedulers, new_optimizers, new_schedulers = _resume(args, iteration=5)
    new_optimizer = list(new_optimizers)[0]

    # the schedule continues from the iteration with the loaded learning rate as the peak (to resume a new phase)
    loaded_lr = schedulers[0].get_last_lr()
    assert new_schedulers[0].last_epoch == 5
    assert new_schedulers[0].base_lr == loaded_lr
    assert new_optimizer.lr == loaded_lr * new_schedulers[0]._lr_lambda(5)
    # the optimizer's config is unchanged
    assert new_optimizer.config.lr == args.optimizer_args[0].config.lr


def test_resume_learning_rate_without_the_starting_iteration_restarts_from_the_first_step(tmp_path) -> None:
    args = TrainingArgs(**_training_config(tmp_path))
    _, schedulers, new_optimizers, new_schedulers = _resume(args, iteration=None)

    # the warmup starts again (from 0) up to the loaded learning rate
    assert new_schedulers[0].last_epoch == 0
    assert new_schedulers[0].base_lr == schedulers[0].get_last_lr()
    assert list(new_optimizers)[0].lr == 0


def test_the_resumed_schedule_is_the_schedule_scaled_by_the_loaded_learning_rate(tmp_path) -> None:
    args = TrainingArgs(**_training_config(tmp_path))
    optimizers, schedulers, new_optimizers, new_schedulers = _resume(args, iteration=5)
    scale = schedulers[0].get_last_lr() / args.optimizer_args[0].config.lr

    for _ in range(3):
        for optimizer_container, scheduler_container in [(optimizers, schedulers), (new_optimizers, new_schedulers)]:
            optimizer_container.step()
            scheduler_container.step()

        assert new_schedulers[0].last_epoch == schedulers[0].last_epoch
        assert new_schedulers[0].get_last_lr() == pytest.approx(scale * schedulers[0].get_last_lr())


def test_the_power_scheduler_resumes_on_its_power_law(tmp_path) -> None:
    # below the cap the learning rate a * step ^ b doesn't depend on the base lr, the schedule continues unchanged
    config = _training_config(tmp_path)
    config["lr_scheduler_args"] = {"type": "PowerScheduler", "num_warmup_steps": 2, "a": 0.02, "b": -0.5}
    args = TrainingArgs(**config)
    assert args.optimizer_args[0].config.lr == 1e-2

    optimizers, schedulers, new_optimizers, new_schedulers = _resume(args, iteration=5)
    assert new_schedulers[0].get_last_lr() == pytest.approx(schedulers[0].get_last_lr())

    for _ in range(3):
        for optimizer_container, scheduler_container in [(optimizers, schedulers), (new_optimizers, new_schedulers)]:
            optimizer_container.step()
            scheduler_container.step()

        step = schedulers[0].last_epoch
        assert new_schedulers[0].get_last_lr() == pytest.approx(schedulers[0].get_last_lr())
        assert schedulers[0].get_last_lr() == pytest.approx(0.02 * step**-0.5)
