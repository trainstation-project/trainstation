from tests.train_test import _training_config
from trainstation.arguments import TrainingArgs
from trainstation.checkpointing.lr_scheduler import _resume_learning_rate
from trainstation.modeling_utils import get_model_container
from trainstation.optimization import get_learning_rate, get_optimizer_container, get_scheduler_container


def _scheduler(args: TrainingArgs, optimizers):
    return get_scheduler_container(
        optimizer_container=optimizers,
        num_warmup_steps=args.lr_scheduler_args.num_warmup_steps,
        num_constant_steps=args.lr_scheduler_args.num_constant_steps,
        num_decay_steps=args.lr_scheduler_args.num_decay_steps,
        num_training_steps=args.training_parameters.num_training_steps,
        lr_decay_style=args.lr_scheduler_args.lr_decay_style,
        lr_decay_factor=args.lr_scheduler_args.lr_decay_factor,
        extra_lr_scheduler_args=args.lr_scheduler_args.extra_lr_scheduler_args,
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

    assert get_learning_rate(new_schedulers) == get_learning_rate(schedulers)

    optimizers.step()
    schedulers.step()
    new_optimizers.step()
    new_schedulers.step()

    assert get_learning_rate(new_schedulers) == get_learning_rate(schedulers)


def test_resume_learning_rate_restarts_the_schedule_from_the_loaded_learning_rate(tmp_path) -> None:
    args = TrainingArgs(**_training_config(tmp_path))

    optimizers, schedulers = _optimizers_and_schedulers(args)
    for _ in range(5):
        optimizers.step()
        schedulers.step()

    # the optimizer is loaded but the lr scheduler isn't
    new_optimizers, new_schedulers = _optimizers_and_schedulers(args)
    new_optimizers[0].load_state_dict(optimizers[0].state_dict())
    _resume_learning_rate(args, optimizer=new_optimizers[0], lr_scheduler=new_schedulers[0], iteration=5)

    # the schedule continues from the iteration with the loaded learning rate as the peak (to resume a new phase)
    assert new_schedulers[0].last_epoch == 5
    assert new_schedulers[0].base_lrs == [get_learning_rate(schedulers)]
    assert new_optimizers[0].param_groups[0]["initial_lr"] == args.optimizer_args[0].config["lr"]
