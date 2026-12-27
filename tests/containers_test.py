import torch
import torch.nn as nn
from torch.distributed.checkpoint.stateful import Stateful

from tests.helpers import get_optimizer
from trainstation.containers import ModelContainer
from trainstation.optimization import LinearScheduler, OptimizerContainer
from trainstation.optimization.lr_scheduler import LRSchedulerContainer
from trainstation.optimization.optimizer import SGD


def _models(n: int = 2) -> list[nn.Module]:
    return [nn.Linear(2, 2) for _ in range(n)]


def test_container_behaves_like_a_list() -> None:
    models = _models(3)
    container = ModelContainer(models)

    assert len(container) == 3
    assert list(container) == models
    assert container[1] is models[1]
    assert container[-1] is models[-1]

    replacement = nn.Linear(2, 2)
    container[1] = replacement

    assert container[1] is replacement
    assert str(container) == str(container.model_list)


def test_container_can_be_iterated_more_than_once() -> None:
    container = ModelContainer(_models())
    assert list(container) == list(container)


def test_empty_container() -> None:
    container = ModelContainer([])

    assert len(container) == 0
    assert list(container) == []


def test_model_container_train_and_eval() -> None:
    container = ModelContainer(_models())

    assert container.eval() is None
    assert not any(model.training for model in container)

    assert container.train() is None
    assert all(model.training for model in container)


def _optimizer_container(models: list[nn.Module], lr: float = 1.0) -> OptimizerContainer:
    return OptimizerContainer({str(i): get_optimizer(SGD.Config(lr=lr), model) for i, model in enumerate(models)})


def _schedulers(optimizers: OptimizerContainer) -> LRSchedulerContainer:
    # the lr decays linearly to 0 in 4 steps
    config = LinearScheduler.Config(num_warmup_steps=0, num_decay_steps=4, lr_decay_factor=0)
    return LRSchedulerContainer([config(optimizer=optimizer) for optimizer in optimizers])


def test_optimizer_container_steps_every_optimizer() -> None:
    models = _models()
    optimizers = _optimizer_container(models)
    initial = [model.weight.detach().clone() for model in models]

    for model in models:
        model(torch.ones(1, 2)).sum().backward()

    optimizers.step()

    for model, weight in zip(models, initial):
        assert not torch.equal(model.weight, weight)


def test_optimizer_container_zero_grad_clears_every_model() -> None:
    models = _models()
    optimizers = _optimizer_container(models)

    for model in models:
        model(torch.ones(1, 2)).sum().backward()

    assert all(model.weight.grad is not None for model in models)

    optimizers.zero_grad()

    # set_to_none is the default
    assert all(model.weight.grad is None for model in models)


def test_lr_scheduler_container_steps_every_scheduler() -> None:
    models = _models()
    optimizers = _optimizer_container(models)
    schedulers = _schedulers(optimizers)

    optimizers.step()
    schedulers.step()

    assert [scheduler.get_last_lr() for scheduler in schedulers] == [0.75, 0.75]
    assert [optimizer.lr for optimizer in optimizers] == [0.75, 0.75]


def test_containers_are_stateful() -> None:
    for container_class in [ModelContainer, OptimizerContainer, LRSchedulerContainer]:
        assert issubclass(container_class, Stateful)

    # the optimizer container shares step with the lr scheduler container, not its state dict
    assert not issubclass(OptimizerContainer, LRSchedulerContainer)


def test_model_container_state_dict_round_trip() -> None:
    container = ModelContainer([nn.Sequential(nn.Linear(2, 2)), nn.Sequential(nn.Linear(2, 2))])
    state_dict = container.state_dict()

    # the models' state dicts are merged, models with the same parameter names would collide
    assert state_dict.keys() == {"0.weight", "0.bias"}

    new_container = ModelContainer([nn.Linear(2, 2)])
    new_container.load_state_dict({"weight": torch.ones(2, 2), "bias": torch.zeros(2)})

    assert torch.equal(new_container[0].weight, torch.ones(2, 2))


def test_lr_scheduler_container_state_dict_round_trip() -> None:
    optimizers = _optimizer_container(_models())
    schedulers = _schedulers(optimizers)
    for _ in range(3):
        optimizers.step()
        schedulers.step()

    new_schedulers = _schedulers(_optimizer_container(_models()))
    new_schedulers.load_state_dict(schedulers.state_dict())

    assert [scheduler.last_epoch for scheduler in new_schedulers] == [3, 3]
    assert [scheduler.get_last_lr() for scheduler in new_schedulers] == [0.25, 0.25]
