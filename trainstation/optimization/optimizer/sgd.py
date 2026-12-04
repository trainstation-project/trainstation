from __future__ import annotations

from typing import Any, Iterable

import torch

from trainstation.config_utils import Buildable
from trainstation.optimization.optimizer.base import Optimizer


class SGD(Optimizer, Buildable):
    class Config(Optimizer.Config):
        # momentum factor, 0 disables the momentum buffer
        momentum: float = 0
        # dampening of the gradient added to the momentum buffer
        dampening: float = 0
        # coupled (L2) weight decay, added to the gradient
        weight_decay: float = 0
        # whether to use Nesterov momentum
        nesterov: bool = False
        # whether to maximize the objective instead of minimizing it
        maximize: bool = False

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.momentum >= 0, f"invalid momentum ({self.momentum})"
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"
            assert not self.nesterov or (
                self.momentum > 0 and self.dampening == 0
            ), "nesterov needs a momentum and zero dampening"

    def __init__(self, config: Config, params: Iterable) -> SGD:
        self.config = config

        super().__init__(
            params,
            dict(
                lr=config.lr,
                momentum=config.momentum,
                dampening=config.dampening,
                weight_decay=config.weight_decay,
                nesterov=config.nesterov,
                maximize=config.maximize,
                step=0,
            ),
        )

        for group in self.param_groups:
            if group["momentum"] == 0:
                continue

            for param in group["params"]:
                if param.requires_grad:
                    self.state[param]["momentum_buffer"] = torch.zeros_like(param)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            params = [param for param in group["params"] if param.grad is not None]
            if len(params) == 0:
                continue

            if group["momentum"] != 0:
                for param in params:
                    # a parameter that wasn't trainable when the optimizer was created
                    if "momentum_buffer" not in self.state[param]:
                        self.state[param]["momentum_buffer"] = torch.zeros_like(param)

            sgd(
                params=params,
                gradients=[param.grad for param in params],
                momentum_buffers=(
                    [self.state[param]["momentum_buffer"] for param in params] if group["momentum"] != 0 else None
                ),
                lr=group["lr"],
                momentum=group["momentum"],
                # with a zero buffer, the first step sets the buffer to the gradient (like torch's SGD)
                dampening=0 if group["step"] == 0 else group["dampening"],
                weight_decay=group["weight_decay"],
                nesterov=group["nesterov"],
                maximize=group["maximize"],
            )

            group["step"] += 1


@torch.no_grad()
def sgd(
    params: list[torch.Tensor],
    gradients: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor] | None,
    lr: float,
    momentum: float,
    dampening: float,
    weight_decay: float,
    nesterov: bool,
    maximize: bool,
) -> None:
    """SGD update of the parameters and the momentum buffers (in place) with foreach ops, the gradients don't change

    with a gradient g, a momentum buffer b and the parameter p:
        g = -g if maximize
        g = g + weight_decay * p
        b = momentum * b + (1 - dampening) * g
        g = g + momentum * b if nesterov else b
        p = p - lr * g

    Args:
        params (list[torch.Tensor]): parameters
        gradients (list[torch.Tensor]): gradients of the parameters
        momentum_buffers (list[torch.Tensor] | None): momentum buffers of the parameters (zero at the start),
            None without momentum
        lr (float): learning rate
        momentum (float): momentum factor, 0 disables the momentum buffer
        dampening (float): dampening of the gradient added to the momentum buffer
        weight_decay (float): coupled (L2) weight decay, added to the gradient
        nesterov (bool): whether to use Nesterov momentum
        maximize (bool): whether to maximize the objective instead of minimizing it
    """

    # the ops below return new tensors, the gradients of the parameters don't change
    if maximize:
        gradients = torch._foreach_neg(gradients)

    if weight_decay != 0:
        gradients = torch._foreach_add(gradients, params, alpha=weight_decay)

    if momentum != 0:
        torch._foreach_mul_(momentum_buffers, momentum)
        torch._foreach_add_(momentum_buffers, gradients, alpha=1 - dampening)

        if nesterov:
            gradients = torch._foreach_add(gradients, momentum_buffers, alpha=momentum)
        else:
            gradients = momentum_buffers

    torch._foreach_add_(params, gradients, alpha=-lr)
