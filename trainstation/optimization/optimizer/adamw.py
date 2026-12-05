from __future__ import annotations

from typing import Any, Iterable

import torch

from trainstation.config_utils import Buildable
from trainstation.optimization.optimizer.base import Optimizer


class AdamW(Optimizer, Buildable):
    class Config(Optimizer.Config):
        # coefficients of the running averages of the gradient and its square
        betas: tuple[float, float] = (0.9, 0.999)
        # added to the denominator for numerical stability
        eps: float = 1e-8
        # decoupled weight decay, the parameters are multiplied by (1 - lr * weight_decay)
        weight_decay: float = 1e-2
        # whether to use the maximum of the running averages of the squared gradient (AMSGrad)
        amsgrad: bool = False
        # whether to maximize the objective instead of minimizing it
        maximize: bool = False

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert all(0 <= beta < 1 for beta in self.betas), f"invalid betas ({self.betas})"
            assert self.eps >= 0, f"invalid eps ({self.eps})"
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"

    def __init__(self, config: Config, params: Iterable) -> AdamW:
        self.config = config

        super().__init__(
            params,
            dict(
                lr=config.lr,
                betas=config.betas,
                eps=config.eps,
                weight_decay=config.weight_decay,
                amsgrad=config.amsgrad,
                maximize=config.maximize,
            ),
        )

        # the state exists from the start (the same state as torch's AdamW)
        for group in self.param_groups:
            self._init_missing_state([param for param in group["params"] if param.requires_grad], group["amsgrad"])

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            params = [param for param in group["params"] if param.grad is not None]
            if len(params) == 0:
                continue

            # parameters that weren't trainable when the optimizer was created
            self._init_missing_state(params, group["amsgrad"])

            states = [self.state[param] for param in params]
            beta1, beta2 = group["betas"]

            adamw(
                params=params,
                gradients=[param.grad for param in params],
                steps=[state["step"] for state in states],
                exp_avgs=[state["exp_avg"] for state in states],
                exp_avg_sqs=[state["exp_avg_sq"] for state in states],
                max_exp_avg_sqs=[state["max_exp_avg_sq"] for state in states] if group["amsgrad"] else None,
                lr=group["lr"],
                beta1=beta1,
                beta2=beta2,
                eps=group["eps"],
                weight_decay=group["weight_decay"],
                maximize=group["maximize"],
            )

    def _init_missing_state(self, params: list[torch.Tensor], amsgrad: bool) -> None:
        for param in params:
            state = self.state[param]
            if len(state) > 0:
                continue

            # the step counts are on the CPU (like torch's AdamW), reading them for the bias corrections doesn't
            # synchronize with the accelerator
            state["step"] = torch.zeros((), dtype=torch.float32)
            state["exp_avg"] = torch.zeros_like(param)
            state["exp_avg_sq"] = torch.zeros_like(param)

            if amsgrad:
                state["max_exp_avg_sq"] = torch.zeros_like(param)


@torch.no_grad()
def adamw(
    params: list[torch.Tensor],
    gradients: list[torch.Tensor],
    steps: list[torch.Tensor],
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    max_exp_avg_sqs: list[torch.Tensor] | None,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    maximize: bool,
) -> None:
    """AdamW update of the parameters and the state (in place) with foreach ops, the gradients don't change, the ops
    are the ones of torch's foreach AdamW (so the results are the same)

    with a gradient g, the running averages m and v, the step t and the parameter p:
        g = -g if maximize
        t = t + 1
        p = p * (1 - lr * weight_decay)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g^2
        v_max = max(v_max, v) with AMSGrad (used instead of v below)
        p = p - lr / (1 - beta1^t) * m / (sqrt(v / (1 - beta2^t)) + eps)

    Args:
        params (list[torch.Tensor]): parameters
        gradients (list[torch.Tensor]): gradients of the parameters
        steps (list[torch.Tensor]): step counts of the parameters
        exp_avgs (list[torch.Tensor]): running averages of the gradients
        exp_avg_sqs (list[torch.Tensor]): running averages of the squared gradients
        max_exp_avg_sqs (list[torch.Tensor] | None): maximums of the running averages of the squared gradients, None
            without AMSGrad
        lr (float): learning rate
        beta1 (float): coefficient of the running average of the gradient
        beta2 (float): coefficient of the running average of the squared gradient
        eps (float): added to the denominator for numerical stability
        weight_decay (float): decoupled weight decay
        maximize (bool): whether to maximize the objective instead of minimizing it
    """

    # returns new tensors, the gradients of the parameters don't change
    if maximize:
        gradients = torch._foreach_neg(gradients)

    torch._foreach_add_(steps, 1)

    if weight_decay != 0:
        torch._foreach_mul_(params, 1 - lr * weight_decay)

    torch._foreach_lerp_(exp_avgs, gradients, 1 - beta1)
    torch._foreach_mul_(exp_avg_sqs, beta2)
    torch._foreach_addcmul_(exp_avg_sqs, gradients, gradients, 1 - beta2)

    # the steps are on the CPU, reading them doesn't synchronize with the accelerator
    bias_corrections1 = [1 - beta1 ** step.item() for step in steps]
    bias_corrections2 = [1 - beta2 ** step.item() for step in steps]

    step_sizes = [-lr / bias_correction1 for bias_correction1 in bias_corrections1]
    bias_corrections2_sqrt = [bias_correction2**0.5 for bias_correction2 in bias_corrections2]

    if max_exp_avg_sqs is None:
        denominators = torch._foreach_sqrt(exp_avg_sqs)
    else:
        torch._foreach_maximum_(max_exp_avg_sqs, exp_avg_sqs)
        denominators = torch._foreach_sqrt(max_exp_avg_sqs)

    torch._foreach_div_(denominators, bias_corrections2_sqrt)
    torch._foreach_add_(denominators, eps)
    torch._foreach_addcdiv_(params, exp_avgs, denominators, step_sizes)
