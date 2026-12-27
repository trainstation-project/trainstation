from __future__ import annotations

from typing import Any

import torch
from torch.distributed.tensor import DTensor, Replicate

from trainstation.config_utils import Buildable
from trainstation.optimization.optimizer.base import Optimizer


class AdamW(Optimizer, Buildable):
    class Config(Optimizer.Config):
        # coefficients of the running averages of the gradient and its square
        betas: tuple[float, float] = (0.9, 0.999)
        # added to the denominator for numerical stability
        eps: float = 1e-8
        # decoupled weight decay, the parameters are multiplied by (1 - lr * weight_decay), not used with hyperball
        weight_decay: float = 1e-2
        # whether the parameters use the hyperball update
        hyperball: bool = False
        # whether to maximize the objective instead of minimizing it
        maximize: bool = False

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert all(0 <= beta < 1 for beta in self.betas), f"invalid betas ({self.betas})"
            assert self.eps >= 0, f"invalid eps ({self.eps})"
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # the state of every parameter exists from the start (the same state as torch's AdamW)
        for param in self.params:
            state = self.state[param] = {}
            # the step counts are on the CPU (like torch's AdamW), reading them for the bias corrections doesn't
            # synchronize with the accelerator
            state["step"] = torch.zeros((), dtype=torch.float32)
            state["exp_avg"] = torch.zeros_like(param)
            state["exp_avg_sq"] = torch.zeros_like(param)

            if self.config.hyperball:
                # the norm of the whole parameter (replicated on every rank when the parameter is sharded)
                R = _get_norms([param])[0]
                if isinstance(R, DTensor):
                    R = R.full_tensor()
                state["radius"] = R

    @torch.no_grad()
    def step(self) -> None:
        params = [param for param in self.params if param.grad is not None]
        if len(params) == 0:
            return

        states = [self.state[param] for param in params]
        beta1, beta2 = self.config.betas
        hyperball = self.config.hyperball

        adamw(
            params=params,
            gradients=[param.grad for param in params],
            steps=[state["step"] for state in states],
            exp_avgs=[state["exp_avg"] for state in states],
            exp_avg_sqs=[state["exp_avg_sq"] for state in states],
            lr=self.lr,
            beta1=beta1,
            beta2=beta2,
            eps=self.config.eps,
            weight_decay=0 if hyperball else self.config.weight_decay,
            maximize=self.config.maximize,
            radii=[state["radius"] for state in states] if hyperball else None,
        )


@torch.no_grad()
def adamw(
    params: list[torch.Tensor],
    gradients: list[torch.Tensor],
    steps: list[torch.Tensor],
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    maximize: bool,
    radii: list[torch.Tensor] | None = None,
) -> None:
    """AdamW update of the parameters and the state (in place) with foreach ops, the gradients don't change, the ops
    are the ones of torch's foreach AdamW (so the results are the same), with radii the update of Adam on the
    hyperball (the weight decay isn't used)

    with a gradient g, the running averages m and v, the step t and the parameter p:
        g = -g if maximize
        t = t + 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g^2
        u = (m / (1 - beta1^t)) / (sqrt(v) / sqrt(1 - beta2^t) + eps)
    without radii (AdamW):
        p = p * (1 - lr * weight_decay)
        p = p - lr * u
    with the radius R of every parameter (Adam on the hyperball):
        p = p - lr * R * u / (||u|| + eps)
        p = R * p / (||p|| + eps)

    Args:
        params (list[torch.Tensor]): parameters
        gradients (list[torch.Tensor]): gradients of the parameters
        steps (list[torch.Tensor]): step counts of the parameters
        exp_avgs (list[torch.Tensor]): running averages of the gradients
        exp_avg_sqs (list[torch.Tensor]): running averages of the squared gradients
        lr (float): learning rate, with radii the parameters move by lr * R
        beta1 (float): coefficient of the running average of the gradient
        beta2 (float): coefficient of the running average of the squared gradient
        eps (float): added to the denominators for numerical stability
        weight_decay (float): decoupled weight decay, 0 with radii
        maximize (bool): whether to maximize the objective instead of minimizing it
        radii (list[torch.Tensor] | None, optional): norms the parameters are kept at (plain 0-d tensors, the same on
            every rank), None for AdamW. Defaults to None.
    """

    assert radii is None or weight_decay == 0, "the weight decay isn't used on the hyperball"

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
    bias_corrections2_sqrt = [(1 - beta2 ** step.item()) ** 0.5 for step in steps]

    denominators = torch._foreach_sqrt(exp_avg_sqs)
    torch._foreach_div_(denominators, bias_corrections2_sqrt)
    torch._foreach_add_(denominators, eps)

    if radii is None:
        torch._foreach_addcdiv_(params, exp_avgs, denominators, [-lr / correction for correction in bias_corrections1])
        return

    # a zero learning rate (like the first step of a warmup) leaves the parameters as they are
    if lr == 0:
        return

    # move along the normalized update by lr * R
    updates = torch._foreach_div(exp_avgs, bias_corrections1)
    torch._foreach_div_(updates, denominators)
    torch._foreach_div_(updates, torch._foreach_add(_get_norms(updates), eps))
    torch._foreach_mul_(updates, torch._foreach_mul(radii, -lr))
    torch._foreach_add_(params, updates)

    # project back on the sphere of radius R
    torch._foreach_div_(params, torch._foreach_add(_get_norms(params), eps))
    torch._foreach_mul_(params, radii)


@torch.no_grad()
def _get_norms(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """norms of whole tensors, the norms of sharded tensors (DTensors) are reduced over the shards and are replicated
    DTensors"""

    # DTensor's foreach norm doesn't take a dtype, the norms are in the dtype of the tensors
    norms = torch._foreach_norm(tensors)

    # the partial norms of all the sharded tensors are reduced together (asynchronously), they are waited on when used
    norms = [
        (
            norm.redistribute(placements=[Replicate()] * norm.device_mesh.ndim, async_op=True)
            if isinstance(norm, DTensor)
            else norm
        )
        for norm in norms
    ]

    return norms
