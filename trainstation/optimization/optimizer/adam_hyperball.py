from __future__ import annotations

from typing import Any, Iterable

import torch
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.tensor import DTensor, Replicate

from trainstation.config_utils import Buildable
from trainstation.optimization.optimizer.adamw import adamw
from trainstation.optimization.optimizer.base import Optimizer


class AdamHyperball(Optimizer, Buildable):
    """Adam on the hyperball: the parameters of the param groups with `hyperball` keep the norm they had at their first
    step, every step moves them by lr * R along the normalized Adam update and projects them back on the sphere of
    radius R (the weight decay isn't used), the other param groups are trained with AdamW"""

    class Config(Optimizer.Config):
        # coefficients of the running averages of the gradient and its square
        betas: tuple[float, float] = (0.9, 0.95)
        # added to the denominators for numerical stability
        eps: float = 1e-10
        # decoupled weight decay of the param groups without hyperball
        weight_decay: float = 0.1
        # whether the param groups use the hyperball update, set per param group with `params_group_kwargs`
        hyperball: bool = False
        # whether to maximize the objective instead of minimizing it
        maximize: bool = False

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert all(0 <= beta < 1 for beta in self.betas), f"invalid betas ({self.betas})"
            assert self.eps >= 0, f"invalid eps ({self.eps})"
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"

    def __init__(self, config: Config, params: Iterable) -> AdamHyperball:
        self.config = config

        super().__init__(
            params,
            dict(
                lr=config.lr,
                betas=config.betas,
                eps=config.eps,
                weight_decay=config.weight_decay,
                hyperball=config.hyperball,
                maximize=config.maximize,
            ),
        )

        # the state of every trainable parameter exists from the start, the radius is set at the first step (after a
        # checkpoint is loaded)
        for group in self.param_groups:
            for param in group["params"]:
                if not param.requires_grad:
                    continue

                state = self.state[param]
                # the step counts are on the CPU (like torch's AdamW), reading them doesn't synchronize with the
                # accelerator
                state["step"] = torch.zeros((), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)

                if group["hyperball"]:
                    # the norm of the whole parameter (replicated on every rank when the parameter is sharded)
                    R = _get_norms([param])[0]
                    if isinstance(R, DTensor):
                        R = R.full_tensor()
                    state["radius"] = R

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            params = [param for param in group["params"] if param.grad is not None]
            if len(params) == 0:
                continue

            states = [self.state[param] for param in params]
            beta1, beta2 = group["betas"]

            kwargs = dict(
                params=params,
                gradients=[param.grad for param in params],
                steps=[state["step"] for state in states],
                exp_avgs=[state["exp_avg"] for state in states],
                exp_avg_sqs=[state["exp_avg_sq"] for state in states],
                lr=group["lr"],
                beta1=beta1,
                beta2=beta2,
                eps=group["eps"],
                maximize=group["maximize"],
            )

            if group["hyperball"]:
                # the radius is the norm of the parameter at its first step
                first_step = [i for i, state in enumerate(states) if state["step"].item() == 0]
                if len(first_step) > 0:
                    for i, norm in zip(first_step, _get_norms([params[i] for i in first_step])):
                        states[i]["radius"].copy_(norm)

                adam_hyperball(**kwargs, radii=[state["radius"] for state in states])
            else:
                adamw(**kwargs, max_exp_avg_sqs=None, weight_decay=group["weight_decay"])


@torch.no_grad()
def adam_hyperball(
    params: list[torch.Tensor],
    gradients: list[torch.Tensor],
    steps: list[torch.Tensor],
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    radii: list[torch.Tensor],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    maximize: bool,
) -> None:
    """Adam hyperball update of the parameters and the state (in place) with foreach ops, the gradients don't change

    with a gradient g, the running averages m and v, the step t, the parameter p and its radius R:
        g = -g if maximize
        t = t + 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g^2
        u = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
        p = p - lr * R * u / (||u|| + eps)
        p = R * p / (||p|| + eps)

    Args:
        params (list[torch.Tensor]): parameters
        gradients (list[torch.Tensor]): gradients of the parameters
        steps (list[torch.Tensor]): step counts of the parameters
        exp_avgs (list[torch.Tensor]): running averages of the gradients
        exp_avg_sqs (list[torch.Tensor]): running averages of the squared gradients
        radii (list[torch.Tensor]): norms the parameters are kept at
        lr (float): learning rate, the parameters move by lr * R
        beta1 (float): coefficient of the running average of the gradient
        beta2 (float): coefficient of the running average of the squared gradient
        eps (float): added to the denominators for numerical stability
        maximize (bool): whether to maximize the objective instead of minimizing it
    """

    # the radii and the norms are plain 0-d tensors (the same on every rank), DTensor replicates them on the meshes of
    # sharded parameters

    # returns new tensors, the gradients of the parameters don't change
    if maximize:
        gradients = torch._foreach_neg(gradients)

    torch._foreach_add_(steps, 1)

    torch._foreach_lerp_(exp_avgs, gradients, 1 - beta1)
    torch._foreach_mul_(exp_avg_sqs, beta2)
    torch._foreach_addcmul_(exp_avg_sqs, gradients, gradients, 1 - beta2)

    # the steps are on the CPU, reading them doesn't synchronize with the accelerator
    bias_corrections1 = [1 - beta1 ** step.item() for step in steps]
    bias_corrections2 = [1 - beta2 ** step.item() for step in steps]

    updates = torch._foreach_div(exp_avgs, bias_corrections1)
    denominators = torch._foreach_div(exp_avg_sqs, bias_corrections2)
    torch._foreach_sqrt_(denominators)
    torch._foreach_add_(denominators, eps)
    torch._foreach_div_(updates, denominators)

    # a zero learning rate (like `init_optimizer_state`) leaves the parameters as they are
    if lr == 0:
        return

    # move along the normalized update by lr * R
    torch._foreach_div_(updates, torch._foreach_add(_get_norms(updates), eps))
    torch._foreach_mul_(updates, torch._foreach_mul(radii, -lr))
    torch._foreach_add_(params, updates)

    # project back on the sphere of radius R
    torch._foreach_div_(params, torch._foreach_add(_get_norms(params), eps))
    torch._foreach_mul_(params, radii)


@torch.no_grad()
def _get_norms(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """float32 norms of whole tensors, the norms of sharded tensors (DTensors) are reduced over the shards and are plain
    tensors on every rank"""

    # DTensor's foreach norm doesn't take a dtype, the norms are in the dtype of the tensors
    norms = torch._foreach_norm(tensors)

    # the partial norms of all the sharded tensors are reduced together (asynchronously) before waiting on any of them
    norms = [
        (
            norm.redistribute(placements=[Replicate()] * norm.device_mesh.ndim, async_op=True)
            if isinstance(norm, DTensor)
            else norm
        )
        for norm in norms
    ]

    return norms
