"""the Triton kernel of the M2RNN recurrence (lm-engine's), it needs an NVIDIA GPU (the step's tanh is the PTX
approximation)"""

from __future__ import annotations

from functools import partial

import torch

from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation.backward import (
    m2rnn_backward_triton,
)
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation.forward import (
    MAX_BLOCK_SIZE_K,
    m2rnn_forward_triton,
)
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.utils import get_num_heads


class M2RNNTriton(torch.autograd.Function):
    """the forward saves only the inputs, the backward replays the recurrence to get the state of every step back"""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        W: torch.Tensor,
        xf: torch.Tensor,
        h0: torch.Tensor | None,
        gradient_clipping: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Nq, Nk, Nv, Nw, Nxf, N = get_num_heads(q=q, k=k, v=v, W=W, xf=xf, run_check=False)

        B, K = k.size(0), k.size(-1)
        V = v.size(-1)

        ht = torch.empty(B, N, K, V, device=k.device, dtype=k.dtype)

        y_shape = list(v.size())
        y_shape[-2] = N

        # the blocks of the key head dimension accumulate into y with atomics, which need a float32 buffer
        if K > MAX_BLOCK_SIZE_K:
            y = torch.zeros(y_shape, device=q.device, dtype=torch.float32)
        else:
            y = torch.empty(y_shape, device=q.device, dtype=q.dtype)

        m2rnn_forward_triton(
            q=q, k=k, v=v, W=W, xf=xf, h0=h0, h=None, ht=ht, y=y, Nq=Nq, Nk=Nk, Nv=Nv, Nw=Nw, Nxf=Nxf, N=N
        )

        y = y.type_as(v)

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(q, k, v, W, xf, h0)

        ctx.gradient_clipping = gradient_clipping
        ctx.num_heads = Nq, Nk, Nv, Nw, Nxf, N

        return y, ht

    @staticmethod
    def backward(ctx, dy: torch.Tensor, dht: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, W, xf, h0 = ctx.saved_tensors
        Nq, Nk, Nv, Nw, Nxf, N = ctx.num_heads

        B, S, _, K = q.size()
        V = v.size(-1)

        # the state of every step, recomputed instead of kept from the forward
        h = torch.empty(B, S, N, K, V, dtype=q.dtype, device=q.device)
        m2rnn_forward_triton(
            q=None, k=k, v=v, W=W, xf=xf, h0=h0, h=h, ht=None, y=None, Nq=Nq, Nk=Nk, Nv=Nv, Nw=Nw, Nxf=Nxf, N=N
        )

        # a tensor whose heads are repeated (or that the blocks of the key head dimension accumulate into) is summed
        # into with atomics, which need a zeroed float32 buffer
        empty = partial(torch.empty_like, memory_format=torch.contiguous_format)
        zeros = partial(torch.zeros_like, dtype=torch.float32, memory_format=torch.contiguous_format)

        dq = (empty if Nq == N else zeros)(q)
        dk = (empty if Nk == N else zeros)(k)
        dW = zeros(W)
        dh0 = empty(h0) if h0 is not None and h0.requires_grad else None

        if K > MAX_BLOCK_SIZE_K:
            dv = zeros(v)
            dxf = zeros(xf)
        else:
            dv = (empty if Nv == N else zeros)(v)
            dxf = (empty if Nxf == N else zeros)(xf)

        m2rnn_backward_triton(
            q=q,
            k=k,
            v=v,
            W=W,
            xf=xf,
            h0=h0,
            dy=dy,
            dht=dht,
            h=h,
            dq=dq,
            dk=dk,
            dv=dv,
            dW=dW,
            dxf=dxf,
            dh0=dh0,
            gradient_clipping=ctx.gradient_clipping,
        )

        return dq.type_as(q), dk.type_as(k), dv.type_as(v), dW.type_as(W), dxf.type_as(xf), dh0, None
