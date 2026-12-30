import torch


def get_num_heads(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, xf: torch.Tensor, run_check: bool
) -> tuple[int, int, int, int, int, int]:
    """the head counts of the recurrence's tensors and N, the number of heads of the state: every tensor's heads are
    repeated (grouped query attention style) to N heads, so every count has to divide it"""

    Nq = q.size(-2)
    Nk = k.size(-2)
    Nv = v.size(-2)

    Nw = W.size(0)
    Nxf = xf.size(-1)

    N = max(Nq, Nk, Nv, Nw, Nxf)

    if run_check:
        assert N % Nq == 0, f"the number of query heads ({Nq}) should divide the number of state heads ({N})"
        assert N % Nk == 0, f"the number of key heads ({Nk}) should divide the number of state heads ({N})"
        assert N % Nv == 0, f"the number of value heads ({Nv}) should divide the number of state heads ({N})"
        assert N % Nw == 0, f"the number of weight heads ({Nw}) should divide the number of state heads ({N})"
        assert N % Nxf == 0, f"the number of forget heads ({Nxf}) should divide the number of state heads ({N})"

    return Nq, Nk, Nv, Nw, Nxf, N
