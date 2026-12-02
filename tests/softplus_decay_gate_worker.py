"""Run under torchrun by softplus_decay_gate_test.py: the decay gate's parameters, initialized from full tensors, are
correct after the gate is sharded with FSDP-2 and materialized from the meta device"""

import torch
import torch.distributed
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from trainstation.modeling_utils.softplus_decay_gate import SoftplusDecayGate


def main() -> None:
    torch.distributed.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (2,))

    # 7 heads don't divide evenly across the 2 ranks
    config = SoftplusDecayGate.Config(output_size=7, A_init_min=1, A_init_max=2, dt_init_min=0.01, dt_init_max=0.1)

    with torch.device("meta"):
        gate = config()

    fully_shard(gate, mesh=mesh)
    gate.to_empty(device="cpu")
    gate.reset_parameters()

    A = gate.A_log.full_tensor().exp()
    assert A.size() == (7,) and ((A >= 1) & (A <= 2)).all(), A

    dt = F.softplus(gate.dt_bias.full_tensor())
    assert ((dt >= 0.01 - 1e-6) & (dt <= 0.1 + 1e-6)).all(), dt

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
