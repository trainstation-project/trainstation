"""
runs one trial of a W&B sweep on this node, the command of every kubernetes job of tools.wandb_sweep:
    python -m tools.wandb_sweep.trial --config sweep-base.yml --nproc_per_node 8 --logdir /mnt/shared/logs

the sweep, project, entity and server come from the WANDB_SWEEP_ID, WANDB_PROJECT, WANDB_ENTITY and WANDB_BASE_URL
of the job. The trial is asked for only now that the job runs, so W&B numbers the runs in the order they start and a
job deleted while it waits for GPUs takes no trial. With --logdir, the output of the trial is also appended to
<logdir>/<run id>.log.
"""

import argparse
import os
import shlex
import subprocess
import sys

from tools.wandb_sweep.__main__ import _get_logged_command, _get_trial_config, _get_trial_env, _next_trial


def main() -> None:
    parser = argparse.ArgumentParser(description="run one trial of a W&B sweep")
    parser.add_argument("--config", required=True, help="base training config")
    parser.add_argument("--nproc_per_node", type=int, required=True, help="GPUs of the trial")
    parser.add_argument("--logdir", default=None, help="also append the output to <logdir>/<run id>.log")
    parser.add_argument("--output", default="sweep-trial.yml", help="where the config of the trial is written")
    args = parser.parse_args()

    api_key = os.environ.get("WANDB_API_KEY")
    assert api_key, "WANDB_API_KEY is needed to ask the sweep for a trial"

    sweep_id = os.environ["WANDB_SWEEP_ID"]
    project = os.environ["WANDB_PROJECT"]
    entity = os.environ.get("WANDB_ENTITY")

    run_id, params = _next_trial(api_key, entity, project, sweep_id)
    if run_id is None:
        print(f"sweep {sweep_id} has no more trials")
        return

    print(f"trial {run_id}: {params}", flush=True)

    with open(args.config) as f:
        base_config = f.read()

    with open(args.output, "w") as f:
        f.write(_get_trial_config(base_config, run_id, params))

    command = ["torchrun", f"--nproc_per_node={args.nproc_per_node}", "-m", "trainstation.train"]
    command += ["--config", args.output]
    if args.logdir is not None:
        command = [
            "bash",
            "-c",
            _get_logged_command(shlex.join(command) + "\n", os.path.join(args.logdir, f"{run_id}.log")),
        ]

    result = subprocess.run(command, env=os.environ | _get_trial_env(run_id, sweep_id, project, entity))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
