"""
run a W&B sweep, one training job per trial:
    python -m tools.wandb_sweep --cluster coreweave --config configs/test.yml --sweep configs/sweep/lr.yml --count 8

--cluster names a cluster of tools/wandb_sweep/clusters.yml, its type picks how the trials train:
    local       one after another on this node
    slurm       one sbatch of the cluster's job_script per trial, over ssh in the cluster's checkout
    kubernetes  one copy of the cluster's job per trial, which clones this commit and trains

every trial takes the next parameters from the sweep server, fills them into the base config (dotted keys like
optimizer_args.config.lr) and is attached to its W&B run through WANDB_RUN_ID. Pass --sweep_id to add trials to an
existing sweep.
"""

import argparse
import copy
import json
import os
import shlex
import socket
import subprocess
import time

import yaml

from trainstation.packages import is_wandb_available


if is_wandb_available():
    import requests
    import wandb


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REPO_URL = "https://github.com/trainstation-project/trainstation.git"
_CLUSTERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clusters.yml")
_CLUSTER_TYPES = ["local", "slurm", "kubernetes"]

_REGISTER_AGENT = """
mutation CreateAgent($input: CreateAgentInput!) {
    createAgent(input: $input) {
        agent { id }
    }
}
"""

_AGENT_HEARTBEAT = """
mutation AgentHeartbeat($id: ID!, $metrics: JSONString, $runState: JSONString) {
    agentHeartbeat(input: {id: $id, metrics: $metrics, runState: $runState}) {
        commands
    }
}
"""

# what a kubernetes trial runs instead of the sleep of interactive.yml
_KUBERNETES_COMMAND = """set -euxo pipefail
git init -q /opt/workdir/trainstation
cd /opt/workdir/trainstation
git fetch -q --depth 1 {repo_url} {commit}
git checkout -q FETCH_HEAD
printf '%s' "${{SWEEP_TRIAL_CONFIG}}" > sweep-trial.yml
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1
torchrun --nproc_per_node={num_gpus} -m trainstation.train --config sweep-trial.yml
"""


def _graphql(api_key: str, query: str, variables: dict) -> dict:
    base_url = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")
    response = requests.post(
        f"{base_url}/graphql", auth=("api", api_key), json={"query": query, "variables": variables}, timeout=30
    )
    response.raise_for_status()
    payload = response.json()
    if errors := payload.get("errors"):
        raise RuntimeError(f"W&B API error: {errors}")
    return payload["data"]


def _next_trial(api_key: str, entity: str | None, project: str, sweep_id: str) -> tuple[str | None, dict]:
    """registers an agent with the sweep and asks it for a trial, returns (run_id, params) or (None, {}) once
    the sweep is done. We talk to the server directly instead of using wandb.agent, which would start the
    run in this process and not in the training ranks."""

    agent = _graphql(
        api_key,
        _REGISTER_AGENT,
        {"input": {"host": socket.gethostname(), "sweep": sweep_id, "projectName": project, "entityName": entity}},
    )
    agent_id = agent["createAgent"]["agent"]["id"]

    for _ in range(30):
        data = _graphql(api_key, _AGENT_HEARTBEAT, {"id": agent_id, "metrics": "{}", "runState": "{}"})
        for command in json.loads(data["agentHeartbeat"]["commands"] or "[]"):
            if command.get("type") == "run":
                # every parameter comes as {"value": v}
                params = {key: value["value"] for key, value in command["args"].items()}
                return command["run_id"], params
            if command.get("type") in ("stop", "exit"):
                return None, {}
        time.sleep(2)

    return None, {}


def _set(config: dict, dotted_key: str, value) -> None:
    *parents, key = dotted_key.split(".")
    for parent in parents:
        config = config.setdefault(parent, {})
    config[key] = value


def _get_trial_config(base_config: dict, run_id: str, params: dict) -> dict:
    config = copy.deepcopy(base_config)
    for dotted_key, value in params.items():
        _set(config, dotted_key, value)

    # let wandb name every trial and keep their checkpoints apart
    config["logging_args"]["wandb_args"].pop("name", None)
    if config.get("save_args", {}).get("save_path") is not None:
        config["save_args"]["save_path"] = os.path.join(config["save_args"]["save_path"], run_id)

    return config


def _get_pushed_commit() -> str:
    """the commit the kubernetes trials clone, it has to be on GitHub"""

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    remote_branches = subprocess.check_output(["git", "branch", "-r", "--contains", commit], cwd=_REPO_ROOT, text=True)
    assert remote_branches.strip(), f"push {commit} first, the kubernetes trials clone it from GitHub"
    return commit


def _run_local(config_path: str, env: dict, args: argparse.Namespace) -> None:
    command = ["torchrun", f"--nproc_per_node={args.nproc_per_node}", "-m", "trainstation.train"]
    # a failed trial is marked as crashed by wandb, the sweep moves on
    subprocess.run(command + ["--config", os.path.abspath(config_path)], env=os.environ | env, cwd=_REPO_ROOT)


def _submit_slurm(config: dict, env: dict, run_id: str, args: argparse.Namespace, cluster: dict, api_key: str) -> None:
    """copies the config of the trial into the cluster's checkout and submits it there, both over one ssh"""

    config_path = f"sweep-configs/{run_id}.yml"

    exports = ",".join(["ALL"] + [f"{key}={value}" for key, value in env.items()])
    sbatch = ["sbatch", f"--job-name=sweep-{run_id}", f"--nodes={args.num_nodes}", f"--export={exports}"]
    sbatch += cluster.get("sbatch_args", []) + [cluster["job_script"], config_path]

    # ssh runs a non-interactive shell, which doesn't source the rc files that put sbatch and the venv on PATH,
    # the workdir is left unquoted so ~ expands
    remote_command = " && ".join(
        [
            f"cd {cluster['workdir']}",
            "mkdir -p sweep-configs",
            f"cat > {config_path}",
            "{ [ -f ~/.bashrc ] && source ~/.bashrc; [ -f .venv/bin/activate ] && source .venv/bin/activate; true; }",
            # the ranks need the API key to log to W&B, sbatch passes it on with --export=ALL
            f"WANDB_API_KEY={shlex.quote(api_key)} {shlex.join(sbatch)}",
        ]
    )

    subprocess.run(
        ["ssh", cluster["ssh_host"], remote_command],
        input=yaml.safe_dump(config, sort_keys=False),
        text=True,
        check=True,
    )


def _submit_kubernetes(config: dict, env: dict, run_id: str, commit: str, cluster: dict) -> None:
    with open(os.path.join(_REPO_ROOT, cluster["job"])) as f:
        job = yaml.safe_load(f)

    job["metadata"]["name"] = f"{job['metadata']['name']}-sweep-{run_id}"

    container = job["spec"]["template"]["spec"]["containers"][0]
    # every GPU of the job, like amd.com/gpu or nvidia.com/gpu
    (num_gpus,) = [value for key, value in container["resources"]["limits"].items() if key.endswith("/gpu")]

    container["args"] = [_KUBERNETES_COMMAND.format(repo_url=_REPO_URL, commit=commit, num_gpus=num_gpus)]
    container.pop("stdin", None)
    container.pop("tty", None)
    container["env"] = [{"name": key, "value": value} for key, value in env.items()] + [
        {"name": "SWEEP_TRIAL_CONFIG", "value": yaml.safe_dump(config, sort_keys=False)},
        # the API key stays in a secret: kubectl create secret generic wandb --from-literal=WANDB_API_KEY=...
        {
            "name": "WANDB_API_KEY",
            "valueFrom": {"secretKeyRef": {"name": "wandb", "key": "WANDB_API_KEY", "optional": True}},
        },
    ]

    subprocess.run(["kubectl", "apply", "-f", "-"], input=yaml.safe_dump(job), text=True, check=True)


def _load_clusters(path: str) -> dict:
    with open(path) as f:
        clusters = yaml.safe_load(f)

    for name, cluster in clusters.items():
        assert cluster["type"] in _CLUSTER_TYPES, f"the type of {name} should be one of {_CLUSTER_TYPES}"

    return clusters


def main() -> None:
    parser = argparse.ArgumentParser(description="run a W&B sweep")
    parser.add_argument("--cluster", required=True, help="where to train, a cluster of --clusters")
    parser.add_argument("--clusters", default=_CLUSTERS, help="the clusters and their types")
    parser.add_argument("--config", required=True, help="base training config")
    parser.add_argument("--sweep", default=None, help="sweep config, creates a new sweep")
    parser.add_argument("--sweep_id", default=None, help="adds trials to an existing sweep instead")
    parser.add_argument("--count", type=int, default=1, help="number of trials")
    parser.add_argument("--nproc_per_node", type=int, default=8, help="GPUs per trial on a local cluster")
    parser.add_argument("--num_nodes", type=int, default=1, help="nodes per trial on a slurm cluster")
    parser.add_argument("--output_dir", default="sweep-configs", help="where the config of every trial is written")
    args = parser.parse_args()

    if (args.sweep is None) == (args.sweep_id is None):
        parser.error("pass exactly one of --sweep and --sweep_id")

    clusters = _load_clusters(args.clusters)
    if args.cluster not in clusters:
        parser.error(f"--cluster should be one of {list(clusters)}")
    cluster = clusters[args.cluster]

    api_key = os.environ.get("WANDB_API_KEY") or wandb.Api().api_key
    assert api_key, "log in with `wandb login` or set WANDB_API_KEY"

    commit = _get_pushed_commit() if cluster["type"] == "kubernetes" else None

    with open(args.config) as f:
        base_config = yaml.safe_load(f)

    wandb_args = base_config["logging_args"]["wandb_args"]
    project = wandb_args["project"]
    entity = wandb_args.get("entity")

    sweep_id = args.sweep_id
    if sweep_id is None:
        with open(args.sweep) as f:
            sweep_id = wandb.sweep(yaml.safe_load(f), project=project, entity=entity)

    os.makedirs(args.output_dir, exist_ok=True)

    for _ in range(args.count):
        run_id, params = _next_trial(api_key, entity, project, sweep_id)
        if run_id is None:
            print("the sweep has no more trials")
            break

        print(f"trial {run_id}: {params}")

        config = _get_trial_config(base_config, run_id, params)
        config_path = os.path.join(args.output_dir, f"{run_id}.yml")
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        # the tracking rank attaches to the run the sweep server created
        env = {"WANDB_RUN_ID": run_id, "WANDB_RESUME": "allow", "WANDB_SWEEP_ID": sweep_id}

        if cluster["type"] == "local":
            _run_local(config_path, env, args)
        elif cluster["type"] == "slurm":
            _submit_slurm(config, env, run_id, args, cluster, api_key)
        else:
            _submit_kubernetes(config, env, run_id, commit, cluster)


if __name__ == "__main__":
    main()
