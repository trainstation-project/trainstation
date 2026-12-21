"""
run a W&B sweep, one training job per trial:
    python -m tools.wandb_sweep --cluster coreweave --config configs/test.yml --sweep configs/sweep/lr.yml

--cluster names a cluster of tools/wandb_sweep/clusters.yml, its type picks how the trials train:
    local       one after another on this node
    slurm       one sbatch of the cluster's job_script per trial, over ssh in the cluster's checkout
    kubernetes  one copy of the cluster's job per trial, which clones this commit and runs tools.wandb_sweep.trial
                (with a `logdir`, the output of every trial is also appended to <logdir>/<run id>.log)

every trial takes the next parameters from the sweep server, fills them into the base config (dotted keys like
optimizer_args.config.lr) and is attached to its W&B run through WANDB_RUN_ID. A kubernetes job asks for its trial
only once it starts (see tools/wandb_sweep/trial.py), so W&B numbers the runs in the order they start and a job deleted
before it starts takes no trial. Pass --sweep_id to add trials to an existing sweep. A grid sweep runs all of its
remaining trials, --count is needed for a random or bayes sweep.
"""

import argparse
import io
import json
import os
import shlex
import socket
import subprocess
import time
import uuid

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
printf '%s' "${{SWEEP_BASE_CONFIG}}" > sweep-base.yml
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1
exec python -m tools.wandb_sweep.trial --config sweep-base.yml --nproc_per_node {num_gpus}{logdir}
"""

# with a `logdir` in the cluster, the output of a trial is also appended to its log (named by the W&B run id, like
# its checkpoints), so an error is kept after its pod is deleted: the pipe makes tee write every line before the job exits, and the job fails with the trial (pipefail)
_LOGGED_COMMAND = """set -uo pipefail
mkdir -p "$(dirname {log})"
(
echo "=== $(date -u +%FT%TZ) trial ${{WANDB_RUN_ID:-}} on $(hostname) ==="
{command}) 2>&1 | tee -a {log}
"""


class _JobDumper(yaml.SafeDumper):
    """writes the multi-line strings of a job (the startup script and the trial config) as | blocks, so the job
    reads like a hand-written one"""


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_JobDumper.add_representer(str, _represent_str)


def _get_base_url() -> str:
    """the W&B server of the sweep, its trials log to it too"""

    return os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")


def _get_sweep_env(sweep_id: str, project: str, entity: str | None) -> dict:
    """wandb.init ignores the entity and project of the config in a sweep (it looks the sweep up in the default
    entity of the API key), so they are given, with the server of the sweep"""

    env = {"WANDB_SWEEP_ID": sweep_id, "WANDB_PROJECT": project, "WANDB_BASE_URL": _get_base_url()}
    if entity is not None:
        env["WANDB_ENTITY"] = entity
    return env


def _get_trial_env(run_id: str, sweep_id: str, project: str, entity: str | None) -> dict:
    """the tracking rank attaches to the run the sweep server created for the trial"""

    return {"WANDB_RUN_ID": run_id, "WANDB_RESUME": "allow"} | _get_sweep_env(sweep_id, project, entity)


def _graphql(api_key: str, query: str, variables: dict) -> dict:
    base_url = _get_base_url()
    response = requests.post(
        f"{base_url}/graphql", auth=("api", api_key), json={"query": query, "variables": variables}, timeout=30
    )
    response.raise_for_status()
    payload = response.json()
    if errors := payload.get("errors"):
        raise RuntimeError(f"W&B API error: {errors}")
    return payload["data"]


def _get_grid_size(parameters: dict) -> int:
    """number of trials of a grid sweep, the product of the number of values of every parameter (a nested parameter's
    `parameters` count as well)"""

    size = 1
    for name, parameter in parameters.items():
        if "values" in parameter:
            size *= len(parameter["values"])
        elif "parameters" in parameter:
            size *= _get_grid_size(parameter["parameters"])
        else:
            assert "value" in parameter, f"a grid sweep needs `values` or `value` for {name}"

    return size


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


class _AnchorKeepingLoader(yaml.SafeLoader):
    """composes a config into YAML nodes and remembers the name of every anchor (&dense_block), a block used
    under several aliases stays one node"""

    def compose_document(self) -> yaml.Node:
        # the same as yaml.composer.Composer.compose_document, which forgets the anchors at the end
        self.get_event()
        node = self.compose_node(None, None)
        self.get_event()
        self.anchor_names = {node: name for name, node in self.anchors.items()}
        self.anchors = {}
        return node


class _AnchorKeepingDumper(yaml.SafeDumper):
    """writes the nodes back with the anchor names they were loaded with, instead of id001, id002, ..."""

    anchor_names: dict[yaml.Node, str] = {}

    def generate_anchor(self, node: yaml.Node) -> str:
        return self.anchor_names.get(node) or super().generate_anchor(node)


def _get_value_index(mapping: yaml.MappingNode, key: str) -> int | None:
    for index, (key_node, _) in enumerate(mapping.value):
        if key_node.value == key:
            return index
    return None


def _set(mapping: yaml.MappingNode, dotted_key: str, value) -> None:
    *parents, key = dotted_key.split(".")
    for parent in parents:
        index = _get_value_index(mapping, parent)
        if index is None:
            child = yaml.MappingNode("tag:yaml.org,2002:map", [])
            mapping.value.append((yaml.ScalarNode("tag:yaml.org,2002:str", parent), child))
            mapping = child
        else:
            mapping = mapping.value[index][1]

    value_node = yaml.SafeDumper(io.StringIO()).represent_data(value)
    index = _get_value_index(mapping, key)
    if index is None:
        mapping.value.append((yaml.ScalarNode("tag:yaml.org,2002:str", key), value_node))
    else:
        mapping.value[index] = (mapping.value[index][0], value_node)


def _get_trial_config(base_config: str, run_id: str, params: dict) -> str:
    """the YAML of the base config with the params of the trial filled in, it keeps the anchors and aliases of
    the base config with their names (comments are dropped)"""

    loader = _AnchorKeepingLoader(base_config)
    try:
        config = loader.get_single_node()
        anchor_names = loader.anchor_names
    finally:
        loader.dispose()

    for dotted_key, value in params.items():
        _set(config, dotted_key, value)

    # let wandb name every trial and keep their checkpoints apart
    wandb_args = config.value[_get_value_index(config, "logging_args")][1]
    wandb_args = wandb_args.value[_get_value_index(wandb_args, "wandb_args")][1]
    name_index = _get_value_index(wandb_args, "name")
    if name_index is not None:
        wandb_args.value.pop(name_index)

    save_path = yaml.safe_load(base_config).get("save_args", {}).get("save_path")
    save_path = params.get("save_args.save_path", save_path)
    if save_path is not None:
        _set(config, "save_args.save_path", os.path.join(save_path, run_id))

    stream = io.StringIO()
    dumper = _AnchorKeepingDumper(stream)
    dumper.anchor_names = anchor_names
    try:
        dumper.open()
        dumper.serialize(config)
        dumper.close()
    finally:
        dumper.dispose()

    return stream.getvalue()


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


def _submit_slurm(config: str, env: dict, run_id: str, args: argparse.Namespace, cluster: dict, api_key: str) -> None:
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
        input=config,
        text=True,
        check=True,
    )


def _get_logged_command(command: str, log: str) -> str:
    """the command, with its output (stdout, stderr and the commands of `set -x`) also appended to `log`"""

    return _LOGGED_COMMAND.format(command=command, log=shlex.quote(log))


def _submit_kubernetes(base_config: str, env: dict, commit: str, cluster: dict) -> None:
    """submits a job without a trial, it asks the sweep server for one once it starts"""

    with open(os.path.join(_REPO_ROOT, cluster["job"])) as f:
        job = yaml.safe_load(f)

    # the run id isn't known before the job starts
    job["metadata"]["name"] = f"{job['metadata']['name']}-sweep-{env['WANDB_SWEEP_ID']}-{uuid.uuid4().hex[:6]}"

    container = job["spec"]["template"]["spec"]["containers"][0]
    # every GPU of the job, like amd.com/gpu or nvidia.com/gpu
    (num_gpus,) = [value for key, value in container["resources"]["limits"].items() if key.endswith("/gpu")]

    logdir = f" --logdir {shlex.quote(cluster['logdir'])}" if "logdir" in cluster else ""
    command = _KUBERNETES_COMMAND.format(repo_url=_REPO_URL, commit=commit, num_gpus=num_gpus, logdir=logdir)

    container["args"] = [command]
    container.pop("stdin", None)
    container.pop("tty", None)
    container["env"] = [{"name": key, "value": value} for key, value in env.items()] + [
        {"name": "SWEEP_BASE_CONFIG", "value": base_config},
        # the API key stays in a secret: kubectl create secret generic wandb --from-literal=WANDB_API_KEY=...
        {
            "name": "WANDB_API_KEY",
            "valueFrom": {"secretKeyRef": {"name": "wandb", "key": "WANDB_API_KEY", "optional": True}},
        },
    ]

    job = yaml.dump(job, Dumper=_JobDumper, sort_keys=False)
    subprocess.run(["kubectl", "apply", "-f", "-"], input=job, text=True, check=True)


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
    parser.add_argument(
        "--count", type=int, default=None, help="number of trials, all the remaining ones of a grid sweep by default"
    )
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
        base_config = f.read()

    wandb_args = yaml.safe_load(base_config)["logging_args"]["wandb_args"]
    project = wandb_args["project"]
    entity = wandb_args.get("entity")

    sweep_id = args.sweep_id
    if sweep_id is None:
        with open(args.sweep) as f:
            sweep_config = yaml.safe_load(f)

        sweep_id = wandb.sweep(sweep_config, project=project, entity=entity)
        num_runs = 0

    count = args.count
    if count is None:
        if args.sweep_id is not None:
            api = wandb.Api()
            sweep = api.sweep(f"{entity or api.default_entity}/{project}/{sweep_id}")
            sweep_config = sweep.config
            num_runs = len(sweep.runs)

        if sweep_config["method"] != "grid":
            parser.error(f"--count is needed for a {sweep_config['method']} sweep, only a grid has a size")

        count = _get_grid_size(sweep_config["parameters"]) - num_runs
        print(f"{count} trials left in the grid")

    if cluster["type"] == "kubernetes":
        for _ in range(count):
            _submit_kubernetes(base_config, _get_sweep_env(sweep_id, project, entity), commit, cluster)
        print(f"submitted {count} jobs to sweep {sweep_id}, each asks for its trial once it starts")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    for _ in range(count):
        run_id, params = _next_trial(api_key, entity, project, sweep_id)
        if run_id is None:
            print("the sweep has no more trials")
            break

        print(f"trial {run_id}: {params}")

        config = _get_trial_config(base_config, run_id, params)
        config_path = os.path.join(args.output_dir, f"{run_id}.yml")
        with open(config_path, "w") as f:
            f.write(config)

        env = _get_trial_env(run_id, sweep_id, project, entity)
        if cluster["type"] == "local":
            _run_local(config_path, env, args)
        else:
            _submit_slurm(config, env, run_id, args, cluster, api_key)


if __name__ == "__main__":
    main()
