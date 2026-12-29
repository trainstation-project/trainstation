"""
run a W&B sweep, one training job per trial:
    python -m tools.wandb_sweep --cluster coreweave --config configs/test.yml --sweep configs/sweep/lr.yml

--cluster names a cluster of tools/wandb_sweep/clusters.yml, its type picks how the trials train:
    local       one after another on this node
    slurm       one sbatch of the cluster's job_script per trial, over ssh in the cluster's checkout
    kubernetes  one copy of the cluster's job per trial, which clones this commit and trains
                (with a `logdir`, the output of every trial is also appended to <logdir>/<run id>.log)

every trial takes the next parameters from the sweep server, fills them into the base config (dotted keys like
optimizer_args.*.config.lr, `*` sets every item of a list) and is attached to its W&B run through WANDB_RUN_ID. Every trial keeps the name W&B gives
the runs of a sweep (<adjective>-sweep-<N>). Pass --sweep_id to add trials to an existing sweep. A grid sweep runs all of its remaining trials, --count
is needed for a random or bayes sweep.

--dry_run only writes the config of every trial of a grid sweep (--sweep) to --output_dir, without W&B: no sweep or
run is created and nothing is launched.
"""

import argparse
import io
import itertools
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

# creates the run of a trial in its sweep, the way wandb.init does when the trial starts
_REGISTER_RUN = """
mutation UpsertBucket($name: String, $project: String, $entity: String, $sweep: String) {
    upsertBucket(input: {name: $name, modelName: $project, entityName: $entity, sweep: $sweep}) {
        bucket { id displayName }
    }
}
"""

_GET_RUN_COUNT = """
query GetRunCount($sweep: String!, $project: String, $entity: String) {
    project(name: $project, entityName: $entity) {
        sweep(sweepName: $sweep) { runCount }
    }
}
"""

# what a kubernetes trial runs instead of the sleep of interactive.yml
_KUBERNETES_COMMAND = """set -euxo pipefail
git init -q /opt/workdir/trainstation
cd /opt/workdir/trainstation
git fetch -q --depth 1 {repo_url} {commit}
git checkout -q FETCH_HEAD
# builds the Rust extension of the package into the checkout, the dependencies are in the image
uv pip install -q --no-deps -e .
printf '%s' "${{SWEEP_TRIAL_CONFIG}}" > sweep-trial.yml
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1
torchrun --nproc_per_node={num_gpus} -m trainstation.train --config sweep-trial.yml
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
    """runs a query on the W&B API, a failed request raises a RuntimeError like an error of the API"""

    base_url = _get_base_url()

    try:
        response = requests.post(
            f"{base_url}/graphql", auth=("api", api_key), json={"query": query, "variables": variables}, timeout=30
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        raise RuntimeError(f"W&B API request failed: {error}") from error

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


def _get_grid_trials(parameters: dict) -> list[dict]:
    """the params of every trial of a grid sweep (every combination of the values of the parameters, a nested
    parameter's `parameters` give a dict), in the order of the parameters"""

    names, choices = [], []
    for name, parameter in parameters.items():
        names.append(name)
        if "values" in parameter:
            choices.append(parameter["values"])
        elif "parameters" in parameter:
            choices.append(_get_grid_trials(parameter["parameters"]))
        else:
            assert "value" in parameter, f"a grid sweep needs `values` or `value` for {name}"
            choices.append([parameter["value"]])

    return [dict(zip(names, values)) for values in itertools.product(*choices)]


def _wandb_safe_parameter_name(name: str) -> str:
    """Escape characters W&B disallows in parameter names while keeping the name reversible."""
    return name.replace("*", "_STAR_")


def _local_parameter_name(name: str) -> str:
    """Restore the parameter name escaped before it was sent to W&B."""
    return name.replace("_STAR_", "*")


def _wandb_safe_sweep_config(sweep_config: dict) -> dict:
    """Copy a sweep config, escaping wildcard parameter names for W&B's schema."""
    sweep_config = yaml.safe_load(yaml.safe_dump(sweep_config))

    def escape_parameters(parameters: dict) -> None:
        for name, parameter in list(parameters.items()):
            safe_name = _wandb_safe_parameter_name(name)
            if safe_name != name:
                if safe_name in parameters:
                    raise ValueError(f"sweep parameter name collision after W&B escaping: {name} -> {safe_name}")
                parameters[safe_name] = parameters.pop(name)
            if isinstance(parameter, dict) and "parameters" in parameter:
                escape_parameters(parameter["parameters"])

    escape_parameters(sweep_config.get("parameters", {}))
    return sweep_config


def _dry_run(base_config: str, sweep_config: dict, count: int | None, output_dir: str) -> None:
    """writes the config of every trial of a grid sweep to output_dir (dry-run-<i>.yml, the trials are named
    dry-run-<i> instead of their W&B run ids), without W&B"""

    assert sweep_config["method"] == "grid", f"a dry run needs a grid sweep, got {sweep_config['method']}"

    trials = _get_grid_trials(sweep_config["parameters"])
    if count is not None:
        trials = trials[:count]

    os.makedirs(output_dir, exist_ok=True)
    for index, params in enumerate(trials):
        run_id = f"dry-run-{index}"
        config_path = os.path.join(output_dir, f"{run_id}.yml")
        with open(config_path, "w") as f:
            f.write(_get_trial_config(base_config, run_id, params))

        print(f"trial {run_id}: {params} -> {config_path}")


def _next_trial(
    api_key: str, entity: str | None, project: str, sweep_id: str, timeout: float = 60
) -> tuple[str | None, dict]:
    """registers an agent with the sweep and asks it for a trial, returns (run_id, params) or (None, {}) once
    the sweep is done, and raises TimeoutError if the sweep sends neither within timeout seconds (many agents
    asking at once can wait minutes). We talk to the server directly instead of using wandb.agent, which would
    start the run in this process and not in the training ranks."""

    agent = _graphql(
        api_key,
        _REGISTER_AGENT,
        {"input": {"host": socket.gethostname(), "sweep": sweep_id, "projectName": project, "entityName": entity}},
    )
    agent_id = agent["createAgent"]["agent"]["id"]

    waited = 0
    while True:
        data = _graphql(api_key, _AGENT_HEARTBEAT, {"id": agent_id, "metrics": "{}", "runState": "{}"})
        for command in json.loads(data["agentHeartbeat"]["commands"] or "[]"):
            if command.get("type") == "run":
                # every parameter comes as {"value": v}
                params = {key: value["value"] for key, value in command["args"].items()}
                return command["run_id"], params
            if command.get("type") in ("stop", "exit"):
                return None, {}

        if waited >= timeout:
            raise TimeoutError(f"sweep {sweep_id} sent no trial in {timeout:g} seconds")
        # ask every 2 seconds for the first minute, then every 10
        interval = 2 if waited < 60 else 10
        time.sleep(interval)
        waited += interval


def _get_run_count(api_key: str, entity: str | None, project: str, sweep_id: str) -> int:
    data = _graphql(api_key, _GET_RUN_COUNT, {"sweep": sweep_id, "project": project, "entity": entity})
    return data["project"]["sweep"]["runCount"]


def _register_run(
    api_key: str, entity: str | None, project: str, sweep_id: str, run_id: str, timeout: float = 30
) -> None:
    """creates the run of a trial on W&B as soon as the sweep hands it out, and waits until the sweep counts it. The
    sweep numbers a trial by how many of its runs it counts (<adjective>-sweep-<N>) and the default colour follows
    that number, so every trial handed out before the sweep counts the previous one gets the same number and the
    same colour (the count lags the runs by seconds). lm-engine gets the same order from Slurm starting its jobs one
    after another"""

    try:
        run_count = _get_run_count(api_key, entity, project, sweep_id)
        _graphql(api_key, _REGISTER_RUN, {"name": run_id, "project": project, "entity": entity, "sweep": sweep_id})

        waited = 0
        while _get_run_count(api_key, entity, project, sweep_id) <= run_count:
            if waited >= timeout:
                print(f"the sweep didn't count the run {run_id} in {timeout:g} seconds, it may share a colour")
                return
            time.sleep(1)
            waited += 1
    except RuntimeError as error:
        print(f"couldn't create the run {run_id} on W&B: {error}")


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


def _compose(stream, anchor_names: dict[yaml.Node, str]) -> yaml.Node:
    """the YAML nodes of a document, the names of its anchors are added to anchor_names (a name the document shares
    with another one of anchor_names gets a suffix, so an alias never refers to the wrong node)"""

    loader = _AnchorKeepingLoader(stream)
    try:
        node = loader.get_single_node()
        names = loader.anchor_names
    finally:
        loader.dispose()

    used = set(anchor_names.values())
    for anchor_node, name in names.items():
        unique_name, suffix = name, 2
        while unique_name in used:
            unique_name, suffix = f"{name}_{suffix}", suffix + 1
        anchor_names[anchor_node] = unique_name
        used.add(unique_name)

    return node


def _get_value_index(mapping: yaml.MappingNode, key: str) -> int | None:
    for index, (key_node, _) in enumerate(mapping.value):
        if key_node.value == key:
            return index
    return None


def _is_yaml_path(node: yaml.Node) -> bool:
    return isinstance(node, yaml.ScalarNode) and node.value.endswith((".yml", ".yaml"))


def _set(mapping: yaml.MappingNode, dotted_key: str, value, anchor_names: dict[yaml.Node, str] | None = None) -> None:
    """sets the value at the dotted key, a part of the key is a mapping key, the index of an item of a list or `*`
    (every item of a list, like `optimizer_args.*.config.lr` for the lr of every optimizer)"""

    if isinstance(mapping, yaml.SequenceNode):
        part, _, rest = dotted_key.partition(".")
        assert rest, f"a list can't be replaced by a sweep parameter ({dotted_key})"

        items = mapping.value if part == "*" else [mapping.value[int(part)]]
        for item in items:
            _set(item, rest, value, anchor_names)
        return

    *parents, key = dotted_key.split(".")
    for depth, parent in enumerate(parents):
        index = _get_value_index(mapping, parent)

        # a value set inside a YAML file the config points to (like optimizer_args: configs/optimizers/adam.yml),
        # the file is inlined in the config of the trial
        if index is not None and _is_yaml_path(mapping.value[index][1]):
            key_node, path_node = mapping.value[index]
            with open(os.path.join(_REPO_ROOT, path_node.value)) as f:
                mapping.value[index] = (key_node, _compose(f, {} if anchor_names is None else anchor_names))

        if index is not None and isinstance(mapping.value[index][1], yaml.SequenceNode):
            _set(mapping.value[index][1], ".".join([*parents[depth + 1 :], key]), value, anchor_names)
            return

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
    the base config and of the YAML files it inlines with their names (comments are dropped)"""

    # the anchors of the config and of the YAML files the params inline keep their names
    anchor_names = {}
    config = _compose(base_config, anchor_names)

    for dotted_key, value in params.items():
        _set(config, dotted_key, value, anchor_names)

    # the checkpoints of every trial are kept apart
    save_path = yaml.safe_load(base_config).get("save_args", {}).get("save_path")
    save_path = params.get("save_args.save_path", save_path)
    if save_path is not None:
        _set(config, "save_args.save_path", os.path.join(save_path, run_id), anchor_names)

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


def _get_head_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()


def _get_pushed_commit() -> str:
    """the commit the kubernetes trials clone, it has to be on GitHub"""

    commit = _get_head_commit()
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


def _get_kubernetes_job(config: str, env: dict, run_id: str, commit: str, cluster: dict) -> str:
    """the YAML of the kubernetes job of a trial, a copy of the cluster's job that clones the commit and trains"""

    with open(os.path.join(_REPO_ROOT, cluster["job"])) as f:
        job = yaml.safe_load(f)

    job["metadata"]["name"] = f"{job['metadata']['name']}-sweep-{run_id}"

    container = job["spec"]["template"]["spec"]["containers"][0]
    # every GPU of the job, like amd.com/gpu or nvidia.com/gpu
    (num_gpus,) = [value for key, value in container["resources"]["limits"].items() if key.endswith("/gpu")]

    command = _KUBERNETES_COMMAND.format(repo_url=_REPO_URL, commit=commit, num_gpus=num_gpus)
    if "logdir" in cluster:
        command = _get_logged_command(command, os.path.join(cluster["logdir"], f"{run_id}.log"))

    container["args"] = [command]
    container.pop("stdin", None)
    container.pop("tty", None)
    container["env"] = [{"name": key, "value": value} for key, value in env.items()] + [
        {"name": "SWEEP_TRIAL_CONFIG", "value": config},
        # the API key stays in a secret: kubectl create secret generic wandb --from-literal=WANDB_API_KEY=...
        {
            "name": "WANDB_API_KEY",
            "valueFrom": {"secretKeyRef": {"name": "wandb", "key": "WANDB_API_KEY", "optional": True}},
        },
    ]

    return yaml.dump(job, Dumper=_JobDumper, sort_keys=False)


def _submit_kubernetes(config: str, env: dict, run_id: str, commit: str, cluster: dict) -> None:
    job = _get_kubernetes_job(config, env, run_id, commit, cluster)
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
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="writes the config of every trial of a grid sweep (--sweep) to --output_dir without W&B, launches "
        "nothing",
    )
    args = parser.parse_args()

    if (args.sweep is None) == (args.sweep_id is None):
        parser.error("pass exactly one of --sweep and --sweep_id")

    clusters = _load_clusters(args.clusters)
    if args.cluster not in clusters:
        parser.error(f"--cluster should be one of {list(clusters)}")
    cluster = clusters[args.cluster]

    if args.dry_run:
        if args.sweep is None:
            parser.error("--dry_run needs a sweep config (--sweep), it doesn't read an existing sweep from W&B")

        with open(args.config) as f, open(args.sweep) as g:
            _dry_run(f.read(), yaml.safe_load(g), args.count, args.output_dir)
        return

    api_key = os.environ.get("WANDB_API_KEY") or wandb.Api().api_key
    assert api_key, "log in with `wandb login` or set WANDB_API_KEY"

    commit = None
    if cluster["type"] == "kubernetes":
        commit = _get_pushed_commit()

    with open(args.config) as f:
        base_config = f.read()

    wandb_args = yaml.safe_load(base_config)["logging_args"]["wandb_args"]
    project = wandb_args["project"]
    entity = wandb_args.get("entity")

    sweep_id = args.sweep_id
    if sweep_id is None:
        with open(args.sweep) as f:
            sweep_config = yaml.safe_load(f)

        sweep_config = _wandb_safe_sweep_config(sweep_config)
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

    os.makedirs(args.output_dir, exist_ok=True)

    for _ in range(count):
        try:
            run_id, params = _next_trial(api_key, entity, project, sweep_id)
        except TimeoutError as error:
            print(error)
            break
        if run_id is None:
            print("the sweep has no more trials")
            break

        print(f"trial {run_id}: {params}")
        _register_run(api_key, entity, project, sweep_id, run_id)

        params = {_local_parameter_name(name): value for name, value in params.items()}
        config = _get_trial_config(base_config, run_id, params)
        config_path = os.path.join(args.output_dir, f"{run_id}.yml")
        with open(config_path, "w") as f:
            f.write(config)

        env = _get_trial_env(run_id, sweep_id, project, entity)
        if cluster["type"] == "local":
            _run_local(config_path, env, args)
        elif cluster["type"] == "slurm":
            _submit_slurm(config, env, run_id, args, cluster, api_key)
        else:
            _submit_kubernetes(config, env, run_id, commit, cluster)


if __name__ == "__main__":
    main()
