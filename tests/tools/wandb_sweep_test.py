import json
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from tools.wandb_sweep import __main__ as wandb_sweep


# the real one, every test gets a recorder instead (registered_runs) so that no test talks to W&B
_register_run = wandb_sweep._register_run


@pytest.fixture(autouse=True)
def registered_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    runs = []

    def register_run(api_key: str, entity: str | None, project: str, sweep_id: str, run_id: str) -> None:
        runs.append((sweep_id, run_id))

    monkeypatch.setattr(wandb_sweep, "_register_run", register_run)
    return runs


class _Recorder:
    """stands in for subprocess.run and records every call"""

    def __init__(self) -> None:
        self.calls = []

    def __call__(self, command: list[str], **kwargs) -> None:
        self.calls.append((command, kwargs))


def _base_config() -> dict:
    return {
        "logging_args": {"wandb_args": {"project": "sweep-project", "entity": "sweep-entity"}},
        "save_args": {"save_path": "checkpoints/base", "save_interval": 100},
        "optimizer_args": [
            {"name": "no_weight_decay", "patterns": ["*.bias"], "config": {"type": "Adam", "lr": 0.01}},
            {"name": "normal", "patterns": ["*"], "config": {"type": "Adam", "lr": 0.01}},
        ],
    }


def _base_config_yaml() -> str:
    return yaml.safe_dump(_base_config(), sort_keys=False)


def _heartbeat(*commands: dict) -> dict:
    return {"agentHeartbeat": {"commands": json.dumps(list(commands))}}


def _fake_graphql(heartbeats: list[dict]):
    """answers the agent registration, then every heartbeat in turn, and records the queries"""

    queries = []

    def graphql(api_key: str, query: str, variables: dict) -> dict:
        queries.append((query, variables))
        if query == wandb_sweep._REGISTER_AGENT:
            return {"createAgent": {"agent": {"id": "agent-1"}}}
        return heartbeats.pop(0)

    return graphql, queries


def _fake_run_count_graphql(run_counts: list[int]):
    """answers every run count query with the next count, and records the queries"""

    queries = []

    def graphql(api_key: str, query: str, variables: dict) -> dict:
        queries.append((query, variables))
        if query == wandb_sweep._GET_RUN_COUNT:
            return {"project": {"sweep": {"runCount": run_counts.pop(0)}}}
        return {}

    return graphql, queries


def test_register_run_creates_the_run_and_waits_until_the_sweep_counts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # the sweep counts 3 runs, and the new one only on the third query after it is created
    graphql, queries = _fake_run_count_graphql([3, 3, 3, 4])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    monkeypatch.setattr(wandb_sweep.time, "sleep", lambda seconds: None)

    _register_run("key", "sweep-entity", "sweep-project", "sweep1", "run1")

    run_count = (wandb_sweep._GET_RUN_COUNT, {"sweep": "sweep1", "project": "sweep-project", "entity": "sweep-entity"})
    register = (
        wandb_sweep._REGISTER_RUN,
        {"name": "run1", "project": "sweep-project", "entity": "sweep-entity", "sweep": "sweep1"},
    )
    assert queries == [run_count, register, run_count, run_count, run_count]


def test_register_run_stops_waiting_after_the_timeout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    graphql, _ = _fake_run_count_graphql([3] * 100)
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    monkeypatch.setattr(wandb_sweep.time, "sleep", lambda seconds: None)

    _register_run("key", None, "sweep-project", "sweep1", "run1", timeout=5)
    assert "didn't count the run run1 in 5 seconds" in capsys.readouterr().out


def test_register_run_does_not_stop_the_sweep_on_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def graphql(api_key: str, query: str, variables: dict) -> dict:
        raise RuntimeError("W&B API error")

    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    _register_run("key", None, "sweep-project", "sweep1", "run1")
    assert "couldn't create the run run1" in capsys.readouterr().out


def test_set_creates_the_missing_parents() -> None:
    config = yaml.compose("a:\n  b: 1\n")
    wandb_sweep._set(config, "a.c.d", 2)
    wandb_sweep._set(config, "a.b", [3])
    wandb_sweep._set(config, "e", 4)
    assert yaml.safe_load(yaml.serialize(config)) == {"a": {"b": [3], "c": {"d": 2}}, "e": 4}


def test_set_an_item_of_a_list() -> None:
    config = yaml.compose(_base_config_yaml())
    wandb_sweep._set(config, "optimizer_args.1.config.lr", 0.5)
    assert [args["config"]["lr"] for args in yaml.safe_load(yaml.serialize(config))["optimizer_args"]] == [0.01, 0.5]


def test_set_inlines_a_yaml_file(tmp_path) -> None:
    path = tmp_path / "optimizers.yml"
    path.write_text(yaml.safe_dump(_base_config()["optimizer_args"]))
    config = yaml.compose(f"optimizer_args: {path}\n")

    wandb_sweep._set(config, "optimizer_args.*.config.lr", 0.5)
    assert [args["config"]["lr"] for args in yaml.safe_load(yaml.serialize(config))["optimizer_args"]] == [0.5, 0.5]


def test_trial_config_fills_the_params() -> None:
    params = {"optimizer_args.*.config.lr": 0.002, "training_parameters.micro_batch_size": 8}
    config = yaml.safe_load(wandb_sweep._get_trial_config(_base_config_yaml(), "run1", params))

    expected = _base_config()
    for optimizer_args in expected["optimizer_args"]:
        optimizer_args["config"]["lr"] = 0.002
    expected["training_parameters"] = {"micro_batch_size": 8}
    # the checkpoints of every trial are apart
    expected["save_args"]["save_path"] = os.path.join("checkpoints/base", "run1")
    assert config == expected


def test_trial_config_without_save_args() -> None:
    base_config = _base_config()
    base_config.pop("save_args")
    config = wandb_sweep._get_trial_config(yaml.safe_dump(base_config), "run1", {})
    assert "save_args" not in yaml.safe_load(config)


def test_trial_config_with_a_swept_save_path() -> None:
    config = wandb_sweep._get_trial_config(_base_config_yaml(), "run1", {"save_args.save_path": "elsewhere"})
    assert yaml.safe_load(config)["save_args"]["save_path"] == os.path.join("elsewhere", "run1")


def test_trial_config_keeps_the_anchors() -> None:
    base_config = """logging_args:
  wandb_args:
    project: sweep-project
model_args:
  hidden_size: &hidden_size 256
  blocks:
  - &dense_block
    norm: &norm
      normalized_shape: *hidden_size
    mlp:
      in_features: *hidden_size
  - *dense_block
  norm: *norm
"""

    config = wandb_sweep._get_trial_config(base_config, "run1", {"model_args.hidden_size": 512})

    # the anchors keep their names, a swept value replaces only its own key, so the other uses of the anchor
    # keep 256 and the anchor moves to the first of them
    assert (
        config
        == """logging_args:
  wandb_args:
    project: sweep-project
model_args:
  hidden_size: 512
  blocks:
  - &dense_block
    norm: &norm
      normalized_shape: &hidden_size 256
    mlp:
      in_features: *hidden_size
  - *dense_block
  norm: *norm
"""
    )


def test_trial_config_of_a_real_config() -> None:
    with open(os.path.join(wandb_sweep._REPO_ROOT, "configs", "test.yml")) as f:
        base_config = f.read()
    base_config = base_config.replace("logging_args:\n", "logging_args:\n  wandb_args:\n    project: p\n", 1)

    config = wandb_sweep._get_trial_config(base_config, "run1", {"optimizer_args.*.config.lr": 0.002})

    # the optimizers file of the config is inlined
    expected = yaml.safe_load(base_config)
    with open(os.path.join(wandb_sweep._REPO_ROOT, expected["optimizer_args"])) as f:
        expected["optimizer_args"] = yaml.safe_load(f)
    for optimizer_args in expected["optimizer_args"]:
        optimizer_args["config"]["lr"] = 0.002
    expected["save_args"]["save_path"] = os.path.join(expected["save_args"]["save_path"], "run1")
    assert yaml.safe_load(config) == expected

    # written with the anchors of the config, not as id001, id002, ...
    assert "&id0" not in config and "*id0" not in config
    assert "&dense_block" in config and "*dense_block" in config
    # and of the optimizers file it inlines (the lr of every optimizer is the swept value, not the alias of one)
    assert "&weight" in config and "*weight" in config
    assert "&betas" in config and "*betas" in config


def test_trial_config_renames_an_anchor_of_an_inlined_file_used_by_the_config(tmp_path) -> None:
    # the optimizers file and the config both have an anchor named lr, for different values
    path = tmp_path / "optimizers.yml"
    path.write_text(
        "- name: a\n  patterns: ['*']\n  config: {type: SGD, lr: &lr 0.1}\n"
        "- name: b\n  patterns: ['*']\n  config: {type: SGD, lr: *lr}\n"
    )
    base_config = (
        f"optimizer_args: {path}\nlogging_args:\n  wandb_args:\n    project: p\n"
        "lr_scheduler_args: {num_warmup_steps: &lr 100, num_decay_steps: *lr}\n"
    )

    config = wandb_sweep._get_trial_config(base_config, "run1", {"optimizer_args.0.config.momentum": 0.9})

    # every alias keeps its value: the anchor of the file gets a name of its own
    trial = yaml.safe_load(config)
    assert [args["config"]["lr"] for args in trial["optimizer_args"]] == [0.1, 0.1]
    assert trial["lr_scheduler_args"] == {"num_warmup_steps": 100, "num_decay_steps": 100}
    assert "&lr_2" in config and "&id0" not in config


def test_next_trial_unwraps_the_params(monkeypatch: pytest.MonkeyPatch) -> None:
    run = {"type": "run", "run_id": "run1", "args": {"optimizer_args.*.config.lr": {"value": 0.002}}}
    graphql, queries = _fake_graphql([_heartbeat(run)])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)

    assert wandb_sweep._next_trial("key", "sweep-entity", "sweep-project", "sweep1") == (
        "run1",
        {"optimizer_args.*.config.lr": 0.002},
    )
    registration = queries[0][1]["input"]
    assert (registration["sweep"], registration["projectName"], registration["entityName"]) == (
        "sweep1",
        "sweep-project",
        "sweep-entity",
    )
    assert queries[1][1]["id"] == "agent-1"


def test_next_trial_waits_for_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    run = {"type": "run", "run_id": "run1", "args": {}}
    graphql, _ = _fake_graphql([{"agentHeartbeat": {"commands": None}}, _heartbeat(), _heartbeat(run)])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    sleeps = []
    monkeypatch.setattr(wandb_sweep.time, "sleep", sleeps.append)

    assert wandb_sweep._next_trial("key", None, "sweep-project", "sweep1") == ("run1", {})
    assert len(sleeps) == 2


@pytest.mark.parametrize("command_type", ["stop", "exit"])
def test_next_trial_when_the_sweep_is_done(monkeypatch: pytest.MonkeyPatch, command_type: str) -> None:
    graphql, _ = _fake_graphql([_heartbeat({"type": command_type})])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    assert wandb_sweep._next_trial("key", None, "sweep-project", "sweep1") == (None, {})


def test_next_trial_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    graphql, _ = _fake_graphql([_heartbeat() for _ in range(100)])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    slept = []
    monkeypatch.setattr(wandb_sweep.time, "sleep", slept.append)

    # a sweep that sends nothing is not done, the wait fails instead of ending the sweep
    with pytest.raises(TimeoutError, match="sweep1"):
        wandb_sweep._next_trial("key", None, "sweep-project", "sweep1", timeout=120)

    # every 2 seconds for the first minute, then every 10
    assert slept == [2] * 30 + [10] * 6


def test_graphql_raises_on_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"errors": ["bad sweep"]})
    monkeypatch.setattr(wandb_sweep, "requests", SimpleNamespace(post=lambda *args, **kwargs: response), raising=False)

    with pytest.raises(RuntimeError, match="bad sweep"):
        wandb_sweep._graphql("key", "query", {})


def test_graphql_returns_the_data(monkeypatch: pytest.MonkeyPatch) -> None:
    posts = []
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": {"x": 1}})

    def post(url: str, **kwargs):
        posts.append((url, kwargs))
        return response

    monkeypatch.setattr(wandb_sweep, "requests", SimpleNamespace(post=post), raising=False)
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example")

    assert wandb_sweep._graphql("key", "query", {"a": 1}) == {"x": 1}
    url, kwargs = posts[0]
    assert url == "https://wandb.example/graphql"
    assert kwargs["auth"] == ("api", "key")
    assert kwargs["json"] == {"query": "query", "variables": {"a": 1}}


def test_pushed_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = {"rev-parse": "abc\n", "branch": "  origin/main\n"}
    monkeypatch.setattr(wandb_sweep.subprocess, "check_output", lambda command, **kwargs: outputs[command[1]])
    assert wandb_sweep._get_pushed_commit() == "abc"

    outputs["branch"] = ""
    with pytest.raises(AssertionError, match="push abc first"):
        wandb_sweep._get_pushed_commit()


def test_run_local(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    wandb_sweep._run_local("trial.yml", {"WANDB_RUN_ID": "run1"}, SimpleNamespace(nproc_per_node=4))

    command, kwargs = run.calls[0]
    assert command == [
        "torchrun",
        "--nproc_per_node=4",
        "-m",
        "trainstation.train",
        "--config",
        os.path.abspath("trial.yml"),
    ]
    assert kwargs["env"]["WANDB_RUN_ID"] == "run1"
    assert kwargs["env"]["PATH"] == os.environ["PATH"]
    assert kwargs["cwd"] == wandb_sweep._REPO_ROOT


def _cluster(name: str) -> dict:
    return wandb_sweep._load_clusters(wandb_sweep._CLUSTERS)[name]


def test_clusters() -> None:
    clusters = wandb_sweep._load_clusters(wandb_sweep._CLUSTERS)
    assert {name: cluster["type"] for name, cluster in clusters.items()} == {
        "local": "local",
        "coreweave": "slurm",
        "national-compute": "kubernetes",
    }

    for cluster in clusters.values():
        for key in ["job_script", "job"]:
            if key in cluster:
                assert os.path.isfile(os.path.join(wandb_sweep._REPO_ROOT, cluster[key]))


def test_cluster_with_an_unknown_type(tmp_path) -> None:
    path = tmp_path / "clusters.yml"
    path.write_text(yaml.safe_dump({"aws": {"type": "ec2"}}))
    with pytest.raises(AssertionError, match="the type of aws"):
        wandb_sweep._load_clusters(str(path))


def test_submit_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    config = wandb_sweep._get_trial_config(_base_config_yaml(), "run1", {})
    cluster = _cluster("coreweave")
    wandb_sweep._submit_slurm(config, {"WANDB_RUN_ID": "run1"}, "run1", SimpleNamespace(num_nodes=2), cluster, "key")

    command, kwargs = run.calls[0]
    assert command[:2] == ["ssh", cluster["ssh_host"]]
    assert command[2].startswith(f"cd {cluster['workdir']} && ")
    assert kwargs["input"] == config
    assert kwargs["check"]


def test_submit_slurm_remote_command(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """runs the command sent over ssh in a local shell, with a fake sbatch that records what it got"""

    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    workdir = tmp_path / "checkout dir"
    workdir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > sbatch-args\nprintf "%s" "$WANDB_API_KEY" > sbatch-key\n')
    sbatch.chmod(0o755)

    cluster = {
        "type": "slurm",
        "ssh_host": "cluster",
        "workdir": shlex.quote(str(workdir)),
        "job_script": "scripts/slurm/train-job.sh",
        "sbatch_args": ["--partition=b300"],
    }
    config = wandb_sweep._get_trial_config(_base_config_yaml(), "run1", {})
    env = {"WANDB_RUN_ID": "run1", "WANDB_SWEEP_ID": "sweep1"}
    wandb_sweep._submit_slurm(config, env, "run1", SimpleNamespace(num_nodes=2), cluster, "key with 'quotes'")

    command, kwargs = run.calls[0]
    monkeypatch.undo()
    subprocess.run(
        ["bash", "-c", command[2]],
        input=kwargs["input"],
        text=True,
        check=True,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)},
    )

    assert (workdir / "sweep-configs" / "run1.yml").read_text() == config
    assert (workdir / "sbatch-args").read_text().splitlines() == [
        "--job-name=sweep-run1",
        "--nodes=2",
        "--export=ALL,WANDB_RUN_ID=run1,WANDB_SWEEP_ID=sweep1",
        "--partition=b300",
        "scripts/slurm/train-job.sh",
        "sweep-configs/run1.yml",
    ]
    assert (workdir / "sbatch-key").read_text() == "key with 'quotes'"


def test_submit_kubernetes(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    config = wandb_sweep._get_trial_config(_base_config_yaml(), "run1", {})
    cluster = _cluster("national-compute")
    wandb_sweep._submit_kubernetes(config, {"WANDB_RUN_ID": "run1"}, "run1", "abc", cluster)

    command, kwargs = run.calls[0]
    assert command == ["kubectl", "apply", "-f", "-"]
    assert kwargs["check"]

    with open(os.path.join(wandb_sweep._REPO_ROOT, cluster["job"])) as f:
        template = yaml.safe_load(f)
    job = yaml.safe_load(kwargs["input"])

    assert job["metadata"]["name"] == f"{template['metadata']['name']}-sweep-run1"
    assert job["metadata"]["labels"] == template["metadata"]["labels"]

    container = job["spec"]["template"]["spec"]["containers"][0]
    template_container = template["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == template_container["image"]
    assert container["resources"] == template_container["resources"]
    assert "stdin" not in container and "tty" not in container

    script = container["args"][0]
    assert f"git fetch -q --depth 1 {wandb_sweep._REPO_URL} abc" in script
    num_gpus = template_container["resources"]["limits"]["amd.com/gpu"]
    assert f"torchrun --nproc_per_node={num_gpus} -m trainstation.train --config sweep-trial.yml" in script

    env = {variable["name"]: variable for variable in container["env"]}
    assert env["WANDB_RUN_ID"]["value"] == "run1"
    assert env["SWEEP_TRIAL_CONFIG"]["value"] == config
    assert env["WANDB_API_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "wandb"

    # the output of the trial is also appended to its log in the cluster's logdir, named by the W&B run id
    assert script.rstrip().endswith(f") 2>&1 | tee -a {cluster['logdir']}/run1.log")


def test_logged_command_keeps_the_output_and_the_failure(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    log = tmp_path / "logs" / "run1.log"
    command = wandb_sweep._get_logged_command("set -e\necho out\necho err >&2\nfalse\necho never\n", str(log))

    # subprocess.run is only monkeypatched by other tests, this one runs bash
    env = {**os.environ, "WANDB_RUN_ID": "run1"}
    for _ in range(2):
        result = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)

        # the job fails with the trial, the output is still printed
        assert result.returncode != 0
        assert "out" in result.stdout and "err" in result.stdout

    # every run is appended, with a header, stdout and stderr, until the failure
    lines = log.read_text().splitlines()
    assert len(lines) == 6
    assert lines[0].startswith("=== ") and "trial run1 on" in lines[0]
    assert lines[1:3] == ["out", "err"] and lines[3:6][1:] == ["out", "err"]
    assert "never" not in log.read_text()


def test_submit_kubernetes_full_job(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """the whole job sent to kubectl, from a template like scripts/national-compute/interactive.yml"""

    template = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "gpu", "namespace": "default", "labels": {"price": "7.00"}},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "shell",
                            "image": "trainstation:latest",
                            "command": ["/bin/bash", "-lc"],
                            "args": ["exec sleep infinity"],
                            "stdin": True,
                            "tty": True,
                            "resources": {"requests": {"nvidia.com/gpu": 4}, "limits": {"nvidia.com/gpu": 4}},
                            "volumeMounts": [{"name": "shared", "mountPath": "/mnt/shared"}],
                        }
                    ],
                    "volumes": [{"name": "shared", "hostPath": {"path": "/mnt/shared"}}],
                }
            },
        },
    }
    template_path = tmp_path / "job.yml"
    template_path.write_text(yaml.safe_dump(template))

    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    config = wandb_sweep._get_trial_config(_base_config_yaml(), "run1", {"optimizer_args.*.config.lr": 0.002})
    env = {"WANDB_RUN_ID": "run1", "WANDB_RESUME": "allow", "WANDB_SWEEP_ID": "sweep1"}
    wandb_sweep._submit_kubernetes(config, env, "run1", "abc", {"type": "kubernetes", "job": str(template_path)})

    script = f"""set -euxo pipefail
git init -q /opt/workdir/trainstation
cd /opt/workdir/trainstation
git fetch -q --depth 1 {wandb_sweep._REPO_URL} abc
git checkout -q FETCH_HEAD
# builds the Rust extension of the package into the checkout, the dependencies are in the image
uv pip install -q --no-deps -e .
printf '%s' "${{SWEEP_TRIAL_CONFIG}}" > sweep-trial.yml
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1
torchrun --nproc_per_node=4 -m trainstation.train --config sweep-trial.yml
"""
    trial_config = """logging_args:
  wandb_args:
    project: sweep-project
    entity: sweep-entity
save_args:
  save_path: checkpoints/base/run1
  save_interval: 100
optimizer_args:
- name: no_weight_decay
  patterns:
  - '*.bias'
  config:
    type: Adam
    lr: 0.002
- name: normal
  patterns:
  - '*'
  config:
    type: Adam
    lr: 0.002
"""

    assert yaml.safe_load(run.calls[0][1]["input"]) == {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "gpu-sweep-run1", "namespace": "default", "labels": {"price": "7.00"}},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "shell",
                            "image": "trainstation:latest",
                            "command": ["/bin/bash", "-lc"],
                            "args": [script],
                            "resources": {"requests": {"nvidia.com/gpu": 4}, "limits": {"nvidia.com/gpu": 4}},
                            "volumeMounts": [{"name": "shared", "mountPath": "/mnt/shared"}],
                            "env": [
                                {"name": "WANDB_RUN_ID", "value": "run1"},
                                {"name": "WANDB_RESUME", "value": "allow"},
                                {"name": "WANDB_SWEEP_ID", "value": "sweep1"},
                                {"name": "SWEEP_TRIAL_CONFIG", "value": trial_config},
                                {
                                    "name": "WANDB_API_KEY",
                                    "valueFrom": {
                                        "secretKeyRef": {"name": "wandb", "key": "WANDB_API_KEY", "optional": True}
                                    },
                                },
                            ],
                        }
                    ],
                    "volumes": [{"name": "shared", "hostPath": {"path": "/mnt/shared"}}],
                }
            },
        },
    }


def test_main_submits_a_kubernetes_job_per_trial(
    monkeypatch: pytest.MonkeyPatch, tmp_path, registered_runs: list[tuple[str, str]]
) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())

    monkeypatch.setattr(wandb_sweep, "wandb", SimpleNamespace(), raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setattr(wandb_sweep, "_get_pushed_commit", lambda: "abc")

    trials = [("run1", {"optimizer_args.*.config.lr": 0.001}), ("run2", {"optimizer_args.*.config.lr": 0.002})]
    next_trials = trials + [(None, {})]
    monkeypatch.setattr(wandb_sweep, "_next_trial", lambda *args: next_trials.pop(0))

    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    argv = ["--cluster", "national-compute", "--config", str(config_path), "--sweep_id", "sweep1", "--count", "5"]
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv + ["--output_dir", str(tmp_path / "trials")])
    wandb_sweep.main()

    # every run is created on W&B as it is handed out, so the next trial gets the next number (and colour)
    assert registered_runs == [("sweep1", run_id) for run_id, _ in trials]

    # one job per trial, each with only its own config
    assert len(run.calls) == len(trials)
    for (run_id, params), (command, kwargs) in zip(trials, run.calls):
        assert command == ["kubectl", "apply", "-f", "-"]

        job = yaml.safe_load(kwargs["input"])
        assert job["metadata"]["name"].endswith(f"-sweep-{run_id}")

        env = {
            variable["name"]: variable.get("value")
            for variable in job["spec"]["template"]["spec"]["containers"][0]["env"]
        }
        assert env["WANDB_RUN_ID"] == run_id
        assert env["WANDB_SWEEP_ID"] == "sweep1"
        trial_config = wandb_sweep._get_trial_config(_base_config_yaml(), run_id, params)
        assert env["SWEEP_TRIAL_CONFIG"] == trial_config


class _NoWandb:
    def __getattr__(self, name: str):
        pytest.fail(f"a dry run doesn't use W&B (wandb.{name})")


@pytest.mark.parametrize("cluster", ["national-compute", "local"])
@pytest.mark.parametrize("count,num_trials", [(None, 2), (1, 1)])
def test_main_dry_run_only_writes_the_configs(
    monkeypatch: pytest.MonkeyPatch, tmp_path, cluster: str, count: int | None, num_trials: int
) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())
    sweep_path = tmp_path / "sweep.yml"
    sweep_path.write_text(
        yaml.safe_dump({"method": "grid", "parameters": {"optimizer_args.*.config.lr": {"values": [0.001, 0.002]}}})
    )

    # no W&B (no sweep, no run, no API key), no commit and nothing launched
    monkeypatch.setattr(wandb_sweep, "wandb", _NoWandb(), raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb_sweep, "_next_trial", lambda *args: pytest.fail("a dry run takes no trial from W&B"))
    monkeypatch.setattr(wandb_sweep, "_get_pushed_commit", lambda: pytest.fail("a dry run needs no commit"))
    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    output_dir = tmp_path / "trials"
    argv = ["--cluster", cluster, "--config", str(config_path), "--sweep", str(sweep_path)]
    argv += ["--output_dir", str(output_dir), "--dry_run"] + ([] if count is None else ["--count", str(count)])
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv)
    wandb_sweep.main()

    assert run.calls == []
    # the config of every trial of the grid (the first --count), named dry-run-<i>, and nothing else
    assert sorted(path.name for path in output_dir.iterdir()) == [f"dry-run-{i}.yml" for i in range(num_trials)]
    for index, lr in enumerate([0.001, 0.002][:num_trials]):
        trial_config = wandb_sweep._get_trial_config(
            _base_config_yaml(), f"dry-run-{index}", {"optimizer_args.*.config.lr": lr}
        )
        assert (output_dir / f"dry-run-{index}.yml").read_text() == trial_config


def test_main_dry_run_needs_a_sweep_config(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    argv = ["--cluster", "local", "--config", str(tmp_path / "config.yml"), "--sweep_id", "sweep1", "--dry_run"]
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv)
    with pytest.raises(SystemExit):
        wandb_sweep.main()


def test_dry_run_needs_a_grid_sweep(tmp_path) -> None:
    with pytest.raises(AssertionError, match="a dry run needs a grid sweep"):
        wandb_sweep._dry_run(_base_config_yaml(), {"method": "bayes", "parameters": {}}, None, str(tmp_path))


def test_get_grid_trials() -> None:
    parameters = {
        "a": {"values": [1, 2]},
        "b": {"value": "x"},
        "c": {"parameters": {"d": {"values": [3, 4]}}},
    }

    # every combination, in the order of the parameters, as many as the size of the grid
    assert wandb_sweep._get_grid_trials(parameters) == [
        {"a": 1, "b": "x", "c": {"d": 3}},
        {"a": 1, "b": "x", "c": {"d": 4}},
        {"a": 2, "b": "x", "c": {"d": 3}},
        {"a": 2, "b": "x", "c": {"d": 4}},
    ]
    assert len(wandb_sweep._get_grid_trials(parameters)) == wandb_sweep._get_grid_size(parameters)


@pytest.mark.parametrize("sweep_args", [[], ["--sweep", "sweep.yml", "--sweep_id", "sweep1"]])
def test_main_needs_one_sweep(monkeypatch: pytest.MonkeyPatch, sweep_args: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["wandb_sweep", "--cluster", "local", "--config", "config.yml"] + sweep_args)
    with pytest.raises(SystemExit):
        wandb_sweep.main()


def test_main_needs_a_known_cluster(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    argv = ["wandb_sweep", "--cluster", "aws", "--config", "config.yml", "--sweep_id", "sweep1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        wandb_sweep.main()
    assert "--cluster should be one of ['local', 'coreweave', 'national-compute']" in capsys.readouterr().err


@pytest.mark.parametrize(
    "cluster_name,cluster", [("local", "local"), ("coreweave", "slurm"), ("national-compute", "kubernetes")]
)
def test_main_creates_a_sweep_and_runs_the_trials(
    monkeypatch: pytest.MonkeyPatch, tmp_path, cluster_name: str, cluster: str
) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())
    sweep_path = tmp_path / "sweep.yml"
    sweep_path.write_text(yaml.safe_dump({"method": "grid", "parameters": {"optimizer_args.*.config.lr": {}}}))
    output_dir = tmp_path / "trials"

    sweeps = []

    def sweep(sweep_config: dict, project: str, entity: str) -> str:
        sweeps.append((sweep_config, project, entity))
        return "sweep1"

    monkeypatch.setattr(wandb_sweep, "wandb", SimpleNamespace(sweep=sweep), raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.com")

    trials = [("run1", {"optimizer_args.*.config.lr": 0.001}), ("run2", {"optimizer_args.*.config.lr": 0.002})]
    next_trials = trials + [(None, {})]
    monkeypatch.setattr(wandb_sweep, "_next_trial", lambda *args: next_trials.pop(0))
    monkeypatch.setattr(wandb_sweep, "_get_pushed_commit", lambda: "abc")

    launches = []
    monkeypatch.setattr(wandb_sweep, "_run_local", lambda path, env, args: launches.append(("local", path, env)))
    monkeypatch.setattr(
        wandb_sweep,
        "_submit_slurm",
        lambda config, env, run_id, args, cluster, api_key: launches.append(("slurm", (config, api_key), env)),
    )
    monkeypatch.setattr(
        wandb_sweep,
        "_submit_kubernetes",
        lambda config, env, run_id, commit, cluster: launches.append(("kubernetes", commit, env)),
    )

    argv = ["--cluster", cluster_name, "--config", str(config_path), "--sweep", str(sweep_path)]
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv + ["--count", "5", "--output_dir", str(output_dir)])
    wandb_sweep.main()

    assert sweeps == [(yaml.safe_load(sweep_path.read_text()), "sweep-project", "sweep-entity")]
    # the sweep ran out after two trials
    assert [launch[0] for launch in launches] == [cluster, cluster]

    for (run_id, params), (_, launched, env) in zip(trials, launches):
        # the trial looks the sweep up in the entity and project of the config, on the server of the sweep
        assert env == {
            "WANDB_RUN_ID": run_id,
            "WANDB_RESUME": "allow",
            "WANDB_SWEEP_ID": "sweep1",
            "WANDB_PROJECT": "sweep-project",
            "WANDB_ENTITY": "sweep-entity",
            "WANDB_BASE_URL": "https://wandb.example.com",
        }

        trial_path = output_dir / f"{run_id}.yml"
        trial_config = wandb_sweep._get_trial_config(_base_config_yaml(), run_id, params)
        assert trial_path.read_text() == trial_config
        assert launched == {"local": str(trial_path), "slurm": (trial_config, "key"), "kubernetes": "abc"}[cluster]


def test_main_joins_an_existing_sweep(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())

    def sweep(*args, **kwargs):
        raise AssertionError("an existing sweep is not created again")

    monkeypatch.setattr(
        wandb_sweep, "wandb", SimpleNamespace(sweep=sweep, Api=lambda: SimpleNamespace(api_key="key")), raising=False
    )
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    next_trial_args = []
    monkeypatch.setattr(wandb_sweep, "_next_trial", lambda *args: next_trial_args.append(args) or (None, {}))

    argv = ["--cluster", "local", "--config", str(config_path), "--sweep_id", "sweep1", "--count", "1"]
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv + ["--output_dir", str(tmp_path / "trials")])
    wandb_sweep.main()

    assert next_trial_args == [("key", "sweep-entity", "sweep-project", "sweep1")]


def test_get_grid_size() -> None:
    parameters = {
        "optimizer_args.*.config.lr": {"values": [0.001, 0.002, 0.004]},
        "optimizer_args.config.weight_decay": {"values": [0, 0.1]},
        "training_parameters.micro_batch_size": {"value": 4},
        "nested": {"parameters": {"a": {"values": [1, 2]}}},
    }
    assert wandb_sweep._get_grid_size(parameters) == 12


def test_get_grid_size_needs_values() -> None:
    with pytest.raises(AssertionError, match="optimizer_args.*.config.lr"):
        wandb_sweep._get_grid_size({"optimizer_args.*.config.lr": {"min": 0.001, "max": 0.01}})


def _run_main_without_count(monkeypatch: pytest.MonkeyPatch, tmp_path, sweep_args: list[str], api_sweep=None) -> int:
    """runs main without --count, returns the number of trials it asked for"""

    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())

    def get_sweep(path: str) -> SimpleNamespace:
        assert path == "sweep-entity/sweep-project/sweep1"
        return api_sweep

    api = SimpleNamespace(api_key="key", default_entity="me", sweep=get_sweep)
    monkeypatch.setattr(
        wandb_sweep, "wandb", SimpleNamespace(sweep=lambda *args, **kwargs: "sweep1", Api=lambda: api), raising=False
    )
    monkeypatch.setenv("WANDB_API_KEY", "key")

    num_trials = []
    monkeypatch.setattr(
        wandb_sweep, "_next_trial", lambda *args: num_trials.append(1) or (f"run{len(num_trials)}", {})
    )
    monkeypatch.setattr(wandb_sweep, "_run_local", lambda path, env, args: None)

    argv = ["--cluster", "local", "--config", str(config_path)] + sweep_args
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv + ["--output_dir", str(tmp_path / "trials")])
    wandb_sweep.main()

    return len(num_trials)


_GRID = {"method": "grid", "parameters": {"optimizer_args.*.config.lr": {"values": [0.001, 0.002, 0.004]}}}


def test_main_runs_the_whole_grid_without_count(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    sweep_path = tmp_path / "sweep.yml"
    sweep_path.write_text(yaml.safe_dump(_GRID))

    assert _run_main_without_count(monkeypatch, tmp_path, ["--sweep", str(sweep_path)]) == 3


def test_main_runs_the_rest_of_an_existing_grid_without_count(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # one of the 3 trials already ran
    api_sweep = SimpleNamespace(config=_GRID, runs=[SimpleNamespace()])
    assert _run_main_without_count(monkeypatch, tmp_path, ["--sweep_id", "sweep1"], api_sweep) == 2


def test_main_needs_count_for_a_bayes_sweep(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    sweep_path = tmp_path / "sweep.yml"
    sweep_path.write_text(yaml.safe_dump({**_GRID, "method": "bayes"}))

    with pytest.raises(SystemExit):
        _run_main_without_count(monkeypatch, tmp_path, ["--sweep", str(sweep_path)])
