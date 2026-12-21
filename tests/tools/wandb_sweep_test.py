import json
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from tools.wandb_sweep import __main__ as wandb_sweep
from tools.wandb_sweep import trial as wandb_sweep_trial


class _Recorder:
    """stands in for subprocess.run and records every call"""

    def __init__(self) -> None:
        self.calls = []

    def __call__(self, command: list[str], **kwargs) -> None:
        self.calls.append((command, kwargs))


def _base_config() -> dict:
    return {
        "logging_args": {"wandb_args": {"project": "sweep-project", "entity": "sweep-entity", "name": "base"}},
        "save_args": {"save_path": "checkpoints/base", "save_interval": 100},
        "optimizer_args": {"config": {"type": "AdamW", "lr": 0.01}},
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


def test_set_creates_the_missing_parents() -> None:
    config = yaml.compose("a:\n  b: 1\n")
    wandb_sweep._set(config, "a.c.d", 2)
    wandb_sweep._set(config, "a.b", [3])
    wandb_sweep._set(config, "e", 4)
    assert yaml.safe_load(yaml.serialize(config)) == {"a": {"b": [3], "c": {"d": 2}}, "e": 4}


def test_trial_config_fills_the_params() -> None:
    params = {"optimizer_args.config.lr": 0.002, "training_parameters.micro_batch_size": 8}
    config = yaml.safe_load(wandb_sweep._get_trial_config(_base_config_yaml(), "run1", params))

    expected = _base_config()
    expected["optimizer_args"]["config"]["lr"] = 0.002
    expected["training_parameters"] = {"micro_batch_size": 8}
    # wandb names every trial, the checkpoints of every trial are apart
    expected["logging_args"]["wandb_args"].pop("name")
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

    config = wandb_sweep._get_trial_config(base_config, "run1", {"optimizer_args.config.lr": 0.002})

    expected = yaml.safe_load(base_config)
    expected["optimizer_args"]["config"]["lr"] = 0.002
    expected["save_args"]["save_path"] = os.path.join(expected["save_args"]["save_path"], "run1")
    assert yaml.safe_load(config) == expected

    # written with the anchors of the config, not as id001, id002, ...
    assert "&id0" not in config and "*id0" not in config
    assert "&dense_block" in config and "*dense_block" in config


def test_next_trial_unwraps_the_params(monkeypatch: pytest.MonkeyPatch) -> None:
    run = {"type": "run", "run_id": "run1", "args": {"optimizer_args.config.lr": {"value": 0.002}}}
    graphql, queries = _fake_graphql([_heartbeat(run)])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)

    assert wandb_sweep._next_trial("key", "sweep-entity", "sweep-project", "sweep1") == (
        "run1",
        {"optimizer_args.config.lr": 0.002},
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
    graphql, _ = _fake_graphql([_heartbeat() for _ in range(30)])
    monkeypatch.setattr(wandb_sweep, "_graphql", graphql)
    monkeypatch.setattr(wandb_sweep.time, "sleep", lambda seconds: None)
    assert wandb_sweep._next_trial("key", None, "sweep-project", "sweep1") == (None, {})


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

    cluster = _cluster("national-compute")
    env = wandb_sweep._get_sweep_env("sweep1", "sweep-project", "sweep-entity")
    wandb_sweep._submit_kubernetes(_base_config_yaml(), env, "abc", cluster)

    command, kwargs = run.calls[0]
    assert command == ["kubectl", "apply", "-f", "-"]
    assert kwargs["check"]

    with open(os.path.join(wandb_sweep._REPO_ROOT, cluster["job"])) as f:
        template = yaml.safe_load(f)
    job = yaml.safe_load(kwargs["input"])

    # the run id isn't known yet, the job is named by the sweep
    prefix = f"{template['metadata']['name']}-sweep-sweep1-"
    assert job["metadata"]["name"].startswith(prefix) and len(job["metadata"]["name"]) == len(prefix) + 6
    assert job["metadata"]["labels"] == template["metadata"]["labels"]

    container = job["spec"]["template"]["spec"]["containers"][0]
    template_container = template["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == template_container["image"]
    assert container["resources"] == template_container["resources"]
    assert "stdin" not in container and "tty" not in container

    script = container["args"][0]
    assert f"git fetch -q --depth 1 {wandb_sweep._REPO_URL} abc" in script
    num_gpus = template_container["resources"]["limits"]["amd.com/gpu"]
    # the job asks for its trial once it starts, its output goes to the cluster's logdir
    assert script.rstrip().endswith(
        f"exec python -m tools.wandb_sweep.trial --config sweep-base.yml --nproc_per_node {num_gpus}"
        f" --logdir {cluster['logdir']}"
    )

    variables = {variable["name"]: variable for variable in container["env"]}
    assert "WANDB_RUN_ID" not in variables
    assert variables["WANDB_SWEEP_ID"]["value"] == "sweep1"
    assert variables["SWEEP_BASE_CONFIG"]["value"] == _base_config_yaml()
    assert variables["WANDB_API_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "wandb"


def test_submit_kubernetes_names_every_job_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Recorder()
    monkeypatch.setattr(wandb_sweep.subprocess, "run", run)

    env = wandb_sweep._get_sweep_env("sweep1", "sweep-project", None)
    for _ in range(3):
        wandb_sweep._submit_kubernetes(_base_config_yaml(), env, "abc", _cluster("national-compute"))

    names = {yaml.safe_load(kwargs["input"])["metadata"]["name"] for _, kwargs in run.calls}
    assert len(names) == 3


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

    monkeypatch.setattr(wandb_sweep.uuid, "uuid4", lambda: SimpleNamespace(hex="0123456789abcdef"))

    env = {"WANDB_SWEEP_ID": "sweep1", "WANDB_PROJECT": "sweep-project"}
    wandb_sweep._submit_kubernetes(_base_config_yaml(), env, "abc", {"type": "kubernetes", "job": str(template_path)})

    script = f"""set -euxo pipefail
git init -q /opt/workdir/trainstation
cd /opt/workdir/trainstation
git fetch -q --depth 1 {wandb_sweep._REPO_URL} abc
git checkout -q FETCH_HEAD
printf '%s' "${{SWEEP_BASE_CONFIG}}" > sweep-base.yml
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1
exec python -m tools.wandb_sweep.trial --config sweep-base.yml --nproc_per_node 4
"""

    assert yaml.safe_load(run.calls[0][1]["input"]) == {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "gpu-sweep-sweep1-012345", "namespace": "default", "labels": {"price": "7.00"}},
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
                                {"name": "WANDB_SWEEP_ID", "value": "sweep1"},
                                {"name": "WANDB_PROJECT", "value": "sweep-project"},
                                {"name": "SWEEP_BASE_CONFIG", "value": _base_config_yaml()},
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


def test_main_submits_kubernetes_jobs_without_trials(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())

    monkeypatch.setattr(wandb_sweep, "wandb", SimpleNamespace(), raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.com")
    monkeypatch.setattr(wandb_sweep, "_get_pushed_commit", lambda: "abc")

    def next_trial(*args):
        raise AssertionError("the jobs ask for their trials, not the launcher")

    monkeypatch.setattr(wandb_sweep, "_next_trial", next_trial)

    submits = []
    monkeypatch.setattr(
        wandb_sweep,
        "_submit_kubernetes",
        lambda base_config, env, commit, cluster: submits.append((base_config, env, commit)),
    )

    argv = ["--cluster", "national-compute", "--config", str(config_path), "--sweep_id", "sweep1", "--count", "3"]
    monkeypatch.setattr(sys, "argv", ["wandb_sweep"] + argv + ["--output_dir", str(tmp_path / "trials")])
    wandb_sweep.main()

    env = {
        "WANDB_SWEEP_ID": "sweep1",
        "WANDB_PROJECT": "sweep-project",
        "WANDB_BASE_URL": "https://wandb.example.com",
        "WANDB_ENTITY": "sweep-entity",
    }
    assert submits == [(_base_config_yaml(), env, "abc")] * 3
    assert not (tmp_path / "trials").exists()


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


@pytest.mark.parametrize("cluster_name,cluster", [("local", "local"), ("coreweave", "slurm")])
def test_main_creates_a_sweep_and_runs_the_trials(
    monkeypatch: pytest.MonkeyPatch, tmp_path, cluster_name: str, cluster: str
) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(_base_config_yaml())
    sweep_path = tmp_path / "sweep.yml"
    sweep_path.write_text(yaml.safe_dump({"method": "grid", "parameters": {"optimizer_args.config.lr": {}}}))
    output_dir = tmp_path / "trials"

    sweeps = []

    def sweep(sweep_config: dict, project: str, entity: str) -> str:
        sweeps.append((sweep_config, project, entity))
        return "sweep1"

    monkeypatch.setattr(wandb_sweep, "wandb", SimpleNamespace(sweep=sweep), raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.com")

    trials = [("run1", {"optimizer_args.config.lr": 0.001}), ("run2", {"optimizer_args.config.lr": 0.002})]
    next_trials = trials + [(None, {})]
    monkeypatch.setattr(wandb_sweep, "_next_trial", lambda *args: next_trials.pop(0))

    launches = []
    monkeypatch.setattr(wandb_sweep, "_run_local", lambda path, env, args: launches.append(("local", path, env)))
    monkeypatch.setattr(
        wandb_sweep,
        "_submit_slurm",
        lambda config, env, run_id, args, cluster, api_key: launches.append(("slurm", (config, api_key), env)),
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
        assert launched == {"local": str(trial_path), "slurm": (trial_config, "key")}[cluster]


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
        "optimizer_args.config.lr": {"values": [0.001, 0.002, 0.004]},
        "optimizer_args.config.weight_decay": {"values": [0, 0.1]},
        "training_parameters.micro_batch_size": {"value": 4},
        "nested": {"parameters": {"a": {"values": [1, 2]}}},
    }
    assert wandb_sweep._get_grid_size(parameters) == 12


def test_get_grid_size_needs_values() -> None:
    with pytest.raises(AssertionError, match="optimizer_args.config.lr"):
        wandb_sweep._get_grid_size({"optimizer_args.config.lr": {"min": 0.001, "max": 0.01}})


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


_GRID = {"method": "grid", "parameters": {"optimizer_args.config.lr": {"values": [0.001, 0.002, 0.004]}}}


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


def _run_trial(monkeypatch: pytest.MonkeyPatch, tmp_path, next_trial, extra_args: list[str] = []):
    """runs tools.wandb_sweep.trial in tmp_path with a fake sweep server and torchrun, returns its subprocess calls
    and exit code"""

    (tmp_path / "sweep-base.yml").write_text(_base_config_yaml())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_API_KEY", "key")
    monkeypatch.setenv("WANDB_SWEEP_ID", "sweep1")
    monkeypatch.setenv("WANDB_PROJECT", "sweep-project")
    monkeypatch.setenv("WANDB_ENTITY", "sweep-entity")
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.com")
    monkeypatch.setattr(wandb_sweep_trial, "_next_trial", next_trial)

    run = _Recorder()
    monkeypatch.setattr(
        wandb_sweep_trial.subprocess,
        "run",
        lambda command, **kwargs: run(command, **kwargs) or SimpleNamespace(returncode=3),
    )

    argv = ["trial", "--config", "sweep-base.yml", "--nproc_per_node", "8"] + extra_args
    monkeypatch.setattr(sys, "argv", argv)
    try:
        wandb_sweep_trial.main()
        code = None
    except SystemExit as exit:
        code = exit.code

    return run.calls, code


def test_trial_asks_for_its_trial_and_trains(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    asked = []
    params = {"optimizer_args.config.lr": 0.002}
    calls, code = _run_trial(monkeypatch, tmp_path, lambda *args: asked.append(args) or ("run1", params))

    assert asked == [("key", "sweep-entity", "sweep-project", "sweep1")]
    assert (tmp_path / "sweep-trial.yml").read_text() == wandb_sweep._get_trial_config(
        _base_config_yaml(), "run1", params
    )

    ((command, kwargs),) = calls
    assert command == ["torchrun", "--nproc_per_node=8", "-m", "trainstation.train", "--config", "sweep-trial.yml"]
    env = kwargs["env"]
    assert (env["WANDB_RUN_ID"], env["WANDB_RESUME"], env["WANDB_SWEEP_ID"]) == ("run1", "allow", "sweep1")
    assert env["PATH"] == os.environ["PATH"]

    # the job fails with the training
    assert code == 3


def test_trial_logs_by_run_id(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    calls, _ = _run_trial(monkeypatch, tmp_path, lambda *args: ("run1", {}), ["--logdir", "/logs"])

    ((command, _),) = calls
    assert command[:2] == ["bash", "-c"]
    assert "torchrun --nproc_per_node=8 -m trainstation.train --config sweep-trial.yml" in command[2]
    assert command[2].rstrip().endswith(") 2>&1 | tee -a /logs/run1.log")


def test_trial_when_the_sweep_is_done(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    calls, code = _run_trial(monkeypatch, tmp_path, lambda *args: (None, {}))
    assert calls == [] and code is None
    assert not (tmp_path / "sweep-trial.yml").exists()


def test_trial_needs_the_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(sys, "argv", ["trial", "--config", "sweep-base.yml", "--nproc_per_node", "8"])
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    with pytest.raises(AssertionError, match="WANDB_API_KEY"):
        wandb_sweep_trial.main()
