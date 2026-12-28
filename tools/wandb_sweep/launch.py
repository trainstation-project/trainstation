"""Launch one configured W&B training run on a Kubernetes cluster.

Example:
    python -m tools.wandb_sweep.launch --config sweep-configs/rvnohj2s.yml --cluster national-compute

The config's basename (or ``logging_args.wandb_args.id``) identifies the W&B run.
Its source commit is taken from W&B, and the latest checkpoint under the config's
save path is loaded.
"""

from __future__ import annotations

import argparse
import os
import subprocess

import wandb
import yaml

from tools.wandb_sweep.__main__ import _CLUSTERS, _get_base_url, _get_kubernetes_job, _JobDumper, _load_clusters


def _get_run_id(config: dict, config_path: str) -> str:
    wandb_args = config.get("logging_args", {}).get("wandb_args")
    if not isinstance(wandb_args, dict):
        raise ValueError("config needs logging_args.wandb_args to target an existing W&B run")
    run_id = wandb_args.get("id")
    if run_id:
        return run_id

    run_id = os.path.splitext(os.path.basename(config_path))[0]
    for suffix in ("-launch", "-resume"):
        if run_id.endswith(suffix):
            run_id = run_id[: -len(suffix)]
    if not run_id:
        raise ValueError("could not infer the W&B run ID from the config path")
    return run_id


def _get_run_config(config: dict, run, iteration: int | None) -> tuple[dict, str]:
    logged_config = dict(run.config)
    save_args = config.get("save_args")
    if not isinstance(save_args, dict) or not save_args.get("save_path"):
        raise ValueError(f"run {run.id} has no configured checkpoint save path")

    load_args = {
        "load_path": save_args["save_path"],
        "load_optimizer": True,
        "load_lr_scheduler": True,
        "load_rng_state": True,
        "load_dataloader_state": True,
        "load_experiments_tracker_state": True,
        "load_starting_iteration": True,
        "resume_learning_rate": True,
    }
    if iteration is not None:
        load_args["iteration"] = iteration
    config["load_args"] = load_args

    source_commit = logged_config.get("trainstation_commit")
    if not source_commit:
        raise ValueError(f"run {run.id} has no logged trainstation_commit")
    if logged_config.get("trainstation_modified"):
        raise ValueError(f"run {run.id} used uncommitted source changes; automatic launch cannot reproduce them")

    return config, source_commit


def _check_commit_is_pushed(commit: str) -> None:
    branches = subprocess.check_output(["git", "branch", "-r", "--contains", commit], text=True).strip()
    if not branches:
        raise ValueError(f"run commit {commit} is not present on a remote branch")


def _get_job_yaml(config_text: str, env: dict, run_id: str, commit: str, cluster: dict) -> str:
    job = yaml.safe_load(_get_kubernetes_job(config_text, env, run_id, commit, cluster))
    job["metadata"]["name"] = f"mayank-gpu-launch-{run_id}"
    return yaml.dump(job, Dumper=_JobDumper, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="launch one configured W&B training run")
    parser.add_argument("--config", required=True, help="the training config to launch")
    parser.add_argument("--cluster", default="national-compute")
    parser.add_argument("--clusters", default=_CLUSTERS)
    parser.add_argument("--iteration", type=int, default=None, help="checkpoint iteration; defaults to latest")
    parser.add_argument("--output_dir", default="sweep-configs")
    parser.add_argument("--dry_run", action="store_true", help="write config and print the Job without submitting")
    args = parser.parse_args()

    clusters = _load_clusters(args.clusters)
    if args.cluster not in clusters:
        parser.error(f"--cluster should be one of {list(clusters)}")
    cluster = clusters[args.cluster]
    if cluster["type"] != "kubernetes":
        parser.error("launching one specific run is currently supported only for Kubernetes clusters")

    with open(args.config) as config_file:
        config = yaml.safe_load(config_file)
    run_id = _get_run_id(config, args.config)
    wandb_args = config["logging_args"]["wandb_args"]
    entity = wandb_args.get("entity") or wandb.Api().default_entity
    project = wandb_args["project"]
    run = wandb.Api().run(f"{entity}/{project}/{run_id}")
    if run.state not in {"crashed", "failed"}:
        parser.error(f"run {run_id} is {run.state}; only crashed or failed runs can be launched")

    config, commit = _get_run_config(config, run, args.iteration)
    _check_commit_is_pushed(commit)
    config_text = yaml.safe_dump(config, sort_keys=False)

    os.makedirs(args.output_dir, exist_ok=True)
    config_path = os.path.join(args.output_dir, f"{run_id}-launch.yml")
    if os.path.exists(config_path):
        parser.error(f"refusing to overwrite existing launch config: {config_path}")
    with open(config_path, "w") as config_file:
        config_file.write(config_text)

    env = {
        "WANDB_RUN_ID": run_id,
        "WANDB_RESUME": "must",
        "WANDB_ENTITY": entity,
        "WANDB_PROJECT": project,
        "WANDB_BASE_URL": _get_base_url(),
    }
    job_text = _get_job_yaml(config_text, env, run_id, commit, cluster)
    print(f"launch config: {config_path}")
    print(f"source commit: {commit}")
    print(f"save path: {config['save_args']['save_path']}")
    print(
        "checkpoint: latest saved iteration" if args.iteration is None else f"checkpoint: iteration {args.iteration}"
    )

    if args.dry_run:
        print(job_text)
        return

    subprocess.run(["kubectl", "apply", "-f", "-"], input=job_text, text=True, check=True)
    print(f"submitted Kubernetes Job mayank-gpu-launch-{run_id}")


if __name__ == "__main__":
    main()
