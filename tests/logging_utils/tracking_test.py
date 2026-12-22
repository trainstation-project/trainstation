import subprocess

import pytest

from trainstation.logging_utils import tracking
from trainstation.logging_utils.tracking import get_git_info


def _git(cwd: str, *command: str) -> str:
    return subprocess.check_output(["git", *command], cwd=cwd, text=True).strip()


def test_git_info_is_the_checkout_of_trainstation() -> None:
    git_info = get_git_info()

    assert git_info["trainstation_commit"] == _git(".", "rev-parse", "HEAD")
    assert git_info["trainstation_branch"] == _git(".", "branch", "--show-current")
    assert isinstance(git_info["trainstation_modified"], bool)


def test_git_info_counts_only_changes_of_tracked_files(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    repository = str(tmp_path)
    _git(repository, "init", "-q", "-b", "trial")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(repository, "add", "code.py")
    _git(repository, "-c", "user.name=test", "-c", "user.email=test@test", "commit", "-q", "-m", "code")
    # the git commands run in the folder of the module
    monkeypatch.setattr(tracking, "__file__", str(tmp_path / "code.py"))

    # like the config a sweep trial writes into its checkout
    (tmp_path / "sweep-trial.yml").write_text("{}\n")
    assert get_git_info() == {
        "trainstation_commit": _git(repository, "rev-parse", "HEAD"),
        "trainstation_branch": "trial",
        "trainstation_modified": False,
    }

    (tmp_path / "code.py").write_text("x = 2\n")
    assert get_git_info()["trainstation_modified"]


def test_git_info_is_empty_outside_a_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(tracking, "__file__", str(tmp_path / "code.py"))
    assert get_git_info() == {}


def test_git_info_of_a_detached_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    repository = str(tmp_path)
    _git(repository, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(repository, "add", "code.py")
    _git(repository, "-c", "user.name=test", "-c", "user.email=test@test", "commit", "-q", "-m", "code")
    # how a sweep trial checks out its commit
    _git(repository, "checkout", "-q", "--detach")
    monkeypatch.setattr(tracking, "__file__", str(tmp_path / "code.py"))

    assert get_git_info()["trainstation_branch"] == "(detached)"
