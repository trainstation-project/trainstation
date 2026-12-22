import importlib.metadata

import pytest

from trainstation.logging_utils import logger
from trainstation.logging_utils.logger import log_environment


def test_log_environment_logs_every_package_with_its_version(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = []
    monkeypatch.setattr(logger, "log_rank_0", lambda level, msg: messages.append(msg))
    monkeypatch.setattr(logger, "warn_rank_0", lambda msg: None)

    log_environment()

    assert f"torch=={importlib.metadata.version('torch')}" in messages
    assert f"numpy=={importlib.metadata.version('numpy')}" in messages


def test_log_environment_warns_about_missing_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings = []
    monkeypatch.setattr(logger, "log_rank_0", lambda level, msg: None)
    monkeypatch.setattr(logger, "warn_rank_0", warnings.append)
    monkeypatch.setattr(logger, "is_wandb_available", lambda: False)

    log_environment()

    assert "wandb is not installed" in warnings
