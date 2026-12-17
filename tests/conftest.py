from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

_CONTRACT_ENV = {
    "OUTPUT_PATH",
    "CONFIG_PATH",
    "RUN_ID",
    "WORK_DIR",
    "INPUT_URI",
    "STUDENT_MODEL",
    "TEACHER_MODEL",
    "NPROC_PER_NODE",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "MASTER_PORT",
    "ACCELERATE_CONFIG_FILE",
    "INSTANCE_ID",
}
_PROXY_ENV = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Keep tests off real paths and away from inherited configuration."""
    for var in list(os.environ):
        if var.startswith(("REFINA_", "TEACHER_", "DATASET_")) or var in _CONTRACT_ENV:
            monkeypatch.delenv(var, raising=False)
        elif var.lower() in _PROXY_ENV:
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("REFINA_RUNS_DIR", str(tmp_path / "runs"))
    # Inside the image the default envs root holds real engine venvs, and the CLI
    # would exec into one of them, replacing the pytest process.
    monkeypatch.setenv("REFINA_ENVS_ROOT", str(tmp_path / "no-engine-envs"))
    # The default Harbor is a real Wuxi address; tests that want one start a fake.
    monkeypatch.setenv("REFINA_MODELS_HARBOR", "0")
    from refina import harbor, redact

    harbor._unreachable.clear()
    saved = set(redact._SECRETS)
    yield
    redact._SECRETS.clear()
    redact._SECRETS.update(saved)
    harbor._unreachable.clear()


@pytest.fixture
def fake_registry(monkeypatch: pytest.MonkeyPatch):
    from tests.fake_registry import FakeRegistry

    registry = FakeRegistry()
    registry.base_url = registry.start()
    monkeypatch.setenv("REFINA_MODELS_HARBOR", registry.base_url)
    yield registry
    registry.stop()


class _EventCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        from refina import events

        parsed = events.parse(record.getMessage())
        if parsed is not None:
            self.events.append(parsed)


@pytest.fixture
def emitted_events():
    """``REFINA_EVENT`` payloads logged during the test, parsed, in order."""
    collector = _EventCollector()
    logger = logging.getLogger("refina.events")
    logger.addHandler(collector)
    yield collector.events
    logger.removeHandler(collector)


@pytest.fixture
def fake_teacher():
    from tests.fake_teacher import FakeTeacher

    teacher = FakeTeacher()
    teacher.base_url = teacher.start()
    yield teacher
    teacher.stop()


@pytest.fixture
def run_dirs(tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "work"
    output = tmp_path / "output"
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    return work, output
