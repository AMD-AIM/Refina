from __future__ import annotations

import logging

import pytest

from refina.cli import configure_logging
from refina.upload.presigned import PresignedUploader
from tests.fake_upload import FakeUploadServer


@pytest.fixture(autouse=True)
def _fresh_logger():
    ours = logging.getLogger("refina")
    saved = list(ours.handlers)
    ours.handlers = []
    yield
    ours.handlers = saved


def test_a_framework_reconfiguring_root_logging_does_not_silence_us(capsys):
    # Importing ms-swift calls basicConfig(force=True), which drops handlers from
    # the root logger. Ours must survive that.
    configure_logging()
    logging.basicConfig(force=True)
    logging.getLogger("refina.engines.easydistill_swift").info("stage 2/2 starting")
    assert "stage 2/2 starting" in capsys.readouterr().out


def test_log_level_is_configurable(capsys, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    configure_logging()
    logging.getLogger("refina.x").info("chatter")
    logging.getLogger("refina.x").warning("problem")
    out = capsys.readouterr().out
    assert "chatter" not in out
    assert "problem" in out


def test_non_main_rank_defaults_to_warning(capsys, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.setenv("RANK", "1")
    configure_logging()
    logging.getLogger("refina.worker").info("duplicate progress")
    logging.getLogger("refina.worker").warning("worker problem")
    out = capsys.readouterr().out
    assert "duplicate progress" not in out
    assert "worker problem" in out


def test_log_shipper_masks_secrets_and_skips_its_own_warnings(tmp_path):
    server = FakeUploadServer(tmp_path)
    server.start()
    try:
        server.fail_logs = {"status": 500}
        client = PresignedUploader(server.base_url, "tok-logs", "run-1")
        client.start()
        logging.getLogger("refina.x").warning("first")
        client.flush_logs(2.0)
        server.fail_logs = None
        logging.getLogger("refina.y").warning("second tok-logs")
        client.flush_logs(2.0)
        client.close()
        logging.getLogger("refina.z").warning("after close")
    finally:
        server.stop()
    lines = server.log_lines()
    assert len(lines) == 1
    assert "second ***" in lines[0]
    assert all(p["headers"]["Authorization"] == "Bearer tok-logs" for p in server.posts)
    assert not any(type(h).__name__ == "_LogShipper" for h in logging.getLogger("refina").handlers)
