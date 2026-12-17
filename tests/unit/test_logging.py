from __future__ import annotations

import logging
import time

import pytest

from refina.cli import configure_logging
from refina.upload.presigned import LOG_BATCH_LINES, PresignedUploader, _LogShipper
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


def test_full_log_batches_still_wait_out_the_interval(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("refina.upload.presigned.LOG_INTERVAL", 0.3)
    sent: list[float] = []

    def post(body):
        sent.append(time.monotonic())

    shipper = _LogShipper(post)
    try:
        record = logging.LogRecord("refina.x", logging.INFO, __file__, 1, "line", None, None)
        for _ in range(5 * LOG_BATCH_LINES):
            shipper.emit(record)
        time.sleep(1.0)
    finally:
        shipper.close()
    assert 2 <= len(sent) <= 5
    assert all(sent[i + 1] - sent[i] >= 0.29 for i in range(len(sent) - 1))
