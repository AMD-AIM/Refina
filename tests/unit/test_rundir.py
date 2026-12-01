"""Run directory helpers: resolved config, manifest, results and train.log."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import yaml

from refina import redact, rundir


def test_runs_root_precedence(tmp_path, monkeypatch):
    assert rundir.default_runs_root({"REFINA_RUNS_DIR": "/r"}) == Path("/r")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert rundir.default_runs_root({}, workspace=workspace) == workspace / "runs"
    monkeypatch.chdir(tmp_path)
    assert rundir.default_runs_root({}, workspace=tmp_path / "absent") == tmp_path / "runs"


def test_scrub_secrets_masks_nested_keys():
    scrubbed = rundir.scrub_secrets(
        {"teacher_api_key": "rc-1", "report_token": "t", "upload": {"Token": "x"}, "lr": 1}
    )
    assert scrubbed == {
        "teacher_api_key": "***",
        "report_token": "***",
        "upload": {"Token": "***"},
        "lr": 1,
    }


def test_scrub_secrets_keeps_empty_values():
    assert rundir.scrub_secrets({"report_token": None, "items": [{"api_key": "k"}]}) == {
        "report_token": None,
        "items": [{"api_key": "***"}],
    }


def test_resolved_config_has_no_secret_values(tmp_path):
    path = rundir.write_resolved_config(
        tmp_path, {"teacher_api_key": "rc-1", "student": "/s"}, {"teacher": {"model": "m"}}
    )
    text = path.read_text(encoding="utf-8")
    assert "rc-1" not in text
    assert yaml.safe_load(text) == {
        "params": {"teacher_api_key": "***", "student": "/s"},
        "config": {"teacher": {"model": "m"}},
    }


def test_manifest_sha256_matches_files_and_skips_itself(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"alpha")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "w.bin").write_bytes(b"\x00\x01")
    (tmp_path / "manifest.json").write_text("{}")
    entries = rundir.write_manifest(tmp_path)
    assert [e["path"] for e in entries] == ["a.txt", "adapter/w.bin"]
    assert entries[0] == {
        "path": "a.txt",
        "size": 5,
        "sha256": hashlib.sha256(b"alpha").hexdigest(),
    }
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert [e["path"] for e in on_disk["files"]] == ["a.txt", "adapter/w.bin"]


def test_manifest_leaves_out_checkpoints(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"alpha")
    (tmp_path / "checkpoints" / "checkpoint-1").mkdir(parents=True)
    (tmp_path / "checkpoints" / "checkpoint-1" / "w.bin").write_bytes(b"w")
    assert [e["path"] for e in rundir.write_manifest(tmp_path)] == ["a.txt"]


def test_file_entries_only_expands_directories(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"alpha")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "w.bin").write_bytes(b"w")
    entries = rundir.file_entries(tmp_path, only=["adapter", "missing.txt"])
    assert [e["path"] for e in entries] == ["adapter/w.bin"]


def test_results_are_written_atomically_as_json(tmp_path):
    path = rundir.write_results(tmp_path, {"status": "completed"})
    assert json.loads(path.read_text()) == {"status": "completed"}


def test_train_log_masks_registered_secrets(tmp_path):
    redact.register("rc-secret-123")
    handler = rundir.attach_log(tmp_path)
    try:
        logging.getLogger("refina").setLevel(logging.INFO)
        logging.getLogger("refina.x").info("calling teacher with rc-secret-123")
    finally:
        logging.getLogger("refina").removeHandler(handler)
        handler.close()
    text = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert "calling teacher with ***" in text
    assert "rc-secret-123" not in text
