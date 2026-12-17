"""Result upload: the presigned contract against a local fake service."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from pathlib import Path

import pytest

from refina.engines.trl_sft import SftResult
from refina.errors import EngineError, ExitCode, UploadError, UsageError
from refina.signals import Cancellation
from refina.upload import CANCEL_FILES, NoneUploader, make_uploader
from refina.upload.presigned import PresignedUploader
from tests.fake_upload import FakeUploadServer
from tests.unit.test_distill_engine import distill, read_json, setup  # noqa: F401

TOKEN = "tok-test"


@pytest.fixture
def server(tmp_path):
    fake = FakeUploadServer(tmp_path / "uploaded")
    fake.start()
    yield fake
    fake.stop()


@pytest.fixture
def report_env(server, monkeypatch):
    monkeypatch.setenv("REFINA_REPORT_URL", server.base_url)
    monkeypatch.setenv("REFINA_REPORT_TOKEN", TOKEN)
    monkeypatch.setattr("refina.upload.presigned._default_sleep", lambda s: None)
    return server


class ScriptedSft:
    def __init__(self, *, steps=2, error=None, checkpoints=(), wait_for_cancel=False):
        self.steps = steps
        self.error = error
        self.checkpoints = checkpoints
        self.wait_for_cancel = wait_for_cancel

    def __call__(self, **kwargs):
        run_dir: Path = kwargs["run_dir"]
        if self.wait_for_cancel:
            assert kwargs["cancellation"].wait(10)
        if self.error is not None:
            raise self.error
        adapter = run_dir / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"\x01" * 8)
        for step in range(1, self.steps + 1):
            kwargs["on_metrics"]({"step": step, "loss": 1.0})
            if step in self.checkpoints:
                checkpoint = run_dir / "checkpoints" / f"checkpoint-{step}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                (checkpoint / "adapter_model.safetensors").write_bytes(b"\x02" * 4)
                kwargs["on_checkpoint"](checkpoint)
        return SftResult(
            adapter_dir=adapter,
            merged_dir=None,
            steps=self.steps,
            final_loss=1.0,
            peak_memory_gb=None,
            seconds=0.1,
            samples=[],
        )


def use_sft(monkeypatch, fake: ScriptedSft) -> ScriptedSft:
    monkeypatch.setattr("refina.engines.distill.train_sft", fake)
    return fake


def uploader(server, **kwargs) -> tuple[PresignedUploader, list[float]]:
    sleeps: list[float] = []
    return PresignedUploader(server.base_url, TOKEN, "run-1", sleep=sleeps.append, **kwargs), sleeps


def small_run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    (run / "results.json").write_text("{}")
    (run / "train.log").write_text("log\n")
    return run


def test_none_backend_is_default_without_report_url():
    assert isinstance(make_uploader(None, None, None, "r"), NoneUploader)
    assert isinstance(make_uploader("none", "http://x", "t", "r"), NoneUploader)


def test_presigned_is_default_with_report_url():
    assert isinstance(make_uploader(None, "http://x", "t", "r"), PresignedUploader)


def test_presigned_requires_url_and_token():
    with pytest.raises(UsageError):
        make_uploader("presigned", None, "t", "r")
    with pytest.raises(UsageError):
        make_uploader("presigned", "http://x", None, "r")
    with pytest.raises(UsageError):
        make_uploader("s3", "http://x", "t", "r")


def test_full_contract_happy_path(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft())
    assert distill(fake_teacher, setup) == ExitCode.OK
    server = report_env
    states = server.states()
    assert states[0] == "running"
    assert states[-1] == "completed"
    assert set(states) == {"running", "completed"}
    run = setup["run_dir"]
    manifest = read_json(run / "manifest.json")["files"]
    stored = server.stored()
    assert set(stored) == {e["path"] for e in manifest} | {"manifest.json"}
    for entry in manifest:
        assert stored[entry["path"]] == entry["sha256"]
    assert (
        stored["manifest.json"] == hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()
    )
    assert len(server.completes) == 1
    assert set(server.completes[0]["json"]["files"]) == set(stored)
    assert all(p["headers"]["Authorization"] == f"Bearer {TOKEN}" for p in server.posts)
    assert all("Authorization" not in p["headers"] for p in server.puts)
    assert server.statuses[-1]["json"]["results"]["status"] == "completed"
    assert not any(p.startswith("checkpoints/") for p in stored)


def test_412_resigns_once_and_succeeds(server, tmp_path, caplog):
    run = small_run_dir(tmp_path)
    server.fail_put_once = {"adapter/adapter_model.safetensors"}
    client, _ = uploader(server)
    with caplog.at_level(logging.INFO, logger="refina"):
        client.upload(run)
    assert server.signed_paths().count("adapter/adapter_model.safetensors") == 2
    assert (
        server.stored()["adapter/adapter_model.safetensors"]
        == hashlib.sha256(b"weights").hexdigest()
    )
    assert "412" in caplog.text
    assert "X-Amz-Signature" not in caplog.text
    assert TOKEN not in caplog.text


def test_expired_403_also_resigns(server, tmp_path):
    run = small_run_dir(tmp_path)
    server.expire_once = {"train.log"}
    client, _ = uploader(server)
    client.upload(run)
    assert server.signed_paths().count("train.log") == 2
    assert "train.log" in server.stored()


def test_resign_limit(server, tmp_path):
    run = small_run_dir(tmp_path)
    server.fail_put_always = {"train.log"}
    client, _ = uploader(server)
    with pytest.raises(UploadError) as info:
        client.upload(run)
    assert info.value.exit_code == 10
    assert len([p for p in server.puts if p["path"] == "train.log"]) == 4
    assert "X-Amz-Signature" not in str(info.value)


def test_api_calls_retry_429_and_5xx(server):
    server.status_responses = [{"status": 429, "headers": {"Retry-After": "3"}}, {"status": 503}]
    client, sleeps = uploader(server)
    client.status("running", {"stage": "training"}, required=True)
    assert sleeps == [3.0, 1.0]
    assert server.states() == ["running"]


def test_status_gives_up_quietly_unless_required(server, caplog):
    server.fail_status = 503
    client, sleeps = uploader(server, max_attempts=3)
    with caplog.at_level(logging.WARNING, logger="refina"):
        client.status("running", {})
    assert sleeps == [1.0, 2.0]
    assert "status" in caplog.text
    with pytest.raises(UploadError):
        client.status("completed", {}, required=True)


def test_running_status_failure_does_not_fail_the_run(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
):
    use_sft(monkeypatch, ScriptedSft())
    report_env.fail_status = 503
    report_env.fail_status_states = {"running"}
    assert distill(fake_teacher, setup) == ExitCode.OK
    assert report_env.states() == ["completed"]


def test_completed_status_failure_exits_10(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft())
    report_env.fail_status = 503
    report_env.fail_status_states = {"completed"}
    assert distill(fake_teacher, setup) == ExitCode.UPLOAD_FAILED
    results = read_json(setup["run_dir"] / "results.json")
    assert results["upload"]["status"] == "failed"
    assert results["status"] == "completed"
    assert results["exit_code"] == 10
    assert report_env.completes == []


def test_budget_limits_best_effort_upload(server, tmp_path):
    run = small_run_dir(tmp_path)
    server.delay = 2
    client, _ = uploader(server)
    started = time.monotonic()
    with pytest.raises(UploadError):
        client.upload(run, ["results.json"], budget=0.5)
    assert time.monotonic() - started < 1.5


def test_failed_run_uploads_log_and_results(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft(error=EngineError("boom")))
    assert distill(fake_teacher, setup) == ExitCode.ENGINE_FAILED
    stored = report_env.stored()
    assert {"train.log", "results.json", "config.resolved.yaml", "manifest.json"} <= set(stored)
    assert "teacher.jsonl" not in stored
    assert report_env.states()[-1] == "failed"
    assert report_env.statuses[-1]["json"]["results"]["error"]["message"] == "boom"


@pytest.mark.parametrize("logs_delay", [0.0, 10.0])
def test_sigterm_reports_cancelled_within_budget(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
    logs_delay,
):
    monkeypatch.setattr("refina.upload.presigned.LOG_INTERVAL", 0.05)
    report_env.logs_delay = logs_delay
    use_sft(monkeypatch, ScriptedSft(wait_for_cancel=True))
    cancellation = Cancellation()
    monkeypatch.setattr("refina.cli.install_handlers", lambda *a, **k: cancellation)

    requested: dict[str, float] = {}

    def deliver():
        while (
            "training" not in [s["json"].get("stage") for s in report_env.statuses]
            and not (setup["run_dir"] / "sft.jsonl").exists()
        ):
            time.sleep(0.05)
        time.sleep(0.2)
        requested["at"] = time.monotonic()
        cancellation.request(15)

    threading.Thread(target=deliver, daemon=True).start()
    seen: dict[str, float] = {}

    def watch():
        while "cancelled" not in report_env.states():
            time.sleep(0.02)
        seen["at"] = time.monotonic()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    assert distill(fake_teacher, setup) == ExitCode.CANCELLED
    watcher.join(5)
    assert seen["at"] - requested["at"] < 4.0
    stored = report_env.stored()
    assert set(CANCEL_FILES) <= set(stored)
    assert not any(p.startswith("adapter/") for p in stored)
    cancelled = [s for s in report_env.statuses if s["json"]["state"] == "cancelled"]
    assert cancelled[0]["json"]["results"]["status"] == "cancelled"
    assert read_json(setup["run_dir"] / "results.json")["status"] == "cancelled"


def test_sigterm_during_weight_upload(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft())
    cancellation = Cancellation()
    monkeypatch.setattr("refina.cli.install_handlers", lambda *a, **k: cancellation)
    report_env.on_put = lambda path: cancellation.request(15)
    assert distill(fake_teacher, setup) == ExitCode.CANCELLED
    first_sign = next(call for call in report_env.signs if len(call["files"]) > len(CANCEL_FILES))
    weights = [e["path"] for e in first_sign["files"] if e["path"].startswith("adapter/")]
    assert weights
    put_paths = [p["path"] for p in report_env.puts]
    assert len(set(weights) & set(put_paths)) <= 1
    assert "completed" not in report_env.states()
    assert report_env.states()[-1] == "cancelled"
    assert report_env.completes == []
    assert read_json(setup["run_dir"] / "results.json")["status"] == "cancelled"


def test_cancel_reporter_finishes_within_budget(server, tmp_path):
    from refina.upload.presigned import start_cancel_reporter

    run = small_run_dir(tmp_path)
    cancellation = Cancellation()
    client, _ = uploader(server)
    reporter = start_cancel_reporter(
        cancellation, client, run, lambda: {"status": "cancelled"}, budget=4.0
    )
    started = time.monotonic()
    cancellation.request(15)
    reporter.join(5)
    assert not reporter.is_alive()
    assert time.monotonic() - started < 4.0
    assert server.states() == ["cancelled"]
    assert set(server.stored()) == set(CANCEL_FILES)
    assert json.loads((run / "results.json").read_text())["status"] == "cancelled"


def test_metrics_status_every_n_steps(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft(steps=25))
    assert distill(fake_teacher, setup) == ExitCode.OK
    steps = [p["step"] for p in report_env.progress("training")]
    assert steps == [10, 20]
    training = [s for s in report_env.statuses if s["json"].get("stage") == "training"]
    assert training[0]["json"]["metrics"]["step"] == 10


def test_checkpoint_every_uploads_checkpoint_dirs(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft(checkpoints=(1,)))
    code = distill(fake_teacher, setup, "--set", "upload.checkpoint_every=1")
    assert code == ExitCode.OK
    assert "checkpoints/checkpoint-1/adapter_model.safetensors" in report_env.stored()


def test_checkpoints_are_not_uploaded_by_default(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, ScriptedSft(checkpoints=(1,)))
    assert distill(fake_teacher, setup) == ExitCode.OK
    assert not any(p.startswith("checkpoints/") for p in report_env.stored())


def test_bad_upload_settings_fail_before_download(fake_teacher, setup, monkeypatch):  # noqa: F811
    monkeypatch.setenv("REFINA_UPLOAD", "presigned")
    assert distill(fake_teacher, setup) == ExitCode.USAGE
    assert fake_teacher.requests == []


# -- stage progress and logs ---------------------------------------------------


class LoggingSft(ScriptedSft):
    """Logs a secret, a signed URL, an over-long line and enough lines for several batches."""

    def __call__(self, **kwargs):
        log = logging.getLogger("refina.engines.trl_sft")
        log.info("teacher key test-key")
        log.info("fetched %s", "https://bucket.example/a?X-Amz-Signature=abc&X-Amz-Credential=c")
        log.info("long %s", "x" * 3000)
        for i in range(450):
            log.info("sft line %d %s", i, "y" * 300)
        return super().__call__(**kwargs)


def seed_rows(setup, count: int) -> None:  # noqa: F811
    rows = [json.dumps({"instruction": f"题目 {i}"}, ensure_ascii=False) for i in range(count)]
    setup["seed"].write_text("".join(row + "\n" for row in rows), encoding="utf-8")


def test_downloading_is_reported_first_with_rows_entering_generation(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
):
    use_sft(monkeypatch, ScriptedSft(steps=10))
    seed_rows(setup, 40)
    assert distill(fake_teacher, setup, "--dataset-max-samples", "30") == ExitCode.OK
    assert report_env.progress("downloading") == [{"rows": 30}]
    assert report_env.progress("generating")[-1]["total"] == 30
    stages = [s["json"]["stage"] for s in report_env.statuses]
    order = [stage for i, stage in enumerate(stages) if i == 0 or stages[i - 1] != stage]
    assert order == ["downloading", "generating", "training", "uploading"]


def test_hub_student_adds_a_second_downloading_status_with_its_source(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    fake_registry,
    monkeypatch,
):
    from tests.fake_registry import COMMIT, model_manifest

    use_sft(monkeypatch, ScriptedSft(steps=10))
    seed_rows(setup, 40)
    manifest, blobs = model_manifest({"config.json": b"{}"}, "Qwen/Qwen2.5-0.5B-Instruct")
    digest = fake_registry.add(f"Qwen--Qwen2.5-0.5B-Instruct--{COMMIT[:12]}", manifest, blobs)
    setup["student"] = "hf://Qwen/Qwen2.5-0.5B-Instruct"
    assert (
        distill(fake_teacher, setup, "--dataset-max-samples", "30", "--model-revision", COMMIT)
        == ExitCode.OK
    )
    first, second = report_env.progress("downloading")
    assert first == {"rows": 30}
    assert second["rows"] == 30
    assert second["model_source"] == "harbor"
    assert second["model_digest"] == digest
    assert second["model_tag"] == f"Qwen--Qwen2.5-0.5B-Instruct--{COMMIT[:12]}"
    assert isinstance(second["model_seconds"], float)


def test_generating_progress_is_rate_limited_and_ends_at_total(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
):
    use_sft(monkeypatch, ScriptedSft())
    monkeypatch.setattr("refina.upload.presigned.PROGRESS_INTERVAL", 0.2)
    fake_teacher.delay = 0.01
    seed_rows(setup, 200)
    assert distill(fake_teacher, setup) == ExitCode.OK
    seconds = read_json(setup["run_dir"] / "results.json")["stages"]["generating"]["seconds"]
    sent = report_env.progress("generating")
    assert 2 <= len(sent) <= math.ceil(seconds / 0.2) + 2
    dones = [p["done"] for p in sent]
    assert dones == sorted(dones)
    assert sent[-1] == {"done": 200, "total": 200, "generate_failed": 0}


def test_stuck_service_does_not_slow_generation(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
):
    use_sft(monkeypatch, ScriptedSft())
    monkeypatch.setattr("refina.upload.presigned.PROGRESS_INTERVAL", 0.0)
    seed_rows(setup, 200)
    report_env.delay = 0.5
    assert distill(fake_teacher, setup) == ExitCode.OK
    generating = read_json(setup["run_dir"] / "results.json")["stages"]["generating"]
    assert generating["seconds"] < 3
    sent = report_env.progress("generating")
    assert len(sent) < 50
    assert sent[-1]["done"] == 200


def test_upload_reports_each_file(server, tmp_path):
    run = small_run_dir(tmp_path)
    client, _ = uploader(server)
    seen: list[dict] = []
    client.upload(run, on_file=seen.append)
    sizes = [len(b"weights"), len(b"{}"), len(b"log\n")]
    assert [p["done"] for p in seen] == [1, 2, 3]
    assert {p["total"] for p in seen} == {3}
    assert {p["bytes_total"] for p in seen} == {sum(sizes)}
    assert [p["bytes_done"] for p in seen] == [sizes[0], sizes[0] + sizes[1], sum(sizes)]


def test_uploading_progress_ends_with_every_file_and_byte(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
):
    use_sft(monkeypatch, ScriptedSft())
    monkeypatch.setattr("refina.upload.presigned.PROGRESS_INTERVAL", 0.0)
    assert distill(fake_teacher, setup) == ExitCode.OK
    run = setup["run_dir"]
    files = read_json(run / "manifest.json")["files"]
    total = len(files) + 1
    total_bytes = sum(e["size"] for e in files) + (run / "manifest.json").stat().st_size
    sent = report_env.progress("uploading")
    dones = [p["done"] for p in sent]
    assert dones == sorted(set(dones))
    assert sent[-1] == {
        "done": total,
        "total": total,
        "bytes_done": total_bytes,
        "bytes_total": total_bytes,
    }
    states = [(s["json"]["state"], s["json"].get("progress")) for s in report_env.statuses]
    assert states.index(("running", sent[-1])) < states.index(("completed", None))


def test_logs_are_batched_and_scrubbed(fake_teacher, setup, report_env, monkeypatch):  # noqa: F811
    use_sft(monkeypatch, LoggingSft())
    monkeypatch.setattr("refina.upload.presigned.LOG_INTERVAL", 0.05)
    started = int(time.time())
    assert distill(fake_teacher, setup) == ExitCode.OK
    batches = [b["json"] for b in report_env.logs]
    assert len(batches) >= 3
    for batch in batches:
        assert set(batch) == {"seq", "lines"}
        assert isinstance(batch["seq"], int) and batch["seq"] >= 1
        assert 1 <= len(batch["lines"]) <= 200
        assert sum(len(line.encode()) for line in batch["lines"]) <= 64 * 1024
        assert all(isinstance(line, str) and len(line) <= 2000 for line in batch["lines"])
    seqs = [b["seq"] for b in batches]
    assert seqs == sorted(set(seqs))
    assert seqs[0] >= started
    text = "\n".join(report_env.log_lines())
    assert "teacher: 5 new" in text
    assert "sft line 449" in text
    for secret in ("test-key", TOKEN, "X-Amz-Signature", *report_env.signed_urls):
        assert secret not in text
    completed = next(
        i for i, p in enumerate(report_env.posts) if p["json"].get("state") == "completed"
    )
    before = [p["json"]["lines"] for p in report_env.posts[:completed] if p["action"] == "logs"]
    assert any("sft line 449" in line for lines in before for line in lines)


@pytest.mark.parametrize(
    "reply", [{"status": 500}, {"status": 429, "headers": {"Retry-After": "30"}}]
)
def test_log_delivery_failures_leave_the_run_alone(
    fake_teacher,
    setup,  # noqa: F811
    report_env,
    monkeypatch,
    reply,
):
    use_sft(monkeypatch, LoggingSft())
    monkeypatch.setattr("refina.upload.presigned.LOG_INTERVAL", 0.05)
    report_env.fail_logs = reply
    started = time.monotonic()
    assert distill(fake_teacher, setup) == ExitCode.OK
    assert time.monotonic() - started < 15
    assert report_env.states()[-1] == "completed"
    attempts = [p["json"]["seq"] for p in report_env.posts if p["action"] == "logs"]
    assert attempts and len(attempts) == len(set(attempts))
    assert (setup["run_dir"] / "train.log").read_text(encoding="utf-8").count("log batch") <= 1
