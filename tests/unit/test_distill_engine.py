"""``--engine distill`` end to end with a fake teacher and a fake SFT stage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from refina import params as P
from refina.cli import main
from refina.engines import registry
from refina.engines.trl_sft import SftResult
from refina.errors import EngineError, ExitCode, OutOfMemoryError, PreflightError

PROMPTS = ["写一首诗", "解释量子纠缠", "翻译 hello", "1+1 等于几", "推荐一本书"]


class FakeSft:
    """Stands in for ``train_sft``: writes an adapter and reports two steps."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        run_dir: Path = kwargs["run_dir"]
        adapter = run_dir / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"\x00" * 8)
        with (run_dir / "metrics.jsonl").open("a") as handle:
            for step in (1, 2):
                row = {"step": step, "loss": 2.0 - 0.25 * step}
                handle.write(json.dumps(row) + "\n")
                if kwargs.get("on_metrics"):
                    kwargs["on_metrics"](row)
        samples = [f"S:{m[-1]['content']}" for m in kwargs.get("sample_prompts") or []]
        return SftResult(
            adapter_dir=adapter,
            merged_dir=None,
            steps=2,
            final_loss=1.5,
            peak_memory_gb=None,
            seconds=0.1,
            samples=samples,
        )


@pytest.fixture
def fake_sft(monkeypatch):
    fake = FakeSft()
    monkeypatch.setattr("refina.engines.distill.train_sft", fake)
    return fake


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("TEACHER_API_KEY", "test-key")
    student = tmp_path / "student"
    student.mkdir()
    (student / "config.json").write_text("{}")
    seed = tmp_path / "seed.jsonl"
    seed.write_text(
        "".join(json.dumps({"instruction": p}, ensure_ascii=False) + "\n" for p in PROMPTS)
    )
    return {"student": student, "seed": seed, "run_dir": tmp_path / "runs" / "p" / "run1"}


def distill(fake_teacher, setup, *extra: str, run_dir: Path | None = None) -> int:
    argv = [
        "--engine",
        "distill",
        "--teacher-base-url",
        fake_teacher.base_url,
        "--teacher-model-id",
        "DeepSeek-V4.1-Flash",
        "--student",
        str(setup["student"]),
        "--input",
        str(setup["seed"]),
        "--output",
        str(run_dir or setup["run_dir"]),
        "--work-dir",
        str(setup["run_dir"].parent.parent.parent / "work"),
        *extra,
    ]
    return main(argv)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_distill_run_produces_the_run_directory(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup) == ExitCode.OK
    run = setup["run_dir"]
    for name in (
        "config.resolved.yaml",
        "teacher.jsonl",
        "sft.jsonl",
        "metrics.jsonl",
        "adapter/adapter_model.safetensors",
        "results.json",
        "train.log",
        "manifest.json",
    ):
        assert (run / name).is_file(), name
    results = read_json(run / "results.json")
    assert results["status"] == "completed"
    assert results["exit_code"] == 0
    assert results["error"] is None
    assert results["teacher"] == {"base_url": fake_teacher.base_url, "model": "DeepSeek-V4.1-Flash"}
    assert results["stages"]["generating"]["generated"] == 5
    assert results["stages"]["filtering"]["kept"] == 5
    assert results["stages"]["training"]["steps"] == 2
    assert results["stages"]["training"]["final_loss"] == 1.5
    assert "adapter" in results["artifacts"]
    for entry in read_json(run / "manifest.json")["files"]:
        data = (run / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]
        assert len(data) == entry["size"]
    for name in ("config.resolved.yaml", "train.log"):
        assert "test-key" not in (run / name).read_text(encoding="utf-8")
    assert "teacher: 5 new" in (run / "train.log").read_text(encoding="utf-8")
    assert len(lines(run / "sft.jsonl")) == 5


def test_stage_events_in_order(fake_teacher, setup, fake_sft, emitted_events):
    assert distill(fake_teacher, setup) == ExitCode.OK
    stages = [e["stage"] for e in emitted_events if e["event"] == "stage"]
    assert stages == ["downloading", "generating", "training"]
    progress = [e for e in emitted_events if e["event"] == "progress"]
    assert {"stage": "generating", "done": 5, "total": 5} in [
        {k: e[k] for k in ("stage", "done", "total")} for e in progress if "done" in e
    ]
    assert [e["step"] for e in progress if e["stage"] == "training"] == [1, 2]
    assert emitted_events[-1]["event"] == "exit"
    assert emitted_events[-1]["exit_code"] == 0


def test_resume_reuses_teacher_answers(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup) == ExitCode.OK
    fake_teacher.requests.clear()
    assert distill(fake_teacher, setup, "--resume") == ExitCode.OK
    assert len(fake_teacher.chats()) == 1  # the probe
    generating = read_json(setup["run_dir"] / "results.json")["stages"]["generating"]
    assert generating["reused"] == 5
    assert generating["requests"] == 0
    assert fake_sft.calls[-1]["resume"] is True


def test_resume_with_new_model_regenerates(fake_teacher, setup, fake_sft):
    models = [{"id": "DeepSeek-V4.1-Flash"}, {"id": "GLM-5.3-Flash"}]
    fake_teacher.script("/models", [{"status": 200, "json": {"data": models}}])
    assert distill(fake_teacher, setup) == ExitCode.OK
    code = distill(fake_teacher, setup, "--resume", "--teacher-model-id", "GLM-5.3-Flash")
    assert code == ExitCode.OK
    generating = read_json(setup["run_dir"] / "results.json")["stages"]["generating"]
    assert generating["requests"] == 5
    assert len(lines(setup["run_dir"] / "teacher.jsonl")) == 10
    assert len(lines(setup["run_dir"] / "sft.jsonl")) == 5


def test_existing_run_dir_without_resume_is_usage_error(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup) == ExitCode.OK
    assert distill(fake_teacher, setup) == ExitCode.USAGE


def test_missing_api_key_is_usage_error_before_download(fake_teacher, setup, monkeypatch):
    monkeypatch.delenv("TEACHER_API_KEY")
    setup["seed"] = setup["seed"].with_name("absent.jsonl")
    assert distill(fake_teacher, setup) == ExitCode.USAGE
    assert fake_teacher.requests == []


def test_bad_key_exits_3_before_student_download(fake_teacher, setup, monkeypatch):
    def no_download(*args, **kwargs):
        pytest.fail("the student must not be resolved after a failed teacher probe")

    monkeypatch.setattr("refina.models.resolve_model", no_download)
    fake_teacher.script("/models", [{"status": 401, "json": {"detail": "invalid key"}}])
    setup["student"] = "hf://nobody/none"
    assert distill(fake_teacher, setup) == ExitCode.CONFIG_INVALID


def test_failure_writes_failed_results_and_log(fake_teacher, setup, monkeypatch):
    monkeypatch.setattr(
        "refina.engines.distill.train_sft", FakeSft(OutOfMemoryError("hip out of memory"))
    )
    assert distill(fake_teacher, setup) == ExitCode.OOM
    results = read_json(setup["run_dir"] / "results.json")
    assert results["status"] == "failed"
    assert results["exit_code"] == 9
    assert results["error"]["code"] == "Oom"
    assert (setup["run_dir"] / "train.log").is_file()
    assert (setup["run_dir"] / "manifest.json").is_file()


def test_engine_error_marks_results_failed(fake_teacher, setup, monkeypatch):
    monkeypatch.setattr("refina.engines.distill.train_sft", FakeSft(EngineError("boom")))
    assert distill(fake_teacher, setup) == ExitCode.ENGINE_FAILED
    assert read_json(setup["run_dir"] / "results.json")["error"]["message"] == "boom"


def test_samples_hold_out_prompts(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup, "--samples", "2") == ExitCode.OK
    run = setup["run_dir"]
    assert len(lines(run / "sft.jsonl")) == 3
    samples = lines(run / "samples.jsonl")
    assert len(samples) == 2
    assert all(set(s) == {"prompt", "teacher", "student"} for s in samples)
    assert samples[0]["teacher"] == f"A:{PROMPTS[3]}"
    assert samples[0]["student"] == f"S:{PROMPTS[3]}"
    assert read_json(run / "results.json")["stages"]["filtering"]["held_out"] == 2
    assert fake_sft.calls[-1]["sample_thinking"] is False


def test_keep_reasoning_samples_with_thinking(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup, "--samples", "1", "--keep-reasoning") == ExitCode.OK
    assert fake_sft.calls[-1]["sample_thinking"] is True


def test_system_prompt_is_prepended(fake_teacher, setup, fake_sft):
    assert distill(fake_teacher, setup, "--system-prompt", "你是助手") == ExitCode.OK
    generated = [c for c in fake_teacher.chats() if c["json"].get("max_tokens") != 1]
    assert generated
    for chat in generated:
        assert chat["json"]["messages"][0] == {"role": "system", "content": "你是助手"}


def test_teacher_params_reach_the_api(fake_teacher, setup, fake_sft):
    code = distill(fake_teacher, setup, "--temperature", "0.2", "--max-tokens", "77")
    assert code == ExitCode.OK
    body = fake_teacher.chats()[-1]["json"]
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 77


def test_name_with_dot_keeps_run_dir(fake_teacher, setup, fake_sft):
    run_dir = setup["run_dir"].with_name("v1.5")
    assert distill(fake_teacher, setup, run_dir=run_dir) == ExitCode.OK
    assert (run_dir / "results.json").is_file()
    assert (run_dir / "teacher.jsonl").is_file()
    assert not (run_dir.parent / "results.json").exists()


def test_student_fit_check(tmp_path):
    from refina.preflight import check_student_fits, estimate_training_bytes

    gib = 1 << 30
    small = tmp_path / "small"
    small.mkdir()
    with (small / "model.safetensors").open("wb") as handle:
        handle.truncate(3_400_000_000)
    check_student_fits(small, lora=True, device_bytes=48 * gib)

    big = tmp_path / "big"
    big.mkdir()
    with (big / "model.safetensors").open("wb") as handle:
        handle.truncate(16_000_000_000)
    with pytest.raises(PreflightError, match="LoRA"):
        check_student_fits(big, lora=False, device_bytes=48 * gib)
    check_student_fits(big, lora=False, device_bytes=None)
    assert estimate_training_bytes(gib, lora=True) == int(gib * 1.25) + 4 * gib


def test_distill_params():
    accepted = {p.dest for p in P.params_for("distill")}
    assert {
        "teacher_model_id",
        "input",
        "student",
        "project",
        "name",
        "merge",
        "samples",
        "keep_truncated",
        "keep_reasoning",
        "upload",
        "report_url",
        "report_token",
    } <= accepted
    assert "teacher" not in accepted
    assert "job_type" not in accepted
    assert not P.get("teacher_base_url").is_required_for("distill")
    assert P.get("student").is_required_for("distill")


def test_distill_spec():
    spec = registry.spec("distill")
    assert spec.env == "trl"
    assert spec.doctor is None
    assert spec.plugin == "core"
    assert spec.dataset_purpose == "seed"
