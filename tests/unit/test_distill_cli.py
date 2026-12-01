"""``refina distill ...`` shorthand rewritten to ``--engine distill ...``."""

from __future__ import annotations

import json
import re

import pytest

from refina.cli import main
from refina.distill_cli import distill_argv, hub_model_uri, resolve_run_id
from refina.errors import ExitCode, UsageError

ENV = {"REFINA_RUNS_DIR": "/r", "INSTANCE_ID": "inst-7"}


def test_short_flags_map_to_engine_flags():
    argv = [
        "--teacher",
        "GLM-5.3-Flash",
        "--student",
        "Qwen/Qwen3-0.6B",
        "--data",
        "seed.jsonl",
        "--epochs",
        "3",
        "--project",
        "my-team/qwen-mini",
        "--name",
        "run1",
    ]
    assert distill_argv(argv, ENV) == [
        "--engine",
        "distill",
        "--teacher-model-id",
        "GLM-5.3-Flash",
        "--student",
        "hf://Qwen/Qwen3-0.6B",
        "--input",
        "seed.jsonl",
        "--num-train-epochs",
        "3",
        "--project",
        "my-team/qwen-mini",
        "--name",
        "run1",
        "--run-id",
        "inst-7",
        "--output",
        "/r/my-team/qwen-mini/run1",
    ]


@pytest.mark.parametrize(
    ("explicit", "env", "expected"),
    [
        ("cli", {"REFINA_RUN_ID": "a", "INSTANCE_ID": "b", "RUN_ID": "c"}, "cli"),
        (None, {"REFINA_RUN_ID": "a", "INSTANCE_ID": "b", "RUN_ID": "c"}, "a"),
        (None, {"INSTANCE_ID": "b", "RUN_ID": "c"}, "b"),
        (None, {"RUN_ID": "c"}, "c"),
    ],
)
def test_run_id_precedence(explicit, env, expected):
    assert resolve_run_id(explicit, env) == expected


def test_run_id_is_generated_without_any_source():
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", resolve_run_id(None, {}))


def test_name_defaults_to_run_id_and_project_to_refina():
    argv = distill_argv(["--student", "/m", "--data", "s.jsonl"], ENV)
    assert argv[argv.index("--output") + 1] == "/r/refina/inst-7"
    assert "--project" not in argv


def test_resume_requires_name():
    with pytest.raises(UsageError, match="--resume needs --name"):
        distill_argv(["--student", "/m", "--resume"], ENV)
    assert "--resume" in distill_argv(["--student", "/m", "--resume", "--name", "n"], ENV)
    assert "--resume" in distill_argv(["--resume", "--output", "/o"], ENV)


def test_student_uri_rewriting(tmp_path, monkeypatch):
    local = tmp_path / "Qwen" / "Qwen3-0.6B"
    local.mkdir(parents=True)
    assert hub_model_uri(str(local)) == str(local)
    monkeypatch.chdir(tmp_path)
    assert hub_model_uri("Qwen/Qwen3-0.6B") == "Qwen/Qwen3-0.6B"
    monkeypatch.chdir(tmp_path / "Qwen")
    assert hub_model_uri("ms://Qwen/Qwen3-0.6B") == "ms://Qwen/Qwen3-0.6B"
    assert hub_model_uri("hf://a/b") == "hf://a/b"
    assert hub_model_uri("Qwen/Qwen3-0.6B") == "hf://Qwen/Qwen3-0.6B"
    assert hub_model_uri("./missing") == "./missing"


def test_unknown_flags_pass_through():
    extra = ["--learning-rate", "2e-4", "--set", "sft.max_length=4096"]
    argv = distill_argv(["--student", "/m", *extra], ENV)
    assert argv[-4:] == extra


def test_explicit_output_wins():
    argv = distill_argv(["--student", "/m", "--name", "n", "--output", "/elsewhere"], ENV)
    assert argv[argv.index("--output") + 1] == "/elsewhere"
    assert argv.count("--output") == 1


def test_main_distill_without_key_is_usage_error(tmp_path):
    seed = tmp_path / "seed.jsonl"
    seed.write_text(json.dumps({"instruction": "hi"}) + "\n")
    code = main(
        [
            "distill",
            "--teacher",
            "m",
            "--student",
            str(tmp_path),
            "--data",
            str(seed),
            "--name",
            "n",
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    assert code == ExitCode.USAGE


def test_main_distill_resume_without_name_is_usage_error(tmp_path):
    assert main(["distill", "--student", str(tmp_path), "--resume"]) == ExitCode.USAGE


def test_distill_help_lists_short_flags(capsys):
    with pytest.raises(SystemExit) as info:
        main(["distill", "--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--teacher", "--student", "--data", "--epochs", "--project", "--name"):
        assert flag in out
    assert "refina --engine distill --help" in out
