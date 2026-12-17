"""Docs that users copy from must match the CLI."""

from __future__ import annotations

from pathlib import Path

from refina import params as P

ROOT = Path(__file__).resolve().parents[2]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_readme_first_screen_is_the_distill_quick_start():
    first_screen = "\n".join(read("README.md").splitlines()[:40])
    assert (
        'uv pip install "refina[distill] @ git+https://github.com/AMD-AIM/Refina"' in first_screen
    )
    assert "refina distill" in first_screen
    assert "TEACHER_API_KEY" in first_screen
    assert "REFINA_REPORT_URL" in first_screen
    assert "hf://datasets/" not in first_screen


def test_every_distill_flag_is_documented():
    doc = read("docs/cli-parameters.md")
    missing = [p.flag for p in P.params_for("distill") if p.flag not in doc]
    assert missing == []


def test_parameter_count_is_current():
    catalogs = {"list_models", "list_datasets", "list_engines"}
    count = len([p for p in P.PARAMS if p.dest not in catalogs])
    assert f"提供 {count} 个一级参数" in read("docs/cli-parameters.md")


def test_exit_code_10_is_documented():
    readme = read("README.md")
    assert "UploadFailed" in readme
    assert "TeacherAuthFailed" in readme


def test_upload_contract_lists_endpoints():
    doc = read("docs/upload-contract.md")
    for endpoint in (
        "/runs/{run_id}/status",
        "/runs/{run_id}/uploads",
        "/runs/{run_id}/uploads/complete",
        "/runs/{run_id}/logs",
    ):
        assert endpoint in doc
    assert "412" in doc


def test_upload_contract_names_the_progress_fields():
    doc = read("docs/upload-contract.md")
    for field in ('"rows"', '"generate_failed"', '"bytes_done"', '"bytes_total"', '"seq"'):
        assert field in doc
