"""teacher.jsonl -> prompt/completion SFT rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refina.errors import DataError
from refina.teacher.filtering import build_sft, to_completion


def teacher_row(index: int, content: str, **extra) -> dict:
    row = {
        "index": index,
        "key": f"k{index}",
        "model": "m",
        "messages": [{"role": "user", "content": f"q{index}"}],
        "content": content,
        "reasoning_content": None,
        "finish_reason": "stop",
        "usage": {},
    }
    row.update(extra)
    return row


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_drops_empty_truncated_short_and_held_out(tmp_path):
    teacher = write(
        tmp_path / "teacher.jsonl",
        [
            teacher_row(0, "正常的回答"),
            teacher_row(1, "   \n"),
            teacher_row(2, "被截断的回答", finish_reason="length"),
            teacher_row(3, "好"),
            teacher_row(4, "留作样例"),
            teacher_row(5, "另一条正常回答"),
        ],
    )
    summary = build_sft(teacher, tmp_path / "sft.jsonl", exclude_keys=frozenset({"k4"}))
    assert (summary.kept, summary.empty, summary.truncated) == (2, 1, 1)
    assert (summary.too_short, summary.held_out) == (1, 1)
    assert [r["prompt"][0]["content"] for r in read(tmp_path / "sft.jsonl")] == ["q0", "q5"]


def test_keep_truncated_keeps_length_rows(tmp_path):
    teacher = write(tmp_path / "t.jsonl", [teacher_row(0, "截断了", finish_reason="length")])
    summary = build_sft(teacher, tmp_path / "sft.jsonl", keep_truncated=True)
    assert summary.kept == 1
    assert summary.truncated == 0


def test_reasoning_is_dropped_by_default_and_kept_on_request():
    row = teacher_row(0, "答", reasoning_content="想")
    assert to_completion(row, keep_reasoning=False) == "答"
    assert to_completion(row, keep_reasoning=True) == "<think>\n想\n</think>\n\n答"
    assert to_completion(teacher_row(0, "答"), keep_reasoning=True) == "答"


def test_rows_are_prompt_completion_in_input_order(tmp_path):
    teacher = write(
        tmp_path / "t.jsonl",
        [teacher_row(2, "回答二"), teacher_row(0, "回答零"), teacher_row(1, "回答一")],
    )
    build_sft(teacher, tmp_path / "sft.jsonl")
    rows = read(tmp_path / "sft.jsonl")
    assert [r["prompt"][0]["content"] for r in rows] == ["q0", "q1", "q2"]
    assert all(set(r) == {"prompt", "completion"} for r in rows)
    assert rows[0]["completion"] == [{"role": "assistant", "content": "回答零"}]


def test_include_keys_limits_rows_to_the_current_prompts(tmp_path):
    teacher = write(
        tmp_path / "t.jsonl", [teacher_row(0, "旧模型回答"), teacher_row(1, "新模型回答")]
    )
    summary = build_sft(teacher, tmp_path / "sft.jsonl", include_keys=frozenset({"k1"}))
    assert summary.kept == 1
    assert read(tmp_path / "sft.jsonl")[0]["completion"][0]["content"] == "新模型回答"


def test_nothing_kept_is_a_data_error(tmp_path):
    teacher = write(tmp_path / "t.jsonl", [teacher_row(0, ""), teacher_row(1, "x")])
    with pytest.raises(DataError, match="no usable teacher answers"):
        build_sft(teacher, tmp_path / "sft.jsonl")
