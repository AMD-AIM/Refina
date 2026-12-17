"""Resumable teacher generation against the local fake teacher."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from refina.errors import CancelledError, EngineError, TeacherAuthError, TeacherRateLimitedError
from refina.signals import Cancellation
from refina.teacher.client import RetryPolicy, TeacherClient
from refina.teacher.generate import (
    FAILED_FILE,
    TEACHER_FILE,
    generate,
    load_done,
    request_key,
)
from tests.fake_teacher import echo_answer

MODEL = "DeepSeek-V4.1-Flash"


def prompts(n: int) -> list[list[dict[str, str]]]:
    return [[{"role": "user", "content": f"p{i}"}] for i in range(n)]


def client_for(teacher) -> TeacherClient:
    return TeacherClient(teacher.base_url, "test-key", MODEL, policy=RetryPolicy(max_attempts=1))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fail_on(*contents: str, status: int = 400):
    def respond(body):
        if body["messages"][-1]["content"] in contents:
            return {"status": status, "json": {"error": {"message": "bad prompt"}}}
        return echo_answer(body)

    return respond


def test_request_key_is_stable_and_model_specific():
    messages = [{"role": "user", "content": "你好"}]
    assert request_key(MODEL, messages) == request_key(MODEL, [dict(messages[0])])
    assert request_key(MODEL, messages) != request_key("GLM-5.3-Flash", messages)
    assert request_key(MODEL, messages) != request_key(MODEL, [{"role": "user", "content": "x"}])


def test_each_answer_is_appended_with_usage(fake_teacher, tmp_path):
    summary = generate(prompts(3), client_for(fake_teacher), tmp_path, params={"max_tokens": 64})
    written = rows(tmp_path / TEACHER_FILE)
    assert len(written) == 3
    expected = {"index", "key", "model", "messages", "content"}
    expected |= {"reasoning_content", "finish_reason", "usage"}
    assert all(set(row) == expected for row in written)
    assert {row["content"] for row in written} == {"A:p0", "A:p1", "A:p2"}
    assert summary.generated == 3
    assert summary.requests == 3
    assert summary.cost_usd == pytest.approx(0.003)
    assert summary.prompt_tokens == 30
    assert fake_teacher.chats()[0]["json"]["max_tokens"] == 64


def test_rerun_skips_completed_prompts(fake_teacher, tmp_path):
    batch = prompts(3)
    generate(batch[:2], client_for(fake_teacher), tmp_path, params={})
    fake_teacher.requests.clear()
    summary = generate(batch, client_for(fake_teacher), tmp_path, params={})
    assert len(fake_teacher.chats()) == 1
    assert fake_teacher.chats()[0]["json"]["messages"] == batch[2]
    assert summary.reused == 2
    assert summary.requests == 1
    assert summary.prompt_tokens == 10
    assert summary.total_prompt_tokens == 30
    assert summary.total_cost_usd == pytest.approx(0.003)


def test_torn_last_line_is_dropped_and_redone(fake_teacher, tmp_path):
    batch = prompts(2)
    generate(batch[:1], client_for(fake_teacher), tmp_path, params={})
    path = tmp_path / TEACHER_FILE
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "ab')
    done = load_done(path)
    assert len(done) == 1
    assert path.read_text(encoding="utf-8").endswith("}\n")

    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "ab')
    summary = generate(batch, client_for(fake_teacher), tmp_path, params={})
    assert summary.requests == 1
    assert len(rows(path)) == 2


def test_failed_items_go_to_failed_file_and_are_retried_next_run(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [fail_on("p1")])
    first = generate(
        prompts(3), client_for(fake_teacher), tmp_path, params={}, max_failed_ratio=0.5
    )
    assert first.failed == 1
    (failed,) = rows(tmp_path / FAILED_FILE)
    assert failed["status"] == 400
    assert failed["messages"] == prompts(3)[1]
    assert set(failed) == {"index", "key", "messages", "error", "status", "attempts"}

    fake_teacher.script("/chat/completions", [echo_answer])
    fake_teacher.requests.clear()
    second = generate(prompts(3), client_for(fake_teacher), tmp_path, params={})
    assert len(fake_teacher.chats()) == 1
    assert second.failed == 0
    assert (tmp_path / FAILED_FILE).read_text(encoding="utf-8") == ""


def test_failure_ratio_above_threshold_fails(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [fail_on("p3", "p7")])
    with pytest.raises(EngineError, match="2/10"):
        generate(prompts(10), client_for(fake_teacher), tmp_path, params={}, max_failed_ratio=0.1)
    assert len(rows(tmp_path / TEACHER_FILE)) == 8
    assert len(rows(tmp_path / FAILED_FILE)) == 2


def test_failure_ratio_at_threshold_passes(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [fail_on("p3")])
    seen: list[tuple[int, int, int]] = []
    summary = generate(
        prompts(10),
        client_for(fake_teacher),
        tmp_path,
        params={},
        max_failed_ratio=0.1,
        on_progress=lambda d, t, f: seen.append((d, t, f)),
    )
    assert summary.failed == 1
    assert summary.generated == 9
    assert seen[-1] == (10, 10, 1)


def test_auth_error_mid_run_stops_immediately(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [echo_answer, {"status": 401, "json": {}}])
    with pytest.raises(TeacherAuthError):
        generate(prompts(20), client_for(fake_teacher), tmp_path, params={}, workers=1)
    assert len(fake_teacher.chats()) == 2


def test_cancellation_stops_submitting(fake_teacher, tmp_path):
    fake_teacher.delay = 0.02
    cancellation = Cancellation()

    def on_progress(done, total, failed):
        cancellation.request()

    workers = 2
    with pytest.raises(CancelledError, match="generation"):
        generate(
            prompts(30),
            client_for(fake_teacher),
            tmp_path,
            params={},
            workers=workers,
            cancellation=cancellation,
            on_progress=on_progress,
            progress_every=1,
        )
    assert len(rows(tmp_path / TEACHER_FILE)) <= workers + 1


def test_concurrency_never_exceeds_workers(fake_teacher, tmp_path):
    fake_teacher.delay = 0.05
    summary = generate(prompts(20), client_for(fake_teacher), tmp_path, params={}, workers=2)
    assert summary.generated == 20
    assert 1 <= fake_teacher.max_in_flight <= 2


def test_duplicate_prompts_are_requested_once(fake_teacher, tmp_path):
    same = [{"role": "user", "content": "same"}]
    summary = generate([same, [dict(same[0])]], client_for(fake_teacher), tmp_path, params={})
    assert len(fake_teacher.chats()) == 1
    assert len(rows(tmp_path / TEACHER_FILE)) == 1
    assert summary.prompts == 1


def test_progress_is_reported_every_ten_and_at_the_end(fake_teacher, tmp_path):
    seen: list[tuple[int, int, int]] = []
    generate(
        prompts(23),
        client_for(fake_teacher),
        tmp_path,
        params={},
        on_progress=lambda d, t, f: seen.append((d, t, f)),
    )
    assert seen == [(10, 23, 0), (20, 23, 0), (23, 23, 0)]


def test_quota_exhausted_mid_run_stops_immediately(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [echo_answer, {"status": 402, "json": {}}])
    with pytest.raises(TeacherRateLimitedError, match="quota"):
        generate(prompts(20), client_for(fake_teacher), tmp_path, params={}, workers=1)
    assert len(fake_teacher.chats()) == 2


def test_persistent_rate_limit_stops_once_over_the_failure_limit(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [{"status": 429, "json": {}}])
    client = TeacherClient(
        fake_teacher.base_url,
        "test-key",
        MODEL,
        policy=RetryPolicy(max_attempts=1, rate_limit_budget=0),
    )
    with pytest.raises(TeacherRateLimitedError, match="3/20"):
        generate(prompts(20), client, tmp_path, params={}, workers=1, max_failed_ratio=0.1)
    assert len(fake_teacher.chats()) == 3
    assert len(rows(tmp_path / FAILED_FILE)) == 3


def test_cancellation_wakes_a_rate_limit_wait(fake_teacher, tmp_path):
    fake_teacher.script("/chat/completions", [{"status": 429, "headers": {"retry-after": "60"}}])
    cancellation = Cancellation()
    client = TeacherClient(fake_teacher.base_url, "test-key", MODEL, cancellation=cancellation)
    threading.Timer(0.3, cancellation.request).start()
    started = time.monotonic()
    with pytest.raises(CancelledError):
        generate(prompts(4), client, tmp_path, params={}, workers=2, cancellation=cancellation)
    assert time.monotonic() - started < 5
