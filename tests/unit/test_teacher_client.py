"""Teacher client against a scripted local endpoint; never touches the network."""

from __future__ import annotations

import time
from email.utils import formatdate

import pytest
import requests

from refina.errors import TeacherAuthError, TeacherModelError, TeacherRateLimitedError
from refina.teacher.client import (
    ChatResult,
    RetryPolicy,
    TeacherClient,
    TeacherRequestError,
    error_detail,
    is_text_model,
    retry_after_seconds,
)
from tests.fake_teacher import chat_response

MESSAGES = [{"role": "user", "content": "问"}]
TF_429 = {
    "status": 429,
    "headers": {"retry-after": "5"},
    "json": {
        "detail": {
            "error": {
                "code": "model_concurrency_rate_limit_exceeded",
                "message": "Model is at capacity",
            }
        }
    },
}


def make_client(teacher, *, model="DeepSeek-V4.1-Flash", api_key="test-key", **policy):
    sleeps: list[float] = []
    client = TeacherClient(
        teacher.base_url,
        api_key,
        model,
        policy=RetryPolicy(**policy),
        sleep=sleeps.append,
    )
    return client, sleeps


def test_chat_returns_content_reasoning_usage_and_cost(fake_teacher):
    usage = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "cost": 0.0004}
    fake_teacher.script(
        "/chat/completions",
        [chat_response("答", reasoning="想", finish_reason="stop", usage=usage)],
    )
    client, _ = make_client(fake_teacher)
    result = client.chat(MESSAGES, temperature=0.7)
    assert result == ChatResult(
        content="答", reasoning_content="想", finish_reason="stop", usage=usage, attempts=1
    )
    request = fake_teacher.chats()[0]
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert request["json"]["model"] == "DeepSeek-V4.1-Flash"
    assert request["json"]["messages"] == MESSAGES
    assert request["json"]["temperature"] == 0.7


def test_429_waits_retry_after_from_token_factory_body(fake_teacher):
    fake_teacher.script("/chat/completions", [TF_429, chat_response("ok")])
    client, sleeps = make_client(fake_teacher)
    result = client.chat(MESSAGES)
    assert sleeps == [5.0]
    assert result.attempts == 2


def test_429_without_retry_after_uses_backoff(fake_teacher):
    fake_teacher.script("/chat/completions", [{"status": 429, "json": {}}, chat_response("ok")])
    client, sleeps = make_client(fake_teacher)
    client.chat(MESSAGES)
    assert sleeps == [1.0]


def test_429_does_not_consume_attempts_but_respects_budget(fake_teacher):
    fake_teacher.script("/chat/completions", [TF_429])
    client, sleeps = make_client(fake_teacher, max_attempts=2, rate_limit_budget=12)
    with pytest.raises(TeacherRequestError) as info:
        client.chat(MESSAGES)
    assert "model_concurrency_rate_limit_exceeded" in str(info.value)
    assert info.value.status == 429
    assert sleeps == [5.0, 5.0]


def test_5xx_backs_off_exponentially(fake_teacher):
    fake_teacher.script(
        "/chat/completions", [{"status": 500}, {"status": 502}, chat_response("ok")]
    )
    client, sleeps = make_client(fake_teacher)
    assert client.chat(MESSAGES).content == "ok"
    assert sleeps == [1.0, 2.0]


def test_5xx_gives_up_after_max_attempts(fake_teacher):
    fake_teacher.script("/chat/completions", [{"status": 503}])
    client, sleeps = make_client(fake_teacher, max_attempts=3)
    with pytest.raises(TeacherRequestError) as info:
        client.chat(MESSAGES)
    assert info.value.status == 503
    assert info.value.attempts == 3
    assert sleeps == [1.0, 2.0]


def test_backoff_is_capped(fake_teacher):
    fake_teacher.script("/chat/completions", [{"status": 500}])
    client, sleeps = make_client(fake_teacher, max_attempts=4, max_delay=3)
    with pytest.raises(TeacherRequestError):
        client.chat(MESSAGES)
    assert sleeps == [1.0, 2.0, 3.0]


def test_401_raises_auth_error_without_retry(fake_teacher):
    fake_teacher.script(
        "/chat/completions", [{"status": 401, "json": {"error": {"message": "no"}}}]
    )
    client, _ = make_client(fake_teacher)
    with pytest.raises(TeacherAuthError) as info:
        client.chat(MESSAGES)
    assert info.value.exit_code == 3
    assert info.value.code == "TeacherAuthFailed"
    assert len(fake_teacher.requests) == 1


def test_400_is_not_retried(fake_teacher):
    fake_teacher.script("/chat/completions", [{"status": 400, "json": {"error": {"message": "x"}}}])
    client, sleeps = make_client(fake_teacher)
    with pytest.raises(TeacherRequestError) as info:
        client.chat(MESSAGES)
    assert info.value.attempts == 1
    assert info.value.status == 400
    assert sleeps == []


def _response(content: bytes, status: int = 500) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = content
    return response


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"error": {"message": "m1"}}', ["m1"]),
        (b'{"detail": {"error": {"code": "c2", "message": "m2"}}}', ["c2", "m2"]),
        (b'{"detail": "m3"}', ["m3"]),
    ],
)
def test_error_detail_reads_openai_and_token_factory_shapes(body, expected):
    detail = error_detail(_response(body))
    for text in expected:
        assert text in detail


def test_error_detail_truncates_non_json_bodies():
    detail = error_detail(_response(b"<html>" + b"x" * 500))
    assert detail.startswith("<html>")
    assert len(detail) == 200


def test_retry_after_parses_seconds_and_http_date():
    assert retry_after_seconds({"Retry-After": "5"}) == 5.0
    assert retry_after_seconds({"retry-after": "2.5"}) == 2.5
    now = 1_800_000_000.0
    date = formatdate(now + 30, usegmt=True)
    assert retry_after_seconds({"Retry-After": date}, now=now) == pytest.approx(30.0)
    assert retry_after_seconds({}) is None
    assert retry_after_seconds({"Retry-After": "soon"}) is None


def test_is_text_model_excludes_decision_outputs():
    assert not is_text_model({"id": "Clef", "architecture": {"output_modalities": ["decision"]}})
    assert is_text_model(
        {"id": "DeepSeek-V4.1-Flash", "architecture": {"output_modalities": ["text"]}}
    )
    assert not is_text_model({"id": "d3", "output_modalities": ["decision"]})
    assert is_text_model({"id": "x"})


def test_probe_bad_key_exits_3(fake_teacher):
    fake_teacher.script("/models", [{"status": 401, "json": {"detail": "bad key"}}])
    client, _ = make_client(fake_teacher)
    with pytest.raises(TeacherAuthError):
        client.probe()
    assert fake_teacher.chats() == []


def test_probe_rejects_unknown_model_listing_text_models(fake_teacher):
    client, _ = make_client(fake_teacher, model="No-Such")
    with pytest.raises(TeacherModelError) as info:
        client.probe()
    assert info.value.exit_code == 3
    assert info.value.code == "TeacherModelNotFound"
    assert "DeepSeek-V4.1-Flash" in str(info.value)
    assert "Clef" not in str(info.value)
    assert fake_teacher.chats() == []


def test_probe_rejects_decision_model(fake_teacher):
    client, _ = make_client(fake_teacher, model="Clef")
    with pytest.raises(TeacherModelError):
        client.probe()


def test_probe_persistent_429_exits_6(fake_teacher):
    fake_teacher.script("/chat/completions", [TF_429])
    client, sleeps = make_client(fake_teacher)
    with pytest.raises(TeacherRateLimitedError) as info:
        client.probe(budget=12)
    assert info.value.exit_code == 6
    assert info.value.code == "TeacherRateLimited"
    assert sleeps == [5.0, 5.0]


def test_probe_quota_exhausted_402_exits_6(fake_teacher):
    fake_teacher.script("/chat/completions", [{"status": 402, "json": {"detail": "no credit"}}])
    client, _ = make_client(fake_teacher)
    with pytest.raises(TeacherRateLimitedError, match="quota exhausted"):
        client.probe()


def test_probe_sends_one_token_request(fake_teacher):
    client, _ = make_client(fake_teacher)
    client.probe()
    (chat,) = fake_teacher.chats()
    assert chat["json"]["max_tokens"] == 1
    assert chat["json"]["model"] == "DeepSeek-V4.1-Flash"


@pytest.mark.parametrize(
    "response", [{"status": 503}, {"status": 401, "json": {"detail": "bad"}}], ids=["503", "401"]
)
def test_api_key_never_in_exception_text(fake_teacher, response):
    fake_teacher.script("/chat/completions", [response])
    client, _ = make_client(fake_teacher, api_key="rc-secret-123", max_attempts=2)
    with pytest.raises(Exception) as info:  # noqa: B017 - both error types matter here
        client.chat(MESSAGES)
    assert "rc-secret-123" not in str(info.value)
    assert "rc-secret-123" not in repr(info.value)


def test_connection_errors_are_retried_then_reported(fake_teacher):
    base = fake_teacher.base_url
    fake_teacher.stop()
    sleeps: list[float] = []
    client = TeacherClient(
        base, "k", "m", policy=RetryPolicy(max_attempts=2, timeout=2), sleep=sleeps.append
    )
    started = time.monotonic()
    with pytest.raises(TeacherRequestError) as info:
        client.chat(MESSAGES)
    assert info.value.status is None
    assert info.value.attempts == 2
    assert sleeps == [1.0]
    assert time.monotonic() - started < 10


def test_broken_response_streams_are_retried(fake_teacher, monkeypatch):
    client, sleeps = make_client(fake_teacher)
    real = requests.Session.request
    calls: list[str] = []

    def flaky(self, method, url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise requests.exceptions.ChunkedEncodingError("connection broken")
        return real(self, method, url, **kwargs)

    monkeypatch.setattr(requests.Session, "request", flaky)
    assert client.chat(MESSAGES).content
    assert len(calls) == 2
    assert sleeps == [1.0]


def test_invalid_url_is_not_retried():
    sleeps: list[float] = []
    client = TeacherClient("not-a-url", "k", "m", sleep=sleeps.append)
    with pytest.raises(TeacherRequestError) as info:
        client.chat(MESSAGES)
    assert info.value.attempts == 1
    assert sleeps == []


def test_probe_rate_limited_model_listing_exits_6(fake_teacher):
    fake_teacher.script("/models", [TF_429])
    client, sleeps = make_client(fake_teacher)
    with pytest.raises(TeacherRateLimitedError):
        client.probe(budget=12)
    assert sleeps == [5.0, 5.0]
