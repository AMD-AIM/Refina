"""Ask the teacher once per prompt, appending each answer to ``teacher.jsonl`` as it lands.

A rerun reads the file back and only requests prompts whose key is missing, so a
killed run loses at most the requests that were in flight. The key covers the
model and the full message list: switching teacher or system prompt regenerates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ..errors import CancelledError, EngineError, TeacherRateLimitedError
from ..signals import Cancellation
from .client import TeacherClient, TeacherRequestError

logger = logging.getLogger(__name__)

TEACHER_FILE: Final = "teacher.jsonl"
FAILED_FILE: Final = "teacher_failed.jsonl"


def request_key(model: str, messages: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        {"model": model, "messages": messages},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    """Read finished answers; a torn last line (killed mid-write) is cut off the file."""
    if not path.is_file():
        return {}
    done: dict[str, dict[str, Any]] = {}
    data = path.read_bytes()
    good_end = 0
    offset = 0
    for line in data.splitlines(keepends=True):
        offset += len(line)
        if not line.endswith(b"\n"):
            break
        try:
            row = json.loads(line)
        except ValueError:
            logger.warning("%s: skipping an unreadable line", path.name)
            good_end = offset
            continue
        if isinstance(row, dict) and row.get("key"):
            done[row["key"]] = row
        good_end = offset
    if good_end < len(data):
        logger.warning("%s: dropping a partial last line", path.name)
        with path.open("r+b") as handle:
            handle.truncate(good_end)
    return done


@dataclass
class GenerationSummary:
    prompts: int
    generated: int
    reused: int
    failed: int
    requests: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    seconds: float


def _usage_totals(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
    prompt = completion = 0
    cost = 0.0
    for row in rows:
        usage = row.get("usage") or {}
        prompt += int(usage.get("prompt_tokens") or 0)
        completion += int(usage.get("completion_tokens") or 0)
        cost += float(usage.get("cost") or 0.0)
    return prompt, completion, cost


def generate(
    prompts: list[list[dict[str, Any]]],
    client: TeacherClient,
    run_dir: Path,
    *,
    params: dict[str, Any],
    workers: int = 2,
    max_failed_ratio: float = 0.1,
    cancellation: Cancellation | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
    progress_every: int = 10,
) -> GenerationSummary:
    started = time.monotonic()
    run_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = run_dir / TEACHER_FILE
    done = load_done(teacher_path)

    unique: dict[str, tuple[int, list[dict[str, Any]]]] = {}
    for index, messages in enumerate(prompts):
        unique.setdefault(request_key(client.model, messages), (index, messages))
    todo = [(key, index, messages) for key, (index, messages) in unique.items() if key not in done]
    total = len(unique)
    reused = total - len(todo)
    if reused:
        logger.info("teacher: reusing %d of %d answers from %s", reused, total, teacher_path.name)

    lock = threading.Lock()
    new_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    completed = 0

    def ask(key: str, index: int, messages: list[dict[str, Any]]) -> None:
        try:
            result = client.chat(messages, **params)
        except TeacherRequestError as exc:
            if exc.status == 402:
                raise TeacherRateLimitedError(f"teacher quota exhausted: {exc.message}") from None
            with lock:
                failures.append(
                    {
                        "index": index,
                        "key": key,
                        "messages": messages,
                        "error": exc.message,
                        "status": exc.status,
                        "attempts": exc.attempts,
                    }
                )
            logger.warning("teacher: prompt %d failed: %s", index, exc.message)
            return
        row = {
            "index": index,
            "key": key,
            "model": client.model,
            "messages": messages,
            "content": result.content,
            "reasoning_content": result.reasoning_content,
            "finish_reason": result.finish_reason,
            "usage": result.usage,
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with lock:
            handle.write(line)
            handle.flush()
            new_rows.append(row)

    def report() -> None:
        if on_progress is not None:
            on_progress(reused + completed, total, len(failures))

    requests = 0
    cancelled = False
    drained = False
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with teacher_path.open("a", encoding="utf-8") as handle:
            pending: set[Future[None]] = set()
            queue = iter(todo)
            while True:
                while len(pending) < max(1, workers):
                    if cancellation is not None and cancellation.requested:
                        cancelled = True
                        break
                    item = next(queue, None)
                    if item is None:
                        break
                    pending.add(pool.submit(ask, *item))
                    requests += 1
                if not pending:
                    break
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    try:
                        future.result()
                    except CancelledError:
                        cancelled = True
                        continue
                    completed += 1
                    if completed % progress_every == 0:
                        report()
                rate_limited = sum(1 for failure in failures if failure["status"] == 429)
                if rate_limited / total > max_failed_ratio:
                    raise TeacherRateLimitedError(
                        f"teacher stayed rate limited on {rate_limited}/{total} prompts "
                        f"(limit {max_failed_ratio:.0%}); see {FAILED_FILE}"
                    )
        drained = True
    finally:
        pool.shutdown(wait=drained, cancel_futures=True)
        with (run_dir / FAILED_FILE).open("w", encoding="utf-8") as failed_handle:
            for failure in sorted(failures, key=lambda row: row["index"]):
                failed_handle.write(json.dumps(failure, ensure_ascii=False) + "\n")

    if cancelled:
        raise CancelledError("cancelled during generation")
    if completed == 0 or completed % progress_every:
        report()

    failed = len(failures)
    if total and failed / total > max_failed_ratio:
        raise EngineError(
            f"teacher failed on {failed}/{total} prompts (limit {max_failed_ratio:.0%}); "
            f"see {FAILED_FILE}"
        )

    prompt_tokens, completion_tokens, cost = _usage_totals(new_rows)
    all_rows = list(done.values()) + new_rows
    total_prompt, total_completion, total_cost = _usage_totals(all_rows)
    summary = GenerationSummary(
        prompts=total,
        generated=len(new_rows),
        reused=reused,
        failed=failed,
        requests=requests,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=total_cost,
        seconds=round(time.monotonic() - started, 3),
    )
    logger.info(
        "teacher: %d new, %d reused, %d failed; %d+%d tokens, $%.4f this run",
        summary.generated,
        reused,
        failed,
        prompt_tokens,
        completion_tokens,
        cost,
    )
    return summary
