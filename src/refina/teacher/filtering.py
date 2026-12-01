"""Turn raw teacher answers into TRL conversational prompt/completion rows.

With prompt/completion data TRL computes the loss on the completion only, which
is what distillation wants; ``{"messages": ...}`` would need generation markers in
the chat template.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ..errors import DataError
from .generate import load_done

logger = logging.getLogger(__name__)

SFT_FILE: Final = "sft.jsonl"


@dataclass
class FilterSummary:
    kept: int
    empty: int
    truncated: int
    too_short: int
    held_out: int


def to_completion(row: dict[str, Any], *, keep_reasoning: bool) -> str:
    content = str(row.get("content") or "")
    reasoning = row.get("reasoning_content")
    if keep_reasoning and reasoning:
        return f"<think>\n{reasoning}\n</think>\n\n{content}"
    return content


def build_sft(
    teacher_path: Path,
    sft_path: Path,
    *,
    keep_truncated: bool = False,
    keep_reasoning: bool = False,
    min_chars: int = 2,
    exclude_keys: frozenset[str] = frozenset(),
    include_keys: frozenset[str] | None = None,
) -> FilterSummary:
    """Write ``sft_path``; ``include_keys`` drops answers left over from other prompts or models."""
    summary = FilterSummary(kept=0, empty=0, truncated=0, too_short=0, held_out=0)
    kept: list[tuple[int, dict[str, Any]]] = []
    for key, row in load_done(teacher_path).items():
        if include_keys is not None and key not in include_keys:
            continue
        if key in exclude_keys:
            summary.held_out += 1
            continue
        content = str(row.get("content") or "").strip()
        if not content:
            summary.empty += 1
            continue
        if row.get("finish_reason") == "length" and not keep_truncated:
            summary.truncated += 1
            continue
        if len(content) < min_chars:
            summary.too_short += 1
            continue
        completion = to_completion(row, keep_reasoning=keep_reasoning)
        kept.append(
            (
                int(row.get("index", 0)),
                {
                    "prompt": row["messages"],
                    "completion": [{"role": "assistant", "content": completion}],
                },
            )
        )
    if not kept:
        raise DataError(
            f"no usable teacher answers in {teacher_path.name} "
            f"(empty={summary.empty}, truncated={summary.truncated}, "
            f"too_short={summary.too_short}, held_out={summary.held_out})"
        )
    kept.sort(key=lambda item: item[0])
    summary.kept = len(kept)
    with sft_path.open("w", encoding="utf-8") as handle:
        for _, row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("filter: %s", summary)
    return summary
