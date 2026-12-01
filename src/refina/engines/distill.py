"""Black-box distillation from an OpenAI-compatible teacher API into a local student.

Stages: ask the teacher once per seed prompt (``teacher.jsonl``, resumable), filter
the answers into prompt/completion rows (``sft.jsonl``), then fine-tune the
student with TRL ``SFTTrainer``. Everything lands in one run directory
(``--output``), described by ``results.json`` and ``manifest.json``.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import events, preflight
from ..context import RunContext
from ..dataset import DatasetSpec
from ..errors import CancelledError, ConfigError, UsageError, classify
from ..rundir import (
    MANIFEST,
    RESULTS,
    attach_log,
    write_manifest,
    write_resolved_config,
    write_results,
)
from ..teacher.client import DEFAULT_BASE_URL, DEFAULT_MODEL, RetryPolicy, TeacherClient
from ..teacher.filtering import SFT_FILE, build_sft
from ..teacher.generate import TEACHER_FILE, generate, load_done, request_key
from .base import Engine, RunResult, make_spec, specs_from_params
from .spec import EngineSpec
from .trl import prompt_rows
from .trl_sft import LORA_DEFAULTS, SFT_DEFAULT_ARGS, train_sft

logger = logging.getLogger(__name__)

SAMPLES_FILE = "samples.jsonl"

DEFAULT_CONFIG: dict[str, Any] = {
    "teacher": {
        "base_url": DEFAULT_BASE_URL,
        "model": DEFAULT_MODEL,
        "system_prompt": None,
        "temperature": 0.7,
        "max_tokens": 4096,
        "max_workers": 2,
        "timeout": 300,
        "max_attempts": 5,
        "rate_limit_budget": 900,
        "probe_budget": 120,
        "max_failed_ratio": 0.1,
    },
    "filter": {"keep_truncated": False, "keep_reasoning": False, "min_chars": 2},
    "sft": dict(SFT_DEFAULT_ARGS),
    "lora": dict(LORA_DEFAULTS),
    "model_init": {"torch_dtype": "bfloat16", "trust_remote_code": True},
    "samples": {"count": 0, "max_new_tokens": 512},
    "merge": False,
    "upload": {"backend": None, "metrics_every": 10, "checkpoint_every": 0, "cancel_budget": 4.0},
}


class DistillEngine(Engine):
    name = "distill"
    manages_stages = True

    def dataset_specs(self, ctx: RunContext) -> dict[str, DatasetSpec]:
        specs = specs_from_params(ctx)
        if "input" not in specs:
            from_config = ctx.section("dataset").get("input_path")
            if not from_config:
                raise ConfigError(
                    "no seed prompts: pass --input (or --data with `refina distill`), "
                    "or set dataset.input_path in --config"
                )
            specs["input"] = make_spec(ctx, str(from_config))
        return specs

    def teacher_client(self, ctx: RunContext) -> TeacherClient:
        teacher = ctx.section("teacher")
        policy = RetryPolicy(
            max_attempts=int(teacher.get("max_attempts", 5)),
            rate_limit_budget=float(teacher.get("rate_limit_budget", 900)),
            timeout=float(teacher.get("timeout", 300)),
        )
        return TeacherClient(
            str(teacher.get("base_url") or DEFAULT_BASE_URL),
            str(ctx.param("teacher_api_key") or ""),
            str(teacher.get("model") or DEFAULT_MODEL),
            policy=policy,
        )

    def precheck(self, ctx: RunContext) -> None:
        key = ctx.param("teacher_api_key")
        if not key or key == "EMPTY":
            raise UsageError("TEACHER_API_KEY is required for --engine distill")
        if ctx.output.is_dir() and any(ctx.output.iterdir()) and not ctx.resume:
            raise UsageError(
                f"run directory {ctx.output} already exists; pass --resume or another --name"
            )
        budget = float(ctx.section("teacher").get("probe_budget", 120))
        self.teacher_client(ctx).probe(budget=budget)

    def preflight(self, ctx: RunContext) -> None:
        lora = bool(ctx.section("lora").get("enabled", True))
        student = Path(ctx.require("student"))
        preflight.check_weights(student, "student")
        preflight.check_student_fits(student, lora=lora, device_bytes=preflight.gpu_total_bytes())

    def run(self, ctx: RunContext) -> RunResult:
        run_dir = ctx.output
        run_dir.mkdir(parents=True, exist_ok=True)
        handler = attach_log(run_dir)
        teacher = ctx.section("teacher")
        results: dict[str, Any] = {
            "run_id": ctx.run_id,
            "project": ctx.param("project"),
            "name": ctx.param("name") or run_dir.name,
            "status": "running",
            "exit_code": None,
            "error": None,
            "teacher": {
                "base_url": str(teacher.get("base_url") or DEFAULT_BASE_URL),
                "model": str(teacher.get("model") or DEFAULT_MODEL),
            },
            "student": ctx.param("student"),
            "stages": {},
            "artifacts": [],
        }
        try:
            self._pipeline(ctx, run_dir, results)
        except (Exception, KeyboardInterrupt) as exc:
            error = CancelledError() if isinstance(exc, KeyboardInterrupt) else classify(exc)
            results["status"] = "cancelled" if isinstance(error, CancelledError) else "failed"
            results["exit_code"] = int(error.exit_code)
            results["error"] = {"code": error.code, "message": error.message}
            logger.info("run %s: [%s] %s", results["status"], error.code, error.message)
            self._finish(run_dir, results)
            if error is exc or isinstance(exc, KeyboardInterrupt):
                raise
            raise error from exc
        finally:
            logging.getLogger("refina").removeHandler(handler)
            handler.close()
        return RunResult(artifacts=[run_dir], message=f"run directory {run_dir}")

    def _pipeline(self, ctx: RunContext, run_dir: Path, results: dict[str, Any]) -> None:
        write_resolved_config(run_dir, ctx.params.as_dict(), ctx.config)
        teacher = ctx.section("teacher")
        filters = ctx.section("filter")
        samples = ctx.section("samples")
        sft = ctx.section("sft")

        events.stage("generating")
        prompts = self._prompts(ctx, teacher.get("system_prompt"))
        client = self.teacher_client(ctx)
        params = {
            k: teacher[k] for k in ("temperature", "max_tokens") if teacher.get(k) is not None
        }
        generation = generate(
            prompts,
            client,
            run_dir,
            params=params,
            workers=int(teacher.get("max_workers", 2)),
            max_failed_ratio=float(teacher.get("max_failed_ratio", 0.1)),
            cancellation=ctx.cancellation,
            on_progress=lambda done, total: events.progress("generating", done=done, total=total),
        )
        results["stages"]["generating"] = asdict(generation)

        keys = [request_key(client.model, messages) for messages in prompts]
        count = max(0, int(samples.get("count") or 0))
        held_out = prompts[-count:] if count else []
        filtered = build_sft(
            run_dir / TEACHER_FILE,
            run_dir / SFT_FILE,
            keep_truncated=bool(filters.get("keep_truncated")),
            keep_reasoning=bool(filters.get("keep_reasoning")),
            min_chars=int(filters.get("min_chars", 2)),
            exclude_keys=frozenset(keys[-count:]) if count else frozenset(),
            include_keys=frozenset(keys),
        )
        results["stages"]["filtering"] = asdict(filtered)
        if ctx.cancellation.requested:
            raise CancelledError("cancelled before training")

        events.stage("training")
        max_steps = _planned_steps(sft, filtered.kept)
        trained = train_sft(
            student=Path(ctx.require("student")),
            sft_path=run_dir / SFT_FILE,
            run_dir=run_dir,
            args=sft,
            lora=ctx.section("lora"),
            model_init=ctx.section("model_init"),
            merge=bool(ctx.config.get("merge")),
            resume=ctx.resume,
            cancellation=ctx.cancellation,
            on_metrics=lambda row: events.progress(
                "training", step=row.get("step"), max_steps=max_steps
            ),
            sample_prompts=held_out or None,
            sample_max_new_tokens=int(samples.get("max_new_tokens", 512)),
        )
        results["stages"]["training"] = {
            "steps": trained.steps,
            "final_loss": trained.final_loss,
            "peak_memory_gb": trained.peak_memory_gb,
            "seconds": trained.seconds,
        }
        if ctx.cancellation.requested:
            raise CancelledError("cancelled during training")

        if held_out:
            answers = load_done(run_dir / TEACHER_FILE)
            with (run_dir / SAMPLES_FILE).open("w", encoding="utf-8") as handle:
                for key, messages, student in zip(
                    keys[-count:], held_out, trained.samples, strict=False
                ):
                    row = {
                        "prompt": messages,
                        "teacher": (answers.get(key) or {}).get("content"),
                        "student": student,
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        results["status"] = "completed"
        results["exit_code"] = 0
        self._finish(run_dir, results)

    @staticmethod
    def _prompts(ctx: RunContext, system_prompt: str | None) -> list[list[dict[str, Any]]]:
        prompts = [row["prompt"] for row in prompt_rows(ctx.dataset("input").path)]
        if system_prompt:
            system = {"role": "system", "content": system_prompt}
            prompts = [m if m and m[0].get("role") == "system" else [system, *m] for m in prompts]
        return prompts

    @staticmethod
    def _finish(run_dir: Path, results: dict[str, Any]) -> None:
        present = {p.name for p in run_dir.iterdir()} | {RESULTS, MANIFEST}
        results["artifacts"] = sorted(present)
        write_results(run_dir, results)
        write_manifest(run_dir)


def _planned_steps(sft: dict[str, Any], rows: int) -> int | None:
    max_steps = sft.get("max_steps")
    if max_steps and int(max_steps) > 0:
        return int(max_steps)
    per_step = int(sft.get("per_device_train_batch_size", 1)) * int(
        sft.get("gradient_accumulation_steps", 1)
    )
    epochs = float(sft.get("num_train_epochs", 1))
    return math.ceil(math.ceil(rows / max(per_step, 1)) * epochs)


SPEC = EngineSpec(
    name="distill",
    factory="refina.engines.distill:DistillEngine",
    framework="OpenAI-compatible teacher API + TRL SFTTrainer",
    mode="black-box generation followed by student SFT",
    input="seed prompts + teacher API + local or Hub student weights",
    defaults=DEFAULT_CONFIG,
    env="trl",
    doctor=None,
    dataset_purpose="seed",
)
