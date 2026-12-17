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
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import events, preflight
from ..context import RunContext
from ..dataset import DatasetSpec
from ..errors import CancelledError, ConfigError, UploadError, UsageError, classify
from ..rundir import (
    MANIFEST,
    RESULTS,
    attach_log,
    write_manifest,
    write_resolved_config,
    write_results,
)
from ..signals import Cancellation
from ..teacher.client import DEFAULT_BASE_URL, DEFAULT_MODEL, RetryPolicy, TeacherClient
from ..teacher.filtering import SFT_FILE, build_sft
from ..teacher.generate import TEACHER_FILE, generate, load_done, request_key
from ..upload import FAILURE_FILES, NoneUploader, Uploader, make_uploader
from ..upload.presigned import start_cancel_reporter
from .base import Engine, RunResult, make_spec, specs_from_params
from .spec import EngineSpec
from .trl import prompt_rows
from .trl_sft import LORA_DEFAULTS, SFT_DEFAULT_ARGS, train_sft

logger = logging.getLogger(__name__)

SAMPLES_FILE = "samples.jsonl"
# Seconds a best-effort "running" status may hold up generation or training.
STATUS_BUDGET = 10.0
# Seconds the last log lines may hold up the final status.
LOG_FLUSH_BUDGET = 5.0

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
            cancellation=ctx.cancellation,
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

    def uploader(self, ctx: RunContext) -> Uploader:
        return make_uploader(
            ctx.section("upload").get("backend"),
            ctx.param("report_url"),
            ctx.param("report_token"),
            ctx.run_id,
        )

    def download_progress(self, ctx: RunContext) -> dict[str, Any]:
        teacher = ctx.section("teacher")
        model = str(teacher.get("model") or DEFAULT_MODEL)
        prompts = self._prompts(ctx, teacher.get("system_prompt"))
        return {"rows": len({request_key(model, messages) for messages in prompts})}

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
        uploader = ctx.uploader
        upload = ctx.section("upload")
        cancel_budget = float(upload.get("cancel_budget", 4.0))
        reporter = start_cancel_reporter(
            ctx.cancellation,
            uploader,
            run_dir,
            lambda: {**results, **_cancelled_fields()},
            budget=cancel_budget,
        )

        def detach_log() -> None:
            logging.getLogger("refina").removeHandler(handler)
            handler.close()

        try:
            uploader.status("running", {"stage": "generating"}, budget=STATUS_BUDGET)
            self._pipeline(ctx, run_dir, results, uploader, upload)
        except (Exception, KeyboardInterrupt) as exc:
            error = CancelledError() if isinstance(exc, KeyboardInterrupt) else classify(exc)
            cancelled = isinstance(error, CancelledError)
            results["status"] = "cancelled" if cancelled else "failed"
            results["exit_code"] = int(error.exit_code)
            results["error"] = {"code": error.code, "message": error.message}
            logger.info("run %s: [%s] %s", results["status"], error.code, error.message)
            reporter.stop()
            reporter.join(cancel_budget)
            detach_log()
            self._finish(run_dir, results)
            _report_failure(uploader, run_dir, results, cancel_budget if cancelled else 120.0)
            if error is exc or isinstance(exc, KeyboardInterrupt):
                raise
            raise error from exc
        else:
            detach_log()
            self._finish(run_dir, results)
            try:
                self._publish(uploader, run_dir, results, ctx.cancellation)
            except (CancelledError, KeyboardInterrupt) as exc:
                results.update(_cancelled_fields())
                self._finish(run_dir, results)
                reporter.join(cancel_budget)
                raise CancelledError("cancelled while uploading") from exc
        finally:
            reporter.stop()
            detach_log()
        return RunResult(artifacts=[run_dir], message=f"run directory {run_dir}")

    def _pipeline(
        self,
        ctx: RunContext,
        run_dir: Path,
        results: dict[str, Any],
        uploader: Uploader,
        upload: dict[str, Any],
    ) -> None:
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

        def on_progress(done: int, total: int, failed: int) -> None:
            if done % 10 == 0 or done == total:
                events.progress("generating", done=done, total=total)
            progress = {"done": done, "total": total, "generate_failed": failed}
            uploader.progress("generating", progress, final=done == total)

        generation = generate(
            prompts,
            client,
            run_dir,
            params=params,
            workers=int(teacher.get("max_workers", 2)),
            max_failed_ratio=float(teacher.get("max_failed_ratio", 0.1)),
            cancellation=ctx.cancellation,
            on_progress=on_progress,
            progress_every=1,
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
        metrics_every = int(upload.get("metrics_every") or 0)
        checkpoint_every = int(upload.get("checkpoint_every") or 0)

        def on_metrics(row: dict[str, Any]) -> None:
            step = row.get("step")
            events.progress("training", step=step, max_steps=max_steps)
            if metrics_every and step and step % metrics_every == 0:
                progress = {"step": step, "max_steps": max_steps}
                uploader.status(
                    "running",
                    {"stage": "training", "progress": progress, "metrics": row},
                    budget=STATUS_BUDGET,
                )

        def on_checkpoint(checkpoint: Path) -> None:
            step = checkpoint.name.rpartition("-")[2]
            if (
                ctx.cancellation.requested
                or checkpoint_every <= 0
                or not step.isdigit()
                or int(step) % checkpoint_every
            ):
                return
            try:
                uploader.upload(run_dir, [checkpoint.relative_to(run_dir).as_posix()])
            except UploadError as exc:
                logger.warning("checkpoint %s not uploaded: %s", checkpoint.name, exc.message)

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
            on_metrics=on_metrics,
            on_checkpoint=on_checkpoint,
            sample_prompts=held_out or None,
            sample_max_new_tokens=int(samples.get("max_new_tokens", 512)),
            sample_thinking=bool(filters.get("keep_reasoning")),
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

    @staticmethod
    def _prompts(ctx: RunContext, system_prompt: str | None) -> list[list[dict[str, Any]]]:
        prompts = [row["prompt"] for row in prompt_rows(ctx.dataset("input").path)]
        if system_prompt:
            system = {"role": "system", "content": system_prompt}
            prompts = [m if m and m[0].get("role") == "system" else [system, *m] for m in prompts]
        return prompts

    @staticmethod
    def _finish(run_dir: Path, results: dict[str, Any]) -> list[dict[str, Any]]:
        present = {p.name for p in run_dir.iterdir()} | {RESULTS, MANIFEST}
        results["artifacts"] = sorted(present)
        write_results(run_dir, results)
        return write_manifest(run_dir)

    def _publish(
        self,
        uploader: Uploader,
        run_dir: Path,
        results: dict[str, Any],
        cancellation: Cancellation,
    ) -> None:
        if isinstance(uploader, NoneUploader):
            return
        events.stage("uploading")
        manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
        paths = [entry["path"] for entry in manifest["files"]] + [MANIFEST]
        events.progress("uploading", done=0, total=len(paths))
        try:
            uploader.upload(
                run_dir,
                paths,
                stop=lambda: cancellation.requested,
                on_file=lambda p: uploader.progress("uploading", p, final=p["done"] == p["total"]),
            )
            if cancellation.requested:
                raise CancelledError("cancelled while uploading")
            events.progress("uploading", done=len(paths), total=len(paths))
            uploader.flush_logs(LOG_FLUSH_BUDGET)
            uploader.status("completed", {"results": results}, required=True)
            uploader.complete(paths)
        except UploadError as exc:
            results["exit_code"] = int(exc.exit_code)
            results["upload"] = {"status": "failed", "error": exc.message}
            self._finish(run_dir, results)
            raise


def _cancelled_fields() -> dict[str, Any]:
    error = CancelledError()
    return {
        "status": "cancelled",
        "exit_code": int(error.exit_code),
        "error": {"code": error.code, "message": error.message},
    }


def _report_failure(
    uploader: Uploader, run_dir: Path, results: dict[str, Any], budget: float
) -> None:
    if isinstance(uploader, NoneUploader):
        return
    started = time.monotonic()
    try:
        uploader.upload(
            run_dir, [name for name in FAILURE_FILES if (run_dir / name).exists()], budget=budget
        )
        if results["status"] != "cancelled":
            uploader.flush_logs(min(LOG_FLUSH_BUDGET, budget))
        remaining = max(budget - (time.monotonic() - started), 0.5)
        uploader.status(results["status"], {"results": results}, budget=remaining)
    except Exception as exc:  # noqa: BLE001 - the run's own error is what matters
        logger.warning("could not report the %s run: %s", results["status"], exc)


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
