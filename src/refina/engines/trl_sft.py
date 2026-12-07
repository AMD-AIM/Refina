"""Supervised fine-tuning of the student on teacher answers with TRL ``SFTTrainer``.

Used by the ``distill`` engine after generation. torch, trl and peft are imported
inside functions so the engine registry stays framework-free.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ..errors import DistillRunError, EngineError, classify
from ..signals import Cancellation
from .swift import latest_checkpoint

if TYPE_CHECKING:
    from peft import LoraConfig

logger = logging.getLogger(__name__)

METRICS_FILE: Final = "metrics.jsonl"
CHECKPOINT_DIR: Final = "checkpoints"
ADAPTER_DIR: Final = "adapter"
MERGED_DIR: Final = "merged"

SFT_DEFAULT_ARGS: Final[dict[str, Any]] = {
    "num_train_epochs": 1,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 1e-4,
    "lr_scheduler_type": "cosine",
    # transformers 5 dropped warmup_ratio; a float below 1 here is a ratio of total steps.
    "warmup_steps": 0.03,
    "bf16": True,
    "gradient_checkpointing": True,
    "max_length": 2048,
    "logging_steps": 1,
    "save_steps": 200,
    "save_total_limit": 2,
    "completion_only_loss": True,
    "report_to": "none",
    "dataloader_num_workers": 0,
    "seed": 42,
}

LORA_DEFAULTS: Final[dict[str, Any]] = {
    "enabled": True,
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}

_METRIC_KEYS = ("loss", "learning_rate", "grad_norm")


@dataclass
class SftResult:
    adapter_dir: Path | None
    merged_dir: Path | None
    steps: int
    final_loss: float | None
    peak_memory_gb: float | None
    seconds: float
    samples: list[str] = field(default_factory=list)


def sft_config_kwargs(args: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    return {**SFT_DEFAULT_ARGS, **args, "output_dir": str(run_dir / CHECKPOINT_DIR)}


def lora_config(section: dict[str, Any]) -> LoraConfig | None:
    options = {**LORA_DEFAULTS, **section}
    if not options.pop("enabled", True):
        return None
    from peft import LoraConfig

    return LoraConfig(**options)


def cuda_peak_memory_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


class MetricsWriter:
    """Append one ``metrics.jsonl`` row per training log that carries a loss."""

    def __init__(
        self,
        path: Path,
        *,
        samples_per_step: int,
        on_row: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        peak_memory: Callable[[], float | None] = lambda: None,
    ) -> None:
        self.path = path
        self.samples_per_step = samples_per_step
        self.on_row = on_row
        self.clock = clock
        self.peak_memory = peak_memory
        self.final_loss: float | None = None
        self._start = self._last_time = clock()
        self._last_step = 0

    def record(
        self, step: int, epoch: float | None, logs: dict[str, float]
    ) -> dict[str, Any] | None:
        if "loss" not in logs or "train_runtime" in logs:
            return None
        now = self.clock()
        elapsed = now - self._last_time
        steps = max(step - self._last_step, 0)
        rate = steps * self.samples_per_step / elapsed if elapsed > 0 else None
        row: dict[str, Any] = {"step": step, "epoch": epoch}
        row.update({key: logs.get(key) for key in _METRIC_KEYS})
        row["samples_per_second"] = round(rate, 4) if rate is not None else None
        row["peak_memory_gb"] = self.peak_memory()
        row["time"] = round(now - self._start, 3)
        self._last_time, self._last_step = now, step
        self.final_loss = float(logs["loss"])
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if self.on_row is not None:
            self.on_row(row)
        return row


# transformers 5.x turns Hub kernels on when use_kernels is not passed, and the first
# model.train() then downloads them from the Hub.
def _model_init_kwargs(model_init: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(model_init)
    dtype = kwargs.pop("torch_dtype", None) or kwargs.pop("dtype", None)
    if isinstance(dtype, str) and dtype != "auto":
        import torch

        dtype = getattr(torch, dtype)
    if dtype is not None:
        kwargs["dtype"] = dtype
    if kwargs.get("use_kernels") is None:
        kwargs["use_kernels"] = False
    return kwargs


def _hooks(
    writer: MetricsWriter,
    cancellation: Cancellation,
    checkpoint_root: Path,
    on_checkpoint: Callable[[Path], None] | None,
):
    from transformers import TrainerCallback

    class Hooks(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001, ARG002
            writer.record(state.global_step, state.epoch, dict(logs or {}))

        def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001, ARG002
            if cancellation.requested:
                logger.warning("stopping at step %s and saving", state.global_step)
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):  # noqa: ANN001, ARG002
            if on_checkpoint is not None:
                on_checkpoint(checkpoint_root / f"checkpoint-{state.global_step}")

    return Hooks()


def generate_samples(
    model: Any,
    tokenizer: Any,
    prompts: list[list[dict[str, Any]]],
    max_new_tokens: int,
    *,
    thinking: bool = False,
) -> list[str]:
    import torch

    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    samples: list[str] = []
    for messages in prompts:
        # Templates without a thinking switch (anything but Qwen3-style) ignore the kwarg.
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad
            )
        new_tokens = output[0][encoded["input_ids"].shape[1] :]
        samples.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return samples


def train_sft(
    *,
    student: Path,
    sft_path: Path,
    run_dir: Path,
    args: dict[str, Any],
    lora: dict[str, Any],
    model_init: dict[str, Any],
    merge: bool,
    resume: bool,
    cancellation: Cancellation,
    on_metrics: Callable[[dict[str, Any]], None] | None = None,
    on_checkpoint: Callable[[Path], None] | None = None,
    sample_prompts: list[list[dict[str, Any]]] | None = None,
    sample_max_new_tokens: int = 512,
    sample_thinking: bool = False,
) -> SftResult:
    started = time.monotonic()
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_root = run_dir / CHECKPOINT_DIR
        kwargs = sft_config_kwargs(args, run_dir)
        if kwargs.get("bf16") and not torch.cuda.is_available():
            logger.warning("no GPU visible; training in float32 instead of bf16")
            kwargs["bf16"] = False
        config = SFTConfig(**kwargs)

        init = _model_init_kwargs(model_init)
        tokenizer = AutoTokenizer.from_pretrained(
            str(student), trust_remote_code=bool(init.get("trust_remote_code", False))
        )
        model = AutoModelForCausalLM.from_pretrained(str(student), **init)
        peft = lora_config(lora)
        dataset = load_dataset("json", data_files=str(sft_path), split="train")

        samples_per_step = int(kwargs["per_device_train_batch_size"]) * int(
            kwargs["gradient_accumulation_steps"]
        )
        writer = MetricsWriter(
            run_dir / METRICS_FILE,
            samples_per_step=samples_per_step,
            on_row=on_metrics,
            peak_memory=cuda_peak_memory_gb,
        )
        trainer = SFTTrainer(
            model=model,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft,
            callbacks=[_hooks(writer, cancellation, checkpoint_root, on_checkpoint)],
        )
        checkpoint = latest_checkpoint(checkpoint_root) if resume else None
        if checkpoint is not None:
            logger.info("resuming SFT from %s", checkpoint)
        elif resume:
            logger.info("no checkpoint under %s; training from scratch", checkpoint_root)
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

        adapter_dir: Path | None = None
        merged_dir: Path | None = None
        if peft is not None:
            adapter_dir = run_dir / ADAPTER_DIR
            trainer.save_model(str(adapter_dir))
            final_model = trainer.model
            if merge and not cancellation.requested:
                merged_dir = run_dir / MERGED_DIR
                final_model = trainer.model.merge_and_unload()
                final_model.save_pretrained(str(merged_dir))
                tokenizer.save_pretrained(str(merged_dir))
        else:
            merged_dir = run_dir / MERGED_DIR
            trainer.save_model(str(merged_dir))
            final_model = trainer.model

        samples: list[str] = []
        if sample_prompts and not cancellation.requested:
            samples = generate_samples(
                final_model,
                tokenizer,
                sample_prompts,
                sample_max_new_tokens,
                thinking=sample_thinking,
            )

        return SftResult(
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            steps=int(trainer.state.global_step),
            final_loss=writer.final_loss,
            peak_memory_gb=cuda_peak_memory_gb(),
            seconds=round(time.monotonic() - started, 3),
            samples=samples,
        )
    except DistillRunError:
        raise
    except ImportError as exc:
        raise EngineError(f"{exc}; install the distill extra: refina[distill]") from exc
    except Exception as exc:
        logger.exception("SFT training failed")
        raise classify(exc) from exc
