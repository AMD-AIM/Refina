"""TRL SFT stage: pure helpers everywhere, a tiny real model where trl/peft are installed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from refina.engines.trl_sft import (
    LORA_DEFAULTS,
    MetricsWriter,
    _model_init_kwargs,
    sft_config_kwargs,
)
from refina.signals import Cancellation

TRAIN_ARGS = {
    "max_steps": 2,
    "bf16": False,
    "gradient_checkpointing": False,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "save_steps": 1,
}
TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def test_sft_config_kwargs_fill_defaults_and_paths(tmp_path):
    kwargs = sft_config_kwargs({}, tmp_path)
    assert kwargs["output_dir"] == str(tmp_path / "checkpoints")
    assert kwargs["per_device_train_batch_size"] == 4
    assert kwargs["gradient_accumulation_steps"] == 4
    assert kwargs["learning_rate"] == 1e-4
    assert kwargs["max_length"] == 2048
    assert kwargs["completion_only_loss"] is True
    assert kwargs["report_to"] == "none"
    assert sft_config_kwargs({"learning_rate": 2e-4}, tmp_path)["learning_rate"] == 2e-4


def test_metrics_writer_writes_one_row_per_loss_log(tmp_path):
    ticks = iter([0.0, 2.0])
    seen: list[dict] = []
    path = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(path, samples_per_step=16, on_row=seen.append, clock=lambda: next(ticks))
    row = writer.record(1, 0.1, {"loss": 2.5, "learning_rate": 1e-4, "grad_norm": 0.7})
    assert row is not None
    assert row["samples_per_second"] == 8.0
    assert row["time"] == 2.0
    assert set(row) == {
        "step",
        "epoch",
        "loss",
        "learning_rate",
        "grad_norm",
        "samples_per_second",
        "peak_memory_gb",
        "time",
    }
    assert writer.final_loss == 2.5
    assert seen == [row]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [row]


def test_metrics_writer_ignores_summary_log(tmp_path):
    path = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(path, samples_per_step=1, clock=lambda: 0.0)
    assert writer.record(2, 1.0, {"train_runtime": 10, "train_loss": 2.0}) is None
    assert not path.exists() or path.read_text() == ""
    assert writer.final_loss is None


def test_lora_config_defaults():
    pytest.importorskip("peft")
    from refina.engines.trl_sft import lora_config

    config = lora_config(dict(LORA_DEFAULTS))
    assert config.r == 16
    assert config.lora_alpha == 32
    assert config.lora_dropout == 0.05
    assert set(config.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert lora_config({"enabled": False}) is None


@pytest.mark.parametrize("thinking", [False, True])
def test_generate_samples_sets_enable_thinking(thinking):
    torch = pytest.importorskip("torch")
    from refina.engines.trl_sft import generate_samples

    class Encoded(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __init__(self) -> None:
            self.template_kwargs: list[dict] = []

        def apply_chat_template(self, messages, **kwargs):
            self.template_kwargs.append(kwargs)
            return "prompt"

        def __call__(self, text, **kwargs):
            return Encoded(input_ids=torch.tensor([[1, 2]]))

        def decode(self, tokens, **kwargs):
            return " ".join(str(int(t)) for t in tokens)

    class Model:
        device = "cpu"

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 7]])

    tokenizer = Tokenizer()
    samples = generate_samples(
        Model(), tokenizer, [[{"role": "user", "content": "q"}]], 4, thinking=thinking
    )
    assert samples == ["7"]
    assert tokenizer.template_kwargs[0]["enable_thinking"] is thinking


@pytest.fixture
def tiny_model(tmp_path: Path) -> Path:
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config

    words = ["<pad>", "<unk>", "<eos>", "<|", "|>", "user", "assistant", "q", "a"]
    words += [str(i) for i in range(10)]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )
    tokenizer.chat_template = TEMPLATE
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
    )
    target = tmp_path / "tiny"
    AutoModelForCausalLM.from_config(config).save_pretrained(target)
    tokenizer.save_pretrained(target)
    return target


def test_model_init_kwargs_disables_hub_kernels_by_default(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # must not need torch
    source: dict = {}
    assert _model_init_kwargs(source)["use_kernels"] is False
    assert _model_init_kwargs({"use_kernels": None})["use_kernels"] is False
    assert source == {}


def test_model_init_kwargs_keeps_explicit_use_kernels():
    assert _model_init_kwargs({"use_kernels": True})["use_kernels"] is True
    assert _model_init_kwargs({"use_kernels": False})["use_kernels"] is False


def test_model_init_kwargs_converts_dtype_string():
    torch = pytest.importorskip("torch")
    kwargs = _model_init_kwargs({"torch_dtype": "float32", "trust_remote_code": True})
    assert kwargs == {"dtype": torch.float32, "trust_remote_code": True, "use_kernels": False}
    assert _model_init_kwargs({"dtype": "auto"})["dtype"] == "auto"


def test_tiny_model_loads_without_hub_kernels(tiny_model, monkeypatch):
    from transformers import AutoModelForCausalLM

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    model = AutoModelForCausalLM.from_pretrained(str(tiny_model), **_model_init_kwargs({}))
    assert model.use_kernels is False


def _sft_file(tmp_path: Path) -> Path:
    path = tmp_path / "sft.jsonl"
    rows = [
        {
            "prompt": [{"role": "user", "content": f"q {i}"}],
            "completion": [{"role": "assistant", "content": f"a {i}"}],
        }
        for i in range(4)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _train(tiny_model, tmp_path, **overrides):
    from refina.engines.trl_sft import train_sft

    options = {
        "student": tiny_model,
        "sft_path": _sft_file(tmp_path),
        "run_dir": tmp_path / "run",
        "args": dict(TRAIN_ARGS),
        "lora": dict(LORA_DEFAULTS),
        "model_init": {"torch_dtype": "float32"},
        "merge": False,
        "resume": False,
        "cancellation": Cancellation(),
    }
    options.update(overrides)
    return train_sft(**options)


def test_train_sft_tiny_model_writes_adapter_metrics_and_merged(tiny_model, tmp_path):
    rows: list[dict] = []
    checkpoints: list[Path] = []
    prompts = [[{"role": "user", "content": "q 1"}], [{"role": "user", "content": "q 2"}]]
    result = _train(
        tiny_model,
        tmp_path,
        merge=True,
        on_metrics=rows.append,
        on_checkpoint=checkpoints.append,
        sample_prompts=prompts,
        sample_max_new_tokens=4,
    )
    run = tmp_path / "run"
    assert (run / "adapter" / "adapter_config.json").is_file()
    assert (run / "merged" / "config.json").is_file()
    assert result.adapter_dir == run / "adapter"
    assert result.merged_dir == run / "merged"
    assert result.steps == 2
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 2
    assert [r["step"] for r in rows] == [1, 2]
    assert result.final_loss == rows[-1]["loss"]
    assert [p.name for p in checkpoints] == ["checkpoint-1", "checkpoint-2"]
    assert len(result.samples) == 2


def test_train_sft_resume_continues_from_checkpoint(tiny_model, tmp_path):
    _train(tiny_model, tmp_path)
    result = _train(tiny_model, tmp_path, args={**TRAIN_ARGS, "max_steps": 3}, resume=True)
    assert result.steps == 3


def test_cancellation_stops_at_step_boundary_and_saves_adapter(tiny_model, tmp_path):
    cancellation = Cancellation()
    cancellation.request()
    result = _train(tiny_model, tmp_path, cancellation=cancellation)
    assert result.steps == 1
    assert any((tmp_path / "run" / "adapter").iterdir())
