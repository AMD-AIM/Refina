"""``refina distill``: short flags and project/name run directories over ``--engine distill``.

The rewrite happens before anything else, so a relaunch into the engine
environment sees the same argv, including the run id it fixed.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from .context import generate_run_id
from .errors import UsageError
from .rundir import default_runs_root

ALIASES: Final = {
    "--teacher": "--teacher-model-id",
    "--data": "--input",
    "--epochs": "--num-train-epochs",
}
DEFAULT_PROJECT: Final = "refina"

_HUB_ID = re.compile(r"^[A-Za-z0-9_][\w.-]*/[\w.-]+$")


def resolve_run_id(explicit: str | None, env: Mapping[str, str]) -> str:
    for value in (explicit, env.get("REFINA_RUN_ID"), env.get("INSTANCE_ID"), env.get("RUN_ID")):
        if value:
            return value
    return generate_run_id()


def hub_model_uri(value: str) -> str:
    """Treat a bare ``org/name`` that is not a local path as a Hugging Face model id."""
    if "://" in value or Path(value).expanduser().exists() or not _HUB_ID.match(value):
        return value
    return f"hf://{value}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refina distill",
        description="Distill an API teacher into a local student with TRL SFT.",
        epilog="Every other flag is passed through; see `refina --engine distill --help`.",
    )
    parser.add_argument("--teacher", help="Teacher model id on the API (TEACHER_MODEL_ID).")
    parser.add_argument("--student", help="Student weights: local path, org/name, hf:// or ms://.")
    parser.add_argument("--data", help="Seed prompts: local JSONL or a dataset URI.")
    parser.add_argument("--epochs", help="Training epochs (default: 1).")
    parser.add_argument("--project", help=f"Project folder (default: {DEFAULT_PROJECT}).")
    parser.add_argument("--name", help="Run name (default: the run id).")
    parser.add_argument(
        "--run-id", help="Run id (default: REFINA_RUN_ID, INSTANCE_ID, RUN_ID or generated)."
    )
    parser.add_argument("--output", help="Run directory (default: <runs>/<project>/<name>).")
    parser.add_argument(
        "--resume", action="store_true", help="Continue the run directory named by --name."
    )
    return parser


def distill_argv(argv: Sequence[str], env: Mapping[str, str]) -> list[str]:
    known, rest = _parser().parse_known_args(list(argv))
    if known.resume and not known.name and not known.output:
        raise UsageError("--resume needs --name (or --output) to find the run directory")
    run_id = resolve_run_id(known.run_id, env)
    output = known.output or str(
        default_runs_root(env) / (known.project or DEFAULT_PROJECT) / (known.name or run_id)
    )

    out = ["--engine", "distill"]
    if known.teacher is not None:
        out += [ALIASES["--teacher"], known.teacher]
    if known.student is not None:
        out += ["--student", hub_model_uri(known.student)]
    if known.data is not None:
        out += [ALIASES["--data"], known.data]
    if known.epochs is not None:
        out += [ALIASES["--epochs"], known.epochs]
    if known.project is not None:
        out += ["--project", known.project]
    if known.name is not None:
        out += ["--name", known.name]
    if known.resume:
        out.append("--resume")
    return [*out, "--run-id", run_id, "--output", output, *rest]
