"""Engine interface.

An engine is a thin adapter: it gets a validated context with local dataset paths
and translates it into one framework call. Argument parsing, URI resolution and
caching all happen outside, so adding an engine touches one module that exports
a ``SPEC`` plus one ``refina.engines`` entry point.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import params as P
from ..context import RunContext
from ..dataset import DatasetSpec
from ..upload import NoneUploader, Uploader
from . import registry


@dataclass
class RunResult:
    artifacts: list[Path] = field(default_factory=list)
    message: str = ""


class Engine(abc.ABC):
    name: str = "engine"
    # True when the engine emits its own stage events after downloading.
    manages_stages: bool = False

    def precheck(self, ctx: RunContext) -> None:  # noqa: B027 - optional hook
        """Checks that must fail before anything is downloaded (keys, remote services)."""

    def uploader(self, ctx: RunContext) -> Uploader:
        """Where status, progress and logs go; built before :meth:`precheck`."""
        return NoneUploader()

    def download_progress(self, ctx: RunContext) -> dict[str, Any] | None:
        """The ``downloading`` progress to report once the datasets are local."""
        return None

    def dataset_specs(self, ctx: RunContext) -> dict[str, DatasetSpec]:
        """Declare which data locations must be resolved before :meth:`run`.

        Override when a location can also arrive through ``--config``; the specs
        are resolved to local paths and handed back via ``ctx.dataset(dest)``.
        """
        return specs_from_params(ctx)

    @abc.abstractmethod
    def preflight(self, ctx: RunContext) -> None:
        """Validate config and reachability. Must be cheap and CPU-only."""

    @abc.abstractmethod
    def run(self, ctx: RunContext) -> RunResult:
        """Execute the work and return what was produced."""


def specs_from_params(ctx: RunContext) -> dict[str, DatasetSpec]:
    specs: dict[str, DatasetSpec] = {}
    for param in P.dataset_params_for(ctx.engine):
        uri = ctx.param(param.dest)
        if uri:
            specs[param.dest] = make_spec(ctx, str(uri))
    return specs


def make_spec(ctx: RunContext, uri: str) -> DatasetSpec:
    return DatasetSpec(
        uri=uri,
        format=ctx.param("dataset_format"),
        revision=ctx.param("dataset_revision"),
        subset=ctx.param("dataset_subset"),
        split=ctx.param("dataset_split", "train"),
        max_samples=ctx.param("dataset_max_samples"),
        shuffle_seed=ctx.param("dataset_shuffle_seed", 42),
        purpose=_dataset_purpose(ctx.engine),
        sha256=ctx.param("dataset_sha256"),
    )


def _dataset_purpose(engine: str) -> str | None:
    spec = registry.specs().get(engine)
    return spec.dataset_purpose if spec else None


def config_dataset(ctx: RunContext) -> str | None:
    """Read a dataset location out of the engine's own config section."""
    section = ctx.config.get("dataset")
    if isinstance(section, str):
        return section
    if isinstance(section, dict):
        value = section.get("path") or section.get("input_path")
        return str(value) if value else None
    return None
