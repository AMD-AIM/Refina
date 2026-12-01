"""Stage and progress events parsed by the service layer."""

from __future__ import annotations

import pytest

from refina import events


def test_stages_are_the_four_pipeline_stages():
    assert events.STAGES == ("downloading", "generating", "training", "uploading")


def test_progress_event_round_trips(emitted_events):
    events.progress("generating", done=10, total=200)
    (payload,) = emitted_events
    time = payload.pop("time")
    assert time.endswith("Z")
    assert payload == {"event": "progress", "stage": "generating", "done": 10, "total": 200}


def test_progress_rejects_unknown_stage():
    with pytest.raises(ValueError, match="unknown stage"):
        events.progress("cooking", done=1)
