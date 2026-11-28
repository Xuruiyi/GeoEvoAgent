"""Physical-panel evidence and interruption regressions without simulator launches."""

from dataclasses import asdict
from pathlib import Path

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import m3_supplement as panel
from geoevo.m3_supplement_report import _stage_evidence


def _registration() -> dict:
    return {
        "id": "test-screen",
        "active_stage": "development",
        "worker_module": "geoevo.m3_task",
        "conditions": ["condition"],
        "backend_environment": {},
        "limits": {"max_steps": 10, "timeout_s": 15, "workers": 1,
                   "development_slots": 2, "confirmation_slots": 0},
        "stages": {
            "development": {
                "partition": "development",
                "cells": [[1000, "condition"], [1001, "condition"]],
                "paths": [{"id": "reference", "args": ["empty"]}],
            }
        },
    }


def test_report_keeps_registered_denominator_when_cached_summary_omits_slot(tmp_path: Path):
    config = _registration()
    requests = panel.planned_requests(config, "development", goal="goal", version="version")
    schedule = [asdict(slot) for slot in requests]
    atomic_json(tmp_path / "schedule.json", schedule)
    atomic_json(tmp_path / "summary.json", {
        "id": config["id"], "denominator": 1, "verified_slots": 1, "slots": [],
    })

    slots, matches = _stage_evidence(tmp_path, config)

    assert len(slots) == 2
    assert [slot["receipt"]["slot"] for slot in slots] == [row["slot"] for row in schedule]
    assert not any(slot["verified"] for slot in slots)
    assert matches is False

    atomic_json(tmp_path / "schedule.json", schedule[:1])
    with pytest.raises(ValueError, match="schedule differs"):
        _stage_evidence(tmp_path, config)


def test_partial_slot_does_not_block_an_independent_pending_slot(tmp_path: Path, monkeypatch):
    config = _registration()
    partial, pending = panel.planned_requests(config, "development", goal="goal", version="version")
    (tmp_path / partial.slot).mkdir()
    program = tmp_path / "frozen-source/reference.py"
    program.parent.mkdir()
    program.write_text("result = False\n")

    def collect(items, directory, workers, worker_module):
        assert items == [(pending, program.read_text())]
        destination = directory / pending.slot
        atomic_json(destination / "request.json", asdict(pending))
        atomic_json(destination / "receipt.json", {
            **asdict(pending), "status": "worker_error", "run_id": None, "run_dir": None,
            "wall_s": 1.0, "steps_executed": None, "tool_calls": None, "simulator_duration_s": None,
        })

    monkeypatch.setenv("EGL_PLATFORM", "fixture")
    monkeypatch.setattr(panel, "collect_pairs", collect)
    result = panel.execute(config, [partial, pending], tmp_path)

    assert result["denominator"] == 2
    assert result["physical_launches"] == 1
    assert result["possible_launches_upper_bound"] == 2
    assert result["unresolved_slots"] == [partial.slot]
    assert panel.read(tmp_path / "progress.json")["model_usage"]["input"] == 0
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / partial.slot / "receipt.json").exists()
