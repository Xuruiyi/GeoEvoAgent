"""Offline dispatch and settlement checks for the gate-access wave boundaries."""

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import gate_access_program as program
from geoevo import open_budget


def test_diagnostic_cannot_substitute_the_opposite_first_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "status", lambda root: {})
    panel = tmp_path / "g"
    atomic_json(panel / "g0/decision.json", {"g1_admitted": True, "version": "fixture"})
    atomic_json(panel / "development-entry/task-quality.json",
                {"verified": 8, "disposition": "closed_entry_insufficient"})
    atomic_json(panel / "development-diagnostic/registration.json", {"waves": [
        {"id": 1, "layout": 1, "registered_denominator": 2, "direction": 1},
    ]})
    atomic_json(tmp_path / open_budget.CONFIG, {"gate_partitions": {"g_entry": [1, 2]}})
    config = {
        "diagnostic_wave": 1, "decision_question": "Test positive red travel", "version": "fixture",
        "limits": {"max_steps": 800, "timeout_s": 200},
        "stages": {"development-entry": {"cells": [[1, "linked"], [1, "reversed"]],
                                         "paths": [{"id": "empty-back_first", "args": ["empty", "back_first"],
                                                    "kwargs": {"entry_check": True}}]}},
    }
    atomic_json(tmp_path / "wave.json", config)
    with pytest.raises(ValueError, match="first directions"):
        program.run_g_entry(tmp_path, tmp_path / "wave.json", diagnostic=1)
    assert not (panel / "development-diagnostic/timing-1").exists()


def test_inactive_label_cannot_zero_actual_learning_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "status", lambda root: {"unresolved_attempts": 0})
    atomic_json(tmp_path / open_budget.CONFIG, {})
    for path in ("f/disposition.json", "g/disposition.json"):
        atomic_json(tmp_path / path, {})
    atomic_json(tmp_path / "j/report.json", {"inflight": 0, "unknown": 0, "real_actor_entries": 0,
                                            "real_model_usage": {"input": 0, "output": 0}})
    atomic_json(tmp_path / "learning/report.json", {"status": "not_activated", "experiment_actor_entries": 1})
    atomic_json(tmp_path / "m2/report.json", {"status": "regression_trigger_not_met"})
    with pytest.raises(ValueError, match="receipt reconciliation"):
        program.settle(tmp_path)
    assert not (tmp_path / "budget.json").exists()
