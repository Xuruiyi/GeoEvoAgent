"""Offline checks for the seen-layout initial-path supplement."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from geoevo import gate_access_f as f


def test_f_denominator_and_registered_order(tmp_path):
    config = f.read(f.CONFIG)
    plan = f._plan(config)
    f.a._save(tmp_path / "registration.json", config)
    f.a._save(tmp_path / "schedule.json", [asdict(row) for row in plan])
    assert [row.seed for row in f.requests(tmp_path)] == list(f.SEEDS)
    assert f.next_slot(tmp_path) == plan[0].slot

    first = tmp_path / plan[0].slot
    first.mkdir()
    assert f.next_slot(tmp_path) is None
    f.a._save(first / "receipt.json", {"status": "wall_timeout"})
    assert f.next_slot(tmp_path) == plan[1].slot

    with pytest.raises(ValueError, match="exactly the four"):
        f._plan({**config, "handled_layouts": config["handled_layouts"][:-1]})


def _native(qpos: float, run_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        row={"run_id": run_id, "condition": "button-high", "goal": "open_press",
             "seed": 39101, "version": "slider-spring-button-v6", "repeat": 1,
             "max_steps": 500, "timeout_s": 150, "invalid_sensor": False},
        steps=[{"action": [qpos], "step_index": 1, "simulator_time_s": 0.05,
                "ok": True, "terminated": False, "truncated": False}],
        program=run_id.encode(),
        pair={"host_evaluation": {}},
    )


def _row(run_id: str) -> dict:
    return {
        "seed": 39101, "q": "nudge", "u": "waypoints", "receipt": f"{run_id}/receipt.json",
        "run_id": run_id, "status": "pass",
        "cost": {"steps_executed": 1, "tool_calls": 1}, "constraints": [],
        "score": {"first_button_contact": {"step": 1, "time_s": 0.025}},
    }


def test_equal_cost_with_different_native_vectors_is_distinct(monkeypatch):
    runs = {"initial": _native(0.4, "initial"), "archive": _native(0.7, "archive")}
    monkeypatch.setattr(f, "load_native", lambda case: runs[case.name])
    monkeypatch.setattr(f, "matching_fields", lambda *_: {"public_entry_and_prefix": True})
    monkeypatch.setattr(f, "_logical_runtime", lambda _: True)
    monkeypatch.setattr(f.a, "_matched_entry", lambda *_: True)

    pair = f._match_pair(_row("initial"), _row("archive"))
    assert pair["state"] == "same_total_steps_and_calls_different_execution"
    assert pair["actions"]["first_different_action_step"] == 1
    assert pair["observed"] == 1

    runs["archive"] = _native(0.4, "archive")
    pair = f._match_pair(_row("initial"), _row("archive"))
    assert pair["state"] == "same_actions_and_step_timing"
    assert not pair["actions"]["same_program_bytes"]
    assert pair["actions"]["same_action_vectors"]
    assert pair["actions"]["same_timing_and_step_status"]


def test_missing_matched_native_entry_remains_unknown(monkeypatch):
    runs = {"initial": _native(0.4, "initial"), "archive": _native(0.4, "archive")}
    monkeypatch.setattr(f, "load_native", lambda case: runs[case.name])
    monkeypatch.setattr(f, "matching_fields", lambda *_: {"public_entry_and_prefix": True})
    monkeypatch.setattr(f, "_logical_runtime", lambda _: True)
    monkeypatch.setattr(f.a, "_matched_entry", lambda *_: False)

    pair = f._match_pair(_row("initial"), _row("archive"))
    assert not pair["entry_checks"]["full_rgbd_calibration_and_native_reset"]
    assert pair["state"] == "unknown"
    assert pair["expected"] == 1
    assert pair["observed"] == 0
    assert "actions" not in pair
