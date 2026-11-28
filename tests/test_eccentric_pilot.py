"""Targeted tests for eccentric-payload schedule, compiled correction and scoring."""

from dataclasses import asdict

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import eccentric_pilot as pilot
from geoevo import eccentric_report as report
from geoevo import eccentric_task as task
from geoevo import frozen_run
from geoevo.m3_supplement import planned_requests, read, register


def _requests(phase, revision=None):
    stage, panel = pilot.phase_config(read(pilot.CONFIG), phase, revision)
    return planned_requests(panel, stage, goal=task.GOAL, version=task.VERSION)


def test_shared_correction_preserves_assignments_and_caps():
    config = read(pilot.CONFIG)
    seeds = {}
    for phase in pilot.PHASES:
        expected = _requests(phase)
        assert len(expected) == config["physical_allocation"][phase]
        seeds[phase] = {x.seed for x in expected}
        if phase != "reference":
            for revision in ("public-v2", "public-v3", "public-v4", "public-v5"):
                assert [asdict(x) for x in _requests(phase, revision)] == [asdict(x) for x in expected]
    assert sum(map(len, seeds.values())) == len(set().union(*seeds.values()))


def test_archived_harness_adapter_restores_from_its_snapshot(tmp_path):
    stage, spec = pilot.phase_config(read(pilot.CONFIG), "diagnostics", "public-v5")
    register(spec, stage, tmp_path)
    adapter = tmp_path / "frozen-source/cap_harness.robosuite.adapter.py"
    with adapter.open("a") as stream:
        stream.write("\n# Distinguish this archived adapter from its installed version.\n")
    assert frozen_run.restore(tmp_path) == 0


def test_terminal_scoring_rejects_misbound_hidden_mass_and_false_success(tmp_path):
    receipt = {"condition": task.CONDITIONS[0]}
    host = {"condition": task.CONDITIONS[0], "mass_kg": task.MASS_KG,
            "com_body_m": (task.COM_OFFSET_M, 0, 0)}
    pair = {"host_evaluation": {"final": host, "endpoint_success": True}}
    with pytest.raises(ValueError, match="center of mass"):
        report._score(tmp_path, pair, receipt)
    host.update(com_body_m=(-task.COM_OFFSET_M, 0, 0), lift_native=None)
    with pytest.raises(ValueError, match="scoring rule"):
        report._score(tmp_path, pair, receipt)


def test_truncated_schedule_does_not_shrink_review(tmp_path):
    stage, config = pilot.phase_config(read(pilot.CONFIG), "diagnostics")
    panel = tmp_path / "eccentric/diagnostics"
    atomic_json(panel / "registration.json", {**config, "active_stage": stage})
    atomic_json(panel / "schedule.json", [asdict(r) for r in _requests("diagnostics")][:-1])
    with pytest.raises(ValueError, match="frozen diagnostics schedule"):
        pilot.phase_requests(tmp_path, "diagnostics")


def test_native_stability_resets_after_hand_contact():
    host = {
        "sample_columns": ["step", "on_pad", "hand_contact", "x_m", "y_m", "speed_mps", "tilt_rad"],
        "samples": [[i, True, i == 3, 0, 0, 0, 0] for i in range(1, 7)],
        "pad_xy_m": [0, 0], "lift_native": [1, 1], "stable_ticks": 3,
    }
    report._check_stable_ticks(host, 6)
    with pytest.raises(ValueError, match="placement duration"):
        report._check_stable_ticks({**host, "stable_ticks": 5}, 6)
