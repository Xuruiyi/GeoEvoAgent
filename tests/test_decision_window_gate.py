"""Offline tests for the signed chute linkage and its shared approach correction."""

import ast
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BallObject
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.tasks import ManipulationTask

from cap_harness.runtime import _ProgramValidator
from geoevo import decision_window_gate_diagnostic as diagnostic
from geoevo import decision_window_gate_policy as policy
from geoevo import decision_window_gate_report as gate_report
from geoevo import decision_window_gate_task as task
from geoevo.m3_supplement import planned_requests


def test_decisions_need_their_own_executed_motion():
    host = {"final": {"native_events": {}, "native_samples": [[0.0, 0.0]] * 3, "step": 3,
                      "sample_columns": ["gate_handle_m", "chute_rad"], "stable_ticks": 0,
                      "hand_clear": False, "physical_violations": {}}}
    choices = [{"next_action": action, "at_s": stamp, "direction": 1}
               for action, stamp in (("set_chute", 0.05), ("release", 0.1))]
    diagnostics = {"decisions": choices, "waypoints": [
        {"phase": "release_push", "end_s": 0.15, "target_m": [0, 0, 0]},
    ]}
    rows = gate_report._host_and_choices(host, diagnostics)["choices_with_next_action"]
    assert [row["next_action"] for row in rows] == ["release"]
    choices.append({"next_action": "recover_workpiece", "at_s": 0.15, "direction": 0})
    assert not gate_report._host_and_choices(host, diagnostics)["recovery_attempted"]


def test_unfinished_withdrawal_retains_native_loaded_readback():
    host = {
        "final": {
            "native_events": {}, "native_samples": [[0.018, 0.19]], "step": 1,
            "sample_columns": ["gate_handle_m", "chute_rad"], "stable_ticks": 0,
            "hand_clear": False, "physical_violations": {},
        },
    }
    diagnostics = {"push_readouts": [{"phase": "inline", "load_s": 0.05, "clear_s": None}]}
    push = gate_report._host_and_choices(host, diagnostics)["observed_pushes"][0]
    assert push["actual_slide_at_load_m"] == 0.018
    assert push["actual_chute_at_load_rad"] == 0.19
    assert push["actual_slide_after_withdrawal_m"] is None
    assert push["actual_chute_after_withdrawal_rad"] is None


def test_missing_entry_evidence_cannot_establish_coverage(monkeypatch, tmp_path):
    spec = {"id": "fixture", "worker_module": task.WORKER_MODULE, "active_stage": "development-screen"}
    rows = [{"slot": str(i), "seed": 1, "condition": group, "state": "complete",
             "verified": True, "receipt": "receipt.json", "design": ["empty", control]}
            for i, (group, control) in enumerate((g, u) for g in task.CONDITIONS
                                                 for u in ("forward_first", "back_first"))]
    pairs = [{"matched": True, "different_hidden_condition": True}]
    monkeypatch.setattr(gate_report, "_read_panel", lambda path: (spec, rows, pairs))
    result = gate_report.report(tmp_path)
    assert not result["initial_condition_images_identical"]
    assert result["disposition"] == "closed_entry_match_unverified"


def test_setting_that_never_moves_the_handle_cannot_qualify():
    rows = []
    for seed in (1, 2):
        for condition, direction in (("linked", 1), ("reversed", -1)):
            selected = {"next_action": "set_chute", "at_s": 1.0, "direction": direction}
            rows.append({
                "seed": seed, "condition": condition, "design": ["probe_forward", "reference"],
                "state": "complete", "response_m": direction * .02, "actual_choice": selected,
                "readout_precedes_support_departure": True, "native_support_departure_s": 4.0,
                "choices_with_next_action": [{**selected, "actual_end_s": 2.0,
                                              "native_handle_m": direction * .04,
                                              "native_handle_delta_m": direction * .02}],
            })
            rows.append({
                "seed": seed, "condition": condition, "design": ["empty", "strong"],
                "state": "physical_failure", "actual_branch": "other", "recovery_attempted": True,
            })
    assert gate_report._confirm(rows, 0)[0] == "qualified"
    rows[0]["choices_with_next_action"][0]["native_handle_delta_m"] = 0.0
    assert gate_report._confirm(rows, 0)[0] == "closed_insufficient_information"


def native_model(condition, shifted):
    robot = Panda()
    robot.set_base_xpos(robot.base_xpos_offset["table"](task.TABLE_SIZE[0]))
    scene = ManipulationTask(
        TableArena(table_full_size=task.TABLE_SIZE, table_offset=task.TABLE_OFFSET),
        robot,
        BallObject("workpiece", size=[task.RADIUS]),
    )
    task._fixtures(scene, task.layout(39207), task.LINKAGE[condition])
    if shifted:
        diagnostic.shift_interfaces(scene)
    return mujoco.MjModel.from_xml_string(scene.get_xml())


@pytest.mark.parametrize("condition", task.CONDITIONS)
def test_native_groups_preserve_sign_and_physical_outcome_geometry(condition):
    baseline = native_model(condition, False)
    shifted = native_model(condition, True)
    np.testing.assert_array_equal(baseline.eq_data, shifted.eq_data)
    assert shifted.eq_data[:, 1].tolist() == [-1.45, task.LINKAGE[condition]]
    for body in ("gate_handle", "release_handle"):
        np.testing.assert_allclose(
            shifted.body(body).pos - baseline.body(body).pos, [diagnostic.APPROACH_SHIFT_M, 0, 0],
            atol=1e-12, rtol=0,
        )
    for body in ("stopper", "diversion_chute", "workpiece_main"):
        np.testing.assert_array_equal(baseline.body(body).pos, shifted.body(body).pos)
    for geom in ("support_ramp", "chute_floor", "target_floor", "other_floor"):
        np.testing.assert_array_equal(baseline.geom(geom).pos, shifted.geom(geom).pos)
        assert shifted.geom(geom).group[0] == 0
        assert shifted.geom(geom + "_visual").group[0] == 1


@pytest.mark.parametrize("q,u", [
    ("empty", "forward_first"), ("empty", "back_first"),
    ("probe_forward", "forward_first"), ("probe_back", "back_first"),
    ("empty", "strong"), ("probe_forward", "reference"),
])
def test_public_programs_validate_without_worker(q, u):
    kwargs = {"threshold": 0.0} if u == "reference" else {}
    for module in (policy, diagnostic):
        source = module.source_for(q, u, **kwargs)
        assert task.LINKAGE["linked"] == -task.LINKAGE["reversed"]
        assert '"linked"' not in source
        assert '"reversed"' not in source
        tree = ast.parse(source)
        _ProgramValidator().visit(tree)
        compile(tree, "<registered program>", "exec")


def test_screen_and_diagnostic_disjoint_original_denominators():
    root = Path(__file__).resolve().parents[1] / "configs/geoevo"
    screen = json.loads((root / "decision-window-b.json").read_text())
    fixed = json.loads((root / "decision-window-b-diagnostic.json").read_text())
    stages = {stage: planned_requests(screen, stage, goal=task.GOAL, version=task.VERSION)
              for stage in screen["stages"]}
    stage = "development-diagnostic"
    repair = planned_requests(fixed, stage, goal=task.GOAL, version=diagnostic.VERSION)
    assert [len(stages[key]) for key in stages] == [8, 12, 4]
    assert len(repair) == 4
    used = {row.seed for rows in stages.values() for row in rows}
    held = {seed for seed, _ in screen["conditional_independent"]["cells"]}
    assert not (used | held) & {row.seed for row in repair}
    assert all((row.max_steps, row.timeout_s) == (800, 200) for row in repair)
