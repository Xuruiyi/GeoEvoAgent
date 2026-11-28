from copy import deepcopy
import json

import numpy as np
import pytest

from geoevo.alignment_observations import read_camera
from geoevo.alignment_score import SCORING_VERSION, evaluate, score


def _fixture(goal):
    datum = [0.01, 0.0, 0.8]
    receiver = [0.01, 0.16, 0.804]
    alignment = {"contact": False, "grasp": False, "supported": True, "receiver_contact": False}
    rows = []
    events = []

    def append(position, yaw, hand_z, **state):
        step = len(rows)
        contact_state = {**alignment, **state}
        rows.append({
            "step": step, "time_s": step / 20, "position_m": position, "yaw_rad": yaw, "up_z": 1.0,
            "linear_speed_m_s": 0.0, "angular_speed_rad_s": 0.0,
            "hand_m": [0.0, 0.0, hand_z], **contact_state,
        })
        if step and any(rows[-2][field] != value for field, value in contact_state.items()):
            events.append({"step": step, "substep": 1, "time_s": (step - 1) / 20 + 0.002, **contact_state})

    append([-0.06, 0.0, 0.823], 0.2, 1.02)
    append([-0.04, 0.0, 0.823], 0.15, 0.82, contact=True)
    for _ in range(4):
        append([0.015, 0.012, 0.823], 0.1, 0.98)
    commands = [{"action": "center", "role": "alignment", "begin_step": 0, "end_step": 5}]
    if goal != "alignment_source":
        append([0.015, 0.012, 0.9], 0.1, 1.03, contact=True, grasp=True, supported=False)
        for _ in range(4):
            append([0.015, 0.157, 0.826], 0.1, 1.01, receiver_contact=True)
        commands.extend([
            {"action": "pickup", "role": "pickup", "begin_step": 5, "end_step": 6},
            {"action": "place", "role": "place", "begin_step": 6, "end_step": 10},
        ])
    layout = {"datum_m": datum, "datum_yaw_rad": 0.0, "receiver_m": receiver, "scoring_version": SCORING_VERSION}
    initial = {**layout, "alignment_samples": rows[:1]}
    final = {**layout, "alignment_samples": rows, "contact_events": events, "violation_events": []}
    result = {"policy_diagnostics": {"commands": commands, "handoff": {"step": 5, "stable": True, "clear": True}}}
    return initial, final, result


@pytest.mark.parametrize("goal", ["alignment_source", "alignment_position", "alignment_yaw"])
def test_native_complete_alignment_and_delivery(goal):
    initial, final, result = _fixture(goal)
    evidence = evaluate(initial, final, result, goal=goal)
    assert evidence["success"]
    assert evidence["native_effect"]["position_error_m"] == pytest.approx(0.013)
    assert evidence["actual_first_contact"]["action"] == "center"
    assert evidence["actual_first_contact"]["step"] == 1
    if goal != "alignment_source":
        assert evidence["successor"]["lift_step"] == 6
        assert evidence["successor"]["placed_and_clear"]


def test_public_handoff_cannot_replace_native_stability_or_lift():
    goal = "alignment_position"
    initial, final, result = _fixture(goal)
    final["alignment_samples"][4]["angular_speed_rad_s"] = 0.16
    outcome = evaluate(initial, final, result, goal=goal)
    assert outcome["failure_reason"] == "alignment_handoff_incomplete"
    assert outcome["native_effect"]["stable"] is False

    initial, final, result = _fixture(goal)
    final["alignment_samples"][6]["grasp"] = False
    outcome = evaluate(initial, final, result, goal=goal)
    assert outcome["failure_reason"] == "receiver_delivery_incomplete"
    assert outcome["successor"]["lift_step"] is None


def test_trajectory_violation_and_missing_native_step():
    goal = "alignment_source"
    initial, final, result = _fixture(goal)
    final["violation_events"] = [{"step": 2, "kind": "workspace_exit"}]
    assert evaluate(initial, final, result, goal=goal)["failure_reason"] == "physical_violation"

    broken = deepcopy(final)
    del broken["alignment_samples"][3]
    with pytest.raises(ValueError, match="native control state"):
        evaluate(initial, broken, result, goal=goal)


def _frame(center_x, center_y, left_y, right_y):
    rgb = np.zeros((340, 300, 3), dtype=np.uint8)
    depth = np.ones((340, 300))
    for x, y, color, z in (
        (89, 53, (240, 240, 0), 1.0),
        (231, 53, (240, 0, 240), 1.0),
        (center_x - 48, center_y + left_y, (240, 0, 0), 1.046),
        (center_x + 48, center_y + right_y, (0, 240, 0), 1.046),
        (160, 310, (0, 0, 240), 1.005),
    ):
        rgb[y - 2:y + 3, x - 2:x + 3] = color
        depth[y - 2:y + 3, x - 2:x + 3] = z
    return rgb, depth


@pytest.mark.parametrize("invalid_depth", [False, True])
def test_score_replays_public_frames_and_preserves_physical_result(tmp_path, invalid_depth):
    goal = "alignment_source"
    initial, final, runtime = _fixture(goal)
    diagnostics = runtime["policy_diagnostics"]
    calibration = np.array([[1000.0, 0, 150.0], [0, 1000.0, 150.0], [0, 0, 1.0]])
    pose = np.eye(4)
    frames = {}
    for phase, step, shape in (("before_q", 0, (94, 150, -10, 10)), ("after_stroke", 5, (164, 162, -5, 5))):
        rgb, depth = _frame(*shape)
        if invalid_depth and phase == "after_stroke":
            depth.fill(0.0)
        prefix = f"{phase}_agentview"
        frames.update({f"{prefix}_{name}": data for name, data in (
            ("rgb", rgb), ("depth_m", depth), ("intrinsics", calibration), ("pose", pose),
        )})
        timestamp = step / 20
        runtime[phase] = {
            "timestamp_s": timestamp, "robot_state": {"base_frame": "robot0_base"},
            "cameras": {"agentview": {"timestamp_s": timestamp, "intrinsics": calibration.tolist()}},
        }
        readout = read_camera(rgb, depth, calibration, pose, frame="robot0_base", timestamp_s=timestamp)
        if phase == "before_q":
            diagnostics["decision"] = {"step": step, "candidate": "center", "readout": readout}
        else:
            diagnostics["handoff"]["readout"] = readout
    (tmp_path / "source").mkdir()
    (tmp_path / "episode").mkdir()
    (tmp_path / "source/program-result.json").write_text(json.dumps({"result": runtime}))
    np.savez_compressed(tmp_path / "episode/public-entry.npz", **frames)
    action_rows = [
        {"step_index": step, "simulator_time_s": step / 20, "action": {"control": step}, "ok": True}
        for step in range(1, 6)
    ]
    action_rows.insert(3, {"step_index": 3, "simulator_time_s": 3 / 20, "action": {"control": -1}, "ok": False})
    (tmp_path / "episode/steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in action_rows))
    pair = {
        "host_evaluation": {"initial": initial, "final": final, "endpoint_success": True},
        "public_entry_frames": "episode/public-entry.npz",
    }
    receipt = {
        "steps_executed": 5, "goal": goal, "program_ok": True, "task_success": True,
        "constraints": [], "run_id": "run-test", "condition": "positive", "seed": 38102,
        "partition": "source_development", "u": "center",
    }
    evidence = score(tmp_path, pair, receipt)
    assert evidence["success"] and evidence["public_information"]["timely"]
    assert evidence["actual_first_contact"]["native_control"] == {"control": 1}
    assert evidence["effect"]["status"] == ("missing_read" if invalid_depth else "observed")
    assert evidence["effect"]["source_compliant"]
    if not invalid_depth:
        assert evidence["effect"]["connected"]
        assert evidence["public_information"]["measurement_error"]["position_m"] < 0.005
