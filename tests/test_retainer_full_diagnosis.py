import json

import numpy as np

from geoevo.retainer_full_diagnosis import (
    _first_failure,
    _pickup_closures,
    _pregrasp_binding,
    _unload_attribution,
    _unload_boundaries,
)


def _sample(step, travel=.070):
    return {"step": step, "travel_m": travel, "minimum_travel_m": travel, "supported": True,
            "grasped": False, "carrier_contact": False, "payload_contact": False}


def _failure(phase, reason, *, readout=None, command=None, contact=None, gripper=(), opening_loss=None):
    samples = [_sample(step, .059 if step == opening_loss else .070) for step in range(11)]
    score = {"held_open_step": 1, "unloaded_step": 1, "predecessor_met": True, "lift_step": None,
             "process_violations": []}
    row = {"success": False, "steps": 10, "native_score": score, "failed_phase": phase,
           "failure_reason": reason, "termination": "program_error", "assignment": {"max_steps": 1100}}
    actions = [command] if command else []
    physics = ([{"first_step": command["first_step"], "payload_contact_steps": [contact],
                 "carrier_contact_steps": []}] if contact is not None else [])
    report = {"public": {"commands": actions, "reads": [readout] if readout else [],
                         "handoff": {"ready_step": 5}, "opening_measurements": [readout] if readout else [],
                         "unload_boundaries": [], "unload_visibility": None},
              "host": {"bilateral_grasp": None, "successor_command_physics": physics,
                       "pickup_closures": _pickup_closures(gripper, 3)},
              "terminal": {"failure_stage": "original_score_reason"}, "timing": None}
    return _first_failure(row, report, samples, actions)


def test_first_failure_uses_pregrasp_residual_before_later_retreat_loses_opening():
    motion = {"phase": "pickup_pregrasp", "first_step": 4, "last_step": 6,
              "hand_error_m": .0007, "wrist_error_rad": .249, "wrist_tolerance_rad": .23}
    failed = _failure("pickup_pregrasp", "joint_tracking_grasp_pose_unreached", command=motion, opening_loss=7)
    assert failed["category"] == "wrist_pose_unreached"
    assert failed["step"] == 6
    assert failed["action"]["hand_error_m"] == .0007


def test_descent_contact_and_real_opening_loss_are_ordered_by_native_steps():
    motion = {"phase": "pickup_descend", "first_step": 4, "last_step": 8}
    failed = _failure("pickup_descend", "joint_tracking_target_unreached", command=motion, contact=6, opening_loss=7)
    assert failed["category"] == "descent_contact"
    assert failed["step"] == 6
    assert failed["pickup_grasp_attempted"] is False

    failed = _failure("pickup_descend", "joint_tracking_target_unreached", command=motion, contact=6, opening_loss=5)
    assert failed["category"] == "native_opening_lost"
    assert failed["step"] == 5
    assert failed["action"] == motion


def test_public_opening_guard_distinguishes_native_opening_loss():
    readout = {"id": "pickup_handoff", "step": 5, "opening_m": .063}
    failed = _failure("pickup_handoff", "not_ready", readout=readout)
    assert failed["category"] == "public_opening_outside_guard"
    assert failed["public_readout"] == readout
    assert failed["native"]["travel_m"] == .070


def test_unload_geometry_conflict_is_distinct_from_missing_readout():
    conflict = _failure("opening_clear_B", "unload_public_geometry_conflict")
    missing = _failure("opening_clear_B", "unload_opening_unobserved")

    assert conflict["category"] == "public_unload_geometry_conflict"
    assert missing["category"] == "unload_read_unavailable"


def test_unload_attribution_keeps_an_in_guard_alternative_separate_from_the_selection():
    stamp = 16.35
    top, side = "agentview", "retainer_sideview"
    reading = {
        "step": 327, "timestamp_s": stamp, "frame_id": "opening_unload_first_B",
        "opening_camera": None, "invalid_reason": "geometry_disagreement",
        "camera_candidates": {
            top: {"timestamp_s": stamp, "opening_m": None, "invalid_reason": "geometry_disagreement"},
            side: {"timestamp_s": stamp, "opening_m": .095, "invalid_reason": None,
                   "tab_m": [.64, -.05, -.01], "payload_m": [.61, .03, -.05]},
        },
    }
    observation = {
        "timestamp_s": stamp,
        "robot_state": {"timestamp_s": stamp, "base_frame": "robot0_base",
                        "end_effector_poses": {"primary": {"frame": "robot0_base"}}},
        "cameras": {
            name: {"timestamp_s": stamp, "frame": f"camera/{name}", "camera_pose": {"frame": "robot0_base"}}
            for name in (top, side)
        },
    }
    result = _unload_attribution(reading, observation, _sample(327, .098), None)
    assert result["public_readout"]["views"][top]["invalid_reason"] == "geometry_disagreement"
    assert result["public_readout"]["same_tick_in_guard"] == [side]
    assert result["native_snapshot"]["opening_above_minimum"]
    assert result["native_snapshot"]["payload_supported"]
    assert result["policy_selection"] == {
        "selected_camera": None, "consumed": False, "rejection": "geometry_disagreement",
        "same_tick_alternatives": [side],
    }

    observation["cameras"][side]["timestamp_s"] -= .05
    native = _sample(327, .059)
    native["carrier_contact"] = True
    result = _unload_attribution(reading, observation, native, None)
    assert result["public_readout"]["views"][side]["signed_error_m"] is None
    assert result["public_readout"]["same_tick_in_guard"] == []
    assert not result["native_snapshot"]["opening_above_minimum"]
    assert result["native_snapshot"]["carrier_contact"]
    assert result["policy_selection"]["same_tick_alternatives"] == []


def test_missing_bilateral_grasp_requires_a_close_after_ingress():
    initial_close = {"name": "close_gripper", "begin_step": 0, "end_step": 1}
    opened = {"name": "set_grippers", "begin_step": 5, "end_step": 6, "command": {"args": [{"primary": 1.0}]}}
    closed = {"name": "close_gripper", "begin_step": 7, "end_step": 8, "last_step": 8}
    skipped = _failure("pickup_lift", "public_lift_unconfirmed", gripper=[initial_close, opened])
    assert skipped["category"] == "original_score_reason"
    failed = _failure("pickup_lift", "public_lift_unconfirmed", gripper=[initial_close, opened, closed])
    assert failed["category"] == "bilateral_grasp_missing"
    assert failed["action"] == closed
    assert failed["step"] == 8


def test_unload_retest_binds_observations_actual_retreat_and_opening(tmp_path):
    first = {"id": "opening_unload_first", "frame_id": "opening_unload_first_B", "step": 2, "opening_m": None,
             "camera_candidates": {"agentview": {},
             "retainer_sideview": {}}}
    retest = {**first, "id": "opening_unload_retest", "frame_id": "opening_unload_retest_B", "step": 4,
              "opening_m": .065}
    samples = [_sample(step, .072 - step * .001) for step in range(5)]
    commands = [{"phase": "opening_unload_retest", "first_step": 3, "last_step": 4,
                 "segments": [{"call": "trace/calls/call-000002-move-to-joints"}]}]
    trace = tmp_path / "trace"
    event = {"event": "span_end", "name": "move_to_joints", "span_id": "span-000002", "duration_s": .15}
    for index, step in ((1, 2), (3, 4)):
        path = trace / "calls" / f"call-{index:06d}-get-observation"
        path.mkdir(parents=True)
        data = {"timestamp_s": step / 20, "cameras": first["camera_candidates"],
                "robot_state": {"joint_positions": {"primary": {"$array_inline": [0] * 6 + [1.8]}}}}
        (path / "output.json").write_text(json.dumps(data))
    (trace / "events.jsonl").write_text(json.dumps(event) + "\n")
    extent = {"public_entry_frames": "episode/public-entry.npz", "public_policy_diagnostics": {
        "unload_boundaries": [{"candidate": "B", "first": first, "consumed_readout": retest["frame_id"]}],
    }}
    (tmp_path / "episode").mkdir()
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    np.savez(tmp_path / extent["public_entry_frames"], opening_unload_first_B_agentview_rgb=pixels,
             opening_unload_retest_B_retainer_sideview_rgb=pixels)

    boundary, = _unload_boundaries(tmp_path, extent, [first, retest], commands, samples)

    assert boundary["first"]["observation_trace"].endswith("000001-get-observation/output.json")
    assert boundary["retest"]["observation_trace"].endswith("000003-get-observation/output.json")
    assert boundary["first"]["rgbd_frame_keys"] == ["opening_unload_first_B_agentview_rgb"]
    assert boundary["retest"]["rgbd_frame_keys"] == ["opening_unload_retest_B_retainer_sideview_rgb"]
    assert boundary["consumed_readout"] == retest["frame_id"]
    assert boundary["first"]["robot_wrist_rad"] == 1.8
    assert boundary["retest"]["host"] == samples[4]
    assert boundary["retest_elapsed_steps"] == 2
    assert boundary["retest_elapsed_simulator_s"] == .1
    assert boundary["retreat_tool_wall_s"] == .15
    assert round(boundary["native_opening_change_m"], 3) == -.002
    assert boundary["public_opening_change_m"] is None


def test_pregrasp_report_preserves_the_selected_same_camera_comparison(tmp_path):
    handoff = {"step": 1, "opening_camera": "agentview", "payload_m": [.57, .02, -.049]}
    same_view_delta = [-.002, .003, 0.]
    current = {"id": "pickup_pregrasp_remeasure", "step": 2, "opening_camera": "retainer_sideview",
               "payload_m": [.56, .05, -.045], "camera_candidates": {
                   "retainer_sideview": {"delta_from_handoff_m": same_view_delta},
               }}
    final = {"contact_sample_columns": ["step", "cube_x_m", "cube_y_m", "cube_z_m"],
             "contact_samples": [[1, .57, .02, .91], [2, .568, .02, .91]]}
    path = "rgbd.npz"
    np.savez(tmp_path / path, pickup_pregrasp_views_retainer_sideview_pose=np.eye(4), other_camera_pose=np.eye(4))

    report = _pregrasp_binding(tmp_path, {"public_entry_frames": path}, [current], handoff, final,
                               [_sample(step) for step in range(3)])

    assert report["selected_same_view_payload_change_base_m"] == same_view_delta
    assert report["public_payload_change_base_m"][1] > .02
    assert report["native_payload_change_world_m"][1] == 0
    assert report["rgbd_frame_keys"] == ["pickup_pregrasp_views_retainer_sideview_pose"]
