from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geoevo import button_qualification as qualification
from geoevo import button_qualification_policy as policy
from geoevo import button_qualification_score as scoring
from geoevo import m3_task
from geoevo.button_deep_diagnosis import readback
from geoevo.button_proxy_diagnosis import diagnose
from geoevo.decision_window_b3 import _jsonl
from geoevo.decision_window_b3_score import NATIVE, TRACE
from geoevo.m3_supplement import read


def test_panel_preserves_original_i_and_equal_slot_limits():
    rows = qualification._schedule(read(qualification.CONFIG))
    for stage, expected in qualification.SLOTS.items():
        panel = [row for row in rows if row["partition"] == stage]
        assert len(panel) == expected
        for row in panel:
            assert (row["max_steps"], row["timeout_s"], row["q"]) == (500, 150, "nudge")
    assert policy.source_for("I").encode() == qualification.ARCHIVED_I.read_bytes()
    for name in (policy.CALIBRATOR, *policy.PROGRAMS):
        qualification._compile(policy.source_for(name, e_m=.001, b_m=.002))


def test_proxy_panel_freezes_public_estimator_with_original_i():
    config = read(qualification.CONFIG.with_name("button-qualification-batch5.json"))
    rows = qualification._schedule(config)
    assert len(rows) == 28 and {row["version"] for row in rows} == {qualification.PROXY_VERSION}
    for name in (policy.CALIBRATOR, *policy.PROGRAMS):
        qualification._compile(policy.source_for(name, estimator=policy.PUBLIC_PROXY))
    assert policy.source_for("I", estimator=policy.PUBLIC_PROXY).encode() == qualification.ARCHIVED_I.read_bytes()


def test_deep_diagnostic_has_paired_estimators_and_preserves_original_i():
    config = read(qualification.CONFIG.with_name("button-deep-diagnostic-batch6.json"))
    rows = qualification._schedule(config)
    assert len(rows) == 8 and {row["version"] for row in rows} == {qualification.STOP_VERSION}
    for seed in config["layouts"]["diagnostic"]:
        for condition in m3_task.CONDITIONS:
            assert {row["u"] for row in rows if row["seed"] == seed and row["condition"] == condition} == {
                "side", "hand",
            }
    for name in (*policy.DIAGNOSTIC_PROGRAMS, policy.CALIBRATOR, *policy.PROGRAMS):
        qualification._compile(policy.source_for(name, estimator=policy.SIDE_CAP))
    assert policy.source_for("I", estimator=policy.SIDE_CAP).encode() == qualification.ARCHIVED_I.read_bytes()


def test_side_edge_tracks_public_travel_and_rejects_occlusion():
    depth = np.full((128, 128), .16)
    k = np.array([[256., 0., 64.], [0., 256., 64.], [0., 0., 1.]])
    pose = np.array([[1., 0., 0., .58], [0., 0., 1., -.175], [0., -1., 0., -.09], [0., 0., 0., 1.]])

    def visible(rows, columns):
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[rows, columns, 2] = 255
        return policy.side_cap_bottom(rgb, depth, k, pose)

    initial, width = visible(slice(44, 55), slice(46, 82))
    pressed, _ = visible(slice(63, 74), slice(56, 72))
    assert width == 36
    assert initial - pressed == pytest.approx(.011875)
    assert visible(slice(63, 74), slice(56, 60)) == (None, 4)


def test_side_reference_survives_the_actual_approach_to_the_press_decision():
    context = {}
    source = policy.source_for(policy.CALIBRATOR, estimator=policy.SIDE_CAP).split("\nresult = {", 1)[0]
    exec(source, context)
    k = np.array([[256., 0., 64.], [0., 256., 64.], [0., 0., 1.]])
    camera_pose = SimpleNamespace(as_matrix=lambda: np.array([
        [1., 0., 0., .58], [0., 0., 1., -.175], [0., -1., 0., -.09], [0., 0., 0., 1.],
    ]))
    top = (.58, 0., -.076)

    def frame(time_s, row_offset):
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[44 + row_offset:55 + row_offset, 46:82, 2] = 255
        side = SimpleNamespace(timestamp_s=time_s, rgb=rgb, depth_m=np.full((128, 128), .16),
                               intrinsics=k, camera_pose=camera_pose)
        top_view = SimpleNamespace(timestamp_s=time_s, top=top if row_offset == 0 else None)
        cameras = {"buttonside": side, "buttonview": top_view, "agentview": top_view}
        robot = SimpleNamespace(joint_velocities={"primary": [0., .03]}, timestamp_s=time_s)
        return SimpleNamespace(cameras=cameras, robot_state=robot)

    frames = iter((frame(1., 0), frame(1., 0), frame(2., 0), frame(3., 19), frame(3., 19)))
    issued = []
    context.update(
        get_observation=lambda *_args: next(frames),
        visible_top=lambda observation, name: observation.cameras[name].top,
        hand_xyz=lambda *_args: (.58, 0., -.078),
        planar=lambda *_args, **_kwargs: True, move=lambda *_args: True,
        press_at=lambda *_args, **_kwargs: issued.append("press") or True,
        lift_after_press=lambda *_args: issued.append("release") or True,
    )
    report = {"policy_diagnostics": {"button_samples": []}}
    observed_top, reference = context["segmented_approach"](report)
    assert observed_top == top
    assert context["calibration_press"](report, observed_top, reference)
    [sample] = [row for row in report["policy_diagnostics"]["button_samples"] if row["phase"] == "press"]
    assert sample["side_reference_z_m"] == reference["side_edge_z_m"]
    assert sample["estimate_m"] == pytest.approx(.011875)
    assert sample["next"] == "release" and issued == ["press", "release"]


def test_deep_replay_preserves_inverse_order_and_release_boundary():
    result = readback(Path("outputs/v3-batch5/button-qualification").resolve())
    assert result["diagnostic_needed"] and result["contact_decisions_with_visible_top"] == 0
    inverted = result["hard_inverse_order"][-1]
    assert inverted["depth_m"] == .024
    assert inverted["estimate_delta_m"] == pytest.approx(.001588942)
    assert inverted["truth_delta_m"] == pytest.approx(-.000869408)
    high = [row for row in result["runs"] if row["condition"] == "button-high"]
    sample = high[0]["samples"][-1]
    assert sample["native_travel_m"] < .009 <= sample["segment_peak_m"]
    assert sample["downward_stop"]["positive_extra_m"] == 0.


def test_proxy_uses_synchronized_public_state_when_cap_is_hidden():
    context = {}
    src = policy.source_for("calibrator", estimator=policy.PUBLIC_PROXY).split("\nresult = {", 1)[0]
    exec(src, context)
    camera = SimpleNamespace(timestamp_s=16.15)
    robot = SimpleNamespace(joint_velocities={"primary": [0., .03]}, timestamp_s=16.15)
    observation = SimpleNamespace(cameras=dict.fromkeys(policy.CAMERAS, camera), robot_state=robot)
    context.update(get_observation=lambda *_args: observation, visible_top=lambda *_args: None,
                   hand_xyz=lambda *_args: (.58, 0., -.08))
    report = {"policy_diagnostics": {"button_samples": []}}
    reference = {"buttonview": (.58, 0., -.076), "agentview": None}
    views, sample = context["button_sample"](report, "press", reference, .008)
    assert all(value is None for value in views.values())
    assert sample["estimate_source"] == policy.PUBLIC_PROXY and sample["selected_camera"] is None
    assert sample["estimate_m"] == pytest.approx(.010921)
    robot.timestamp_s = 16.10
    _, stale = context["button_sample"](report, "press", reference, .008)
    assert stale["estimate_m"] is None


def test_proxy_diagnosis_uses_signed_original_identities_and_layout_holdout():
    result = diagnose(Path("outputs/v3-batch4/button-qualification").resolve())
    assert result["status"] == "supports_independent_calibration"
    assert len(result["development_native_run_ids"]) == 4
    assert result["timely_synchronized_contact_samples"] == 16
    assert result["visible_contact_samples_by_view"] == {"buttonview": 0, "agentview": 0}
    assert [fold["heldout_samples"] for fold in result["layout_holdout"]] == [8, 8]
    assert result["two_e_plus_archived_b_m"] == pytest.approx(.00132189854)


def test_dispatch_lock_is_visible_without_a_shared_process_namespace(tmp_path):
    assert not qualification._dispatch_in_progress(tmp_path)
    with qualification._stage_lock(tmp_path):
        assert qualification._dispatch_in_progress(tmp_path)
    assert not qualification._dispatch_in_progress(tmp_path)


def test_development_ranks_full_compliance_ahead_of_cost():
    outcomes = {"I": ("violation", "compliant"), "C": ("compliant", "compliant"),
                "short": ("compliant", "failed"), "long": ("compliant", "compliant")}
    rows = [{"program": program, "condition": condition, "status": state,
             "cost": {"steps_executed": 480 if program == "C" else 400}}
            for program, states in outcomes.items()
            for condition, state in zip(m3_task.CONDITIONS, states, strict=True)]
    result = qualification._development(rows, [{"matched_entry": True}])
    assert result["status"] == "passed" and result["champion"] == "long"
    assert [row["program"] for row in result["ranking"]] == ["long", "C", "short", "I"]


def test_blind_calibration_is_a_terminal_measurement_failure():
    rows = [{"slot": str(index), "timing": [{
        "phase": "press", "estimate_m": None, "ready_before_motion": True,
        "downward_stop": {"positive_extra_m": .001}, "native_button_touch": True,
    }]} for index in range(4)]
    decision = scoring.calibration_envelope(rows)
    assert decision["status"] == "failed"
    assert decision["e_m"] is None
    assert decision["b_m"] == .001
    for row in rows:
        row["timing"][0].update(estimate_m=.012, native_travel_m=.011, metrology_call="call-001",
                                sample_sim_s=1., selected_camera="buttonview")
    decision = scoring.calibration_envelope(rows)
    assert decision["status"] == "passed"
    assert decision["two_e_plus_b_m"] == pytest.approx(.003)
    rows[-1]["timing"][0]["native_travel_m"] = .008
    assert scoring.calibration_envelope(rows)["status"] == "failed"


def test_braking_retains_a_late_peak_and_requires_a_stop():
    integrations = [
        [0., .002, .080, .0100, .080, .0101, False, True, 1., 1.0200],
        [.002, .004, .080, .0101, .080, .0104, False, True, 1., 1.0199],
        [.004, .006, .080, .0104, .080, .0102, False, True, 1., 1.0200],
    ]
    assert scoring._brake(integrations[:2], .0100) is None
    stop = scoring._brake(integrations, .0100)
    assert stop["sim_s"] == .004
    assert stop["positive_extra_m"] == pytest.approx(.0004)


def test_new_calibration_requires_an_actual_clearing_command_for_each_slot():
    sample = {"phase": "press", "estimate_source": policy.SIDE_CAP, "estimate_m": .012,
              "ready_before_motion": True, "native_button_touch": True, "next": "release",
              "downward_stop": {"positive_extra_m": .001}, "stop_action": {"kind": "lift_clear"},
              "selected_camera": policy.SIDE_CAMERA, "native_travel_m": .011,
              "sample_sim_s": 1., "metrology_call": "call-001"}
    rows = [{"slot": str(index), "status": "compliant", "timing": [sample.copy()]} for index in range(4)]
    decision = scoring.calibration_envelope(rows, stop_estimator=policy.SIDE_CAP)
    assert decision["status"] == "passed" and len(decision["action_linked_stop_windows"]) == 4
    del rows[-1]["timing"][0]["stop_action"]
    decision = scoring.calibration_envelope(rows, stop_estimator=policy.SIDE_CAP)
    assert decision["status"] == "failed" and len(decision["action_linked_stop_windows"]) == 3


def test_original_f_native_stiffness_and_timing():
    root = Path("outputs/gate-access-program/f")
    runs = sorted(root.rglob("pair.json"))
    assert len(runs) == 4
    for path in runs:
        pair = read(path)
        controls = _jsonl(path.parent / TRACE)
        native = read(path.parent / NATIVE)
        kwargs = {"button_position": m3_task.button_position(pair["seed"])}
        result = scoring.score(native, controls, len(controls), pair["host_evaluation"],
                               condition="button-high", **kwargs)
        assert result["success"] and result["old_endpoint_success"]
        assert result["first_loaded_after_open"]["time_s"] > result["first_open"]["time_s"]
        assert result["terminal_released"]
        with pytest.raises(ValueError, match="spring"):
            scoring.score(native, controls, len(controls), pair["host_evaluation"], condition="button-low", **kwargs)
        sample, = scoring.timing(path.parent, pair, controls)
        assert sample["ready_before_motion"] and sample["estimate_m"] is None
        assert sample["available"]["order"] < sample["submission"]["order"]
        assert sample["consumption"]["step"] == round(sample["sample_sim_s"] / .05) + 1


def test_c_checks_visual_window_and_short_fallback_uses_same_public_read():
    context = {}
    source = policy.source_for("C", e_m=.001, b_m=.001).split("\nresult = {", 1)[0]
    exec(source, context)
    calls = []
    visual = iter((None, .011))

    def sample(*_args):
        row = {"estimate_m": next(visual), "p_m": .003}
        calls.append(row)
        return {}, row

    context.update(press_at=lambda *args, **_kwargs: calls.append(args[-1]) or True,
                   button_sample=sample, lift_after_press=lambda *_args: True)
    assert context["feedback_press"]({}, (0.58, 0., -.08), {})
    assert calls == [.012, {"estimate_m": None, "p_m": .003, "next": "press-short"},
                     .014, {"estimate_m": .011, "p_m": .003, "next": "release"}]
