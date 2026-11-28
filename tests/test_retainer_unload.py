"""Exercise the paired unload gate in the generated native control program."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from geoevo.alignment_study import _program
from geoevo.retainer_directional_policy import (
    PAIRED_UNLOAD,
    PUBLIC_FEEDBACK,
    SAME_VIEW_PREGRASP,
    source_for,
)

TOP, SIDE = "agentview", "retainer_sideview"


def observation(*, top=True, side=True, side_stamp=10., side_frame="robot0_base", side_dx=.075, time=10.):
    def view(name, stamp, frame, visible, dx):
        return SimpleNamespace(frame=f"camera/{name}", timestamp_s=stamp, camera_pose=SimpleNamespace(frame=frame),
                               tab=(.57 + dx, .01, .82) if visible else None, payload=(.61 + dx, 0., .84))

    return SimpleNamespace(timestamp_s=time, cameras={
        TOP: view(TOP, time, "robot0_base", top, .076),
        SIDE: view(SIDE, side_stamp, side_frame, side, side_dx),
    }, robot_state=SimpleNamespace(base_frame="robot0_base", timestamp_s=time,
                                    joint_positions={"primary": [0.] * 7},
                                    end_effector_poses={"primary": SimpleNamespace(frame="robot0_base")}))


def generated_policy(profile, tmp_path):
    source = source_for("C", control_profile=profile, c_profile=PUBLIC_FEEDBACK)
    _program(source, tmp_path / "C.py")
    top_level = source.rsplit('\nresult = {', 1)[0]
    program = {}
    exec(compile(top_level, "<v14>", "exec"), program)
    program.update(target_on=lambda obs, channel: (obs.cameras[TOP].tab, obs.cameras[TOP].payload)[channel],
                   side_target=lambda obs, channel: ((obs.cameras[SIDE].tab, obs.cameras[SIDE].payload)[channel], 20),
                   hand_xyz=lambda obs: (.59, .01, .95))
    return program


@pytest.fixture
def policy(tmp_path):
    return generated_policy(PAIRED_UNLOAD, tmp_path)


@pytest.fixture
def report():
    return {"tab_origin": (.57, .01, .82), "cube_origin": (.61, 0., .84),
            "side_tab_origin": (.57, .01, .82), "side_cube_origin": (.61, 0., .84),
            "policy_diagnostics": {"directional_readouts": [], "opening_attempts": [], "waypoints": []}}


def test_evaluate_open_consumes_side_geometry_before_stability(policy, report):
    off = observation(top=False)
    holds = []
    policy.update(fresh_opening=lambda report, event: {"id": event, "opening_m": 0., "sampled_step": 0, "step": 0},
                  directional_push=lambda report, candidate: off,
                  get_observation=lambda cameras: off,
                  stable_reading=lambda report, phase: (holds.append(report["after_stroke"]) or
                                                        {"step": 205, "id": phase}, True))

    assert policy["evaluate_open"](report, "B")
    assert holds == [off]
    boundary = report["policy_diagnostics"]["unload_boundaries"][0]
    assert boundary["first"]["opening_camera"] == SIDE
    assert boundary["first"]["opening_m"] == pytest.approx(.075)
    assert boundary["consumed_readout"] == "opening_unload_first_B"
    assert boundary["retest"] is None


@pytest.mark.parametrize(("observation_kwargs", "reason"), [
    ({"side_stamp": 9.999}, "asynchronous_frame"),
    ({"side_frame": "world"}, "reference_frame_mismatch"),
])
def test_stale_and_other_reference_side_frames_cannot_supply_readout(policy, report, observation_kwargs, reason):
    row = policy["read_unload_boundary"](report, observation(top=False, **observation_kwargs), "B", "first")
    assert row["camera_candidates"][SIDE]["invalid_reason"] == reason
    assert row["opening_m"] is row["sampled_step"] is None


def test_rejects_geometry_disagreement_without_retreat(policy, report):
    conflicting = observation(side_dx=.093)
    policy["get_observation"] = lambda cameras: conflicting
    assert policy["bind_after_unload"](report, "B") is None
    assert report["motion_error"] == "unload_public_geometry_conflict"
    contradictory = deepcopy(conflicting)
    contradictory.cameras[SIDE].tab = (.59, .01, .82)
    row = policy["read_unload_boundary"](report, contradictory, "B", "first")
    assert row["camera_candidates"][SIDE]["invalid_reason"] == "geometry_disagreement"
    assert row["opening_m"] is None


def test_v15_does_not_consume_an_in_guard_side_read_when_top_geometry_conflicts(tmp_path, report):
    policy = generated_policy(SAME_VIEW_PREGRASP, tmp_path)
    off = observation(side_dx=.095)
    off.cameras[TOP].tab = (.646, -.005, .82)
    policy["get_observation"] = lambda cameras: off

    assert policy["bind_after_unload"](report, "B") is None
    boundary = report["policy_diagnostics"]["unload_boundaries"][0]
    cameras = boundary["first"]["camera_candidates"]
    assert cameras[TOP]["invalid_reason"] == "geometry_disagreement"
    assert cameras[SIDE]["opening_m"] == pytest.approx(.095)
    assert boundary["first"]["opening_camera"] is None
    assert boundary["consumed_readout"] is boundary["retest"] is None
    assert report["motion_error"] == "unload_public_geometry_conflict"


@pytest.mark.parametrize("opening", [.063, .102])
def test_valid_unload_measurement_still_enforces_original_public_range(policy, report, opening):
    policy["get_observation"] = lambda cameras: observation(top=False, side_dx=opening)

    assert policy["bind_after_unload"](report, "B") is None
    assert report["motion_error"] == "unload_public_opening_out_of_range"
    boundary = report["policy_diagnostics"]["unload_boundaries"][0]
    assert boundary["first"]["opening_m"] == pytest.approx(opening)
    assert boundary["consumed_readout"] is boundary["retest"] is None


@pytest.mark.parametrize("visible_after", [False, True])
def test_double_missing_triggers_exactly_one_high_bounded_retry(policy, report, visible_after):
    first = observation(top=False, side=False)
    after = observation(top=False, side=visible_after, side_stamp=10.35, time=10.35)
    observations = iter((first, after))
    moves = []
    policy.update(get_observation=lambda cameras: next(observations),
                  approach_waypoint=lambda report, phase, xyz, **limit: moves.append((phase, xyz, limit)) or after)

    assert policy["bind_after_unload"](report, "B") is (after if visible_after else None)
    assert len(moves) == 1
    phase, xyz, limit = moves[0]
    assert phase == "opening_unload_retest"
    assert xyz == pytest.approx((.546, .01, .95))
    assert limit == {"max_steps": 24}
    boundary = report["policy_diagnostics"]["unload_boundaries"][0]
    assert boundary["retest_steps"] == 7
    assert boundary["retest_seconds"] == pytest.approx(.35)
    if visible_after:
        assert boundary["consumed_readout"] == "opening_unload_retest_B"
    else:
        assert report["motion_error"] == "unload_opening_unobserved"
        assert boundary["consumed_readout"] is None


def test_pregrasp_compares_with_same_view_handoff_and_controls_descent(tmp_path, report):
    policy = generated_policy(SAME_VIEW_PREGRASP, tmp_path)
    handoff = observation()
    handoff.cameras[SIDE].payload = (.685, -.006, .844)
    report["pickup_payload_references"] = policy["pregrasp_payloads"](report, handoff, "pickup_handoff_views")
    at_grasp = observation(side_stamp=10.5, time=10.5)
    at_grasp.cameras[TOP].payload = (.686, .014, .84)
    at_grasp.cameras[SIDE].payload = (.685, -.005, .844)
    moves = []
    policy.update(get_observation=lambda cameras: at_grasp,
                  grasp_waypoint=lambda report, phase, target, **limits: moves.append((phase, target))
                  or (at_grasp, True, True))

    assert policy["staged_descent"](report, handoff.cameras[TOP].payload) == at_grasp.cameras[SIDE].payload
    row = report["policy_diagnostics"]["directional_readouts"][-1]
    assert row["opening_camera"] == SIDE
    assert row["camera_candidates"][TOP]["delta_from_handoff_m"][1] == pytest.approx(.014)
    assert moves[0] == ("pickup_pregrasp", (.685, -.005, .899))
    assert moves[-1][0] == "pickup_descend"
