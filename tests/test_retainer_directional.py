"""Offline acceptance for the directional retainer work order and versioned score."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from geoevo import experiments, retainer_directional
from geoevo.m3_supplement import read
from geoevo.retainer_direction_review import _compare, direction_requirements, lane_geometry
from geoevo.retainer_directional_fixture import FixtureAdapter
from geoevo.retainer_directional_policy import (
    EGRESS_CONTACT,
    INSPECTION,
    LEFT,
    LIFTED_CONTACT,
    OPENING_FEEDBACK,
    PAYLOAD_FEEDBACK,
    PREORIENTED_GRASP,
    PUBLIC_FEEDBACK,
    RETURN_CLEARANCE,
    RIGHT,
    SCORING_VERSION,
    STAGED_GRASP,
    TIMED_HANDOFF,
    TRACKED_CONTACT,
    TRACKED_EGRESS_CONTACT,
    source_for,
)
from geoevo.retainer_directional_score import evaluate
from geoevo.retainer_directional_study import (
    DEFAULT_CONFIG,
    _assignment,
    prepare,
    read_frozen,
    run_fixture,
)


@pytest.fixture(scope="module")
def fixture_archive(tmp_path_factory):
    archive = tmp_path_factory.mktemp("directional-retainer")
    prepare(DEFAULT_CONFIG, archive, fixture=True)
    return archive, run_fixture(archive)


def test_physical_qualification_draft_is_partitioned_and_has_zero_authority(tmp_path):
    draft = prepare(DEFAULT_CONFIG, tmp_path)
    assert draft["registered"] == 40
    assert draft["physical_authority"] == 0
    assert "robosuite" in read(tmp_path / "runtime.json")["packages"]
    slots = read(tmp_path / "schedule.json")
    assert Counter(row["partition"] for row in slots) == {
        "source-development": 8, "source-qualification": 8, "target-qualification": 24,
    }
    assert {row["u"] for row in slots if row["goal"] == INSPECTION} == {"A", "B"}
    assert Counter(row["goal"] for row in slots) == {INSPECTION: 16, LEFT: 12, RIGHT: 12}
    assert all(row["max_steps"] == 1100 and row["timeout_s"] == 210 for row in slots)
    with pytest.raises(ValueError, match="requires a new authorized physical registration"):
        run_fixture(tmp_path)


def test_fixture_dispatch_and_archived_score_recompute(fixture_archive):
    archive, report = fixture_archive
    assert report["evidence_class"] == "synthetic"
    assert report["simulator_starts"] == report["model_entries"] == 0
    assert report["registered"] == report["scored"] == 6
    assert report["successes"] == 5
    assert report["scoring_version"] == SCORING_VERSION
    assert all(row["matched_entry"]["matched"] for row in report["source_pairs"].values())
    assert all(row["first_different_action_step"] > 1 for row in report["source_pairs"].values())
    assert read_frozen(archive) == report
    targets = {row["goal"]: row for row in report["rows"] if row["goal"] != INSPECTION}
    for goal, side in ((LEFT, 1), (RIGHT, -1)):
        target = targets[goal]
        native = target["native_score"]
        evidence = target["workorder_execution"]
        gate = evidence["handoff"]
        assert gate["status"] == "completed"
        assert native["direction_from_y"] == side
        assert workorder_direction(target) == [0, side, 0]
        assert gate["successor_start_step"] < native["entry_step"] < native["lift_step"] < native["place_step"]
        assert native["opening_continued"] and native["final_clear"]
        ingress = evidence["decisions"][-1]
        assert ingress["actual_action_index"] == gate["successor_start_step"] + 1
        assert ingress["read_status"] == "timely"
    retreat = read(Path(targets[LEFT]["pair"]))["public_policy_diagnostics"]
    assert [attempt["candidate"] for attempt in retreat["opening_attempts"]] == ["A", "B"]
    assert retreat["fallback"]["reason"] == "opening_not_retained"


def workorder_direction(row):
    return row["assignment"]["workorder"]["successor"]["direction"]["from_vector"]


def test_public_direction_geometry_distinguishes_crossover_from_scalar_opening():
    def candidate(action, tab, open_ready=True):
        row = {"sampled_step": 15, "step": 15, "tab_m": tab, "payload_m": (0., 0., 0.)}
        geometry = {goal: {"nominal_centerline_clear": lane_geometry(row, side)["signed_centerline_separation_m"] > 0}
                    for goal, side in ((LEFT, 1), (RIGHT, -1))}
        return {"candidate": action, "opening_guard_met": open_ready, "hold_ready": open_ready, "directions": geometry}

    a, b = candidate("A", (0., .07, 0.)), candidate("B", (-.016, -.07, 0.))
    difference = _compare(a, b)
    assert difference["state"] == "opposite_nominal_choices"
    assert difference["combined_choices"] == {LEFT: ["B"], RIGHT: ["A"]}
    a, b = candidate("A", (.030, -.082, 0.), False), candidate("B", (.030, -.082, 0.))
    difference = _compare(a, b)
    assert difference["state"] == "scalar_opening_only"
    assert difference["combined_choices"] == {LEFT: ["B"], RIGHT: ["B"]}
    assert (direction_requirements()[LEFT]["from_vector"], direction_requirements()[RIGHT]["from_vector"]) == (
        [0, 1, 0], [0, -1, 0],
    )
    assert lane_geometry({"sampled_step": 15, "step": 16}, -1) is None
    assert lane_geometry({"sampled_step": 15, "step": 15, "tab_m": None}, 1) is None


def test_native_trace_scores_false_gate_ingress_hold_placement_and_clearance(fixture_archive):
    _, report = fixture_archive
    target = next(row for row in report["rows"] if row["goal"] == LEFT)
    pair = read(Path(target["pair"]))
    state = pair["host_evaluation"]
    result = {"policy_diagnostics": pair["public_policy_diagnostics"]}
    gate = result["policy_diagnostics"]["directional_handoff"]
    witness = target["native_score"]

    final = deepcopy(state["final"])
    final["directional_samples"][gate["checked_step"]]["hand_from_payload_m"][1] *= -1
    score = evaluate(state["initial"], final, result, goal=LEFT)
    assert score["predecessor_met"]
    assert not score["native_ready"]
    assert score["process_violations"] == ["successor_without_native_readiness"]

    final = deepcopy(state["final"])
    final["directional_samples"][witness["entry_step"]]["hand_from_payload_m"][0] = .10
    score = evaluate(state["initial"], final, result, goal=LEFT)
    assert score["process_violations"] == ["outside_ingress_corridor"]
    assert not score["successor_success"]

    final = deepcopy(state["final"])
    final["directional_samples"][witness["entry_step"] + 1]["minimum_travel_m"] = .05
    score = evaluate(state["initial"], final, result, goal=LEFT)
    assert score["entry_step"] == witness["entry_step"]
    assert score["failure_reason"] == "opening_lost_before_lift"

    final = {**state["final"], "placed_ticks": 2}
    assert evaluate(state["initial"], final, result, goal=LEFT)["failure_reason"] == "stable_delivery_incomplete"
    final = {**state["final"], "hand_clear": False}
    assert evaluate(state["initial"], final, result, goal=LEFT)["failure_reason"] == "final_clearance_incomplete"


class SegmentedContactFixture(FixtureAdapter):
    contact_height_tolerance_m = .023


class OcclusionFixture(SegmentedContactFixture):
    def __init__(self, *args, hide_load=False, hide_pregrasp=False, transient_opening_loss=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.hide_load = hide_load
        self.hide_pregrasp = hide_pregrasp
        self.blank_reads = 2 if transient_opening_loss else 0
        self.during_step = False

    def step(self, action):
        self.during_step = True
        try:
            return super().step(action)
        finally:
            self.during_step = False

    def get_observation(self):
        obs = super().get_observation()
        overhead = obs.cameras["agentview"]
        overhead_rgb, side_rgb = overhead.rgb.copy(), overhead.rgb.copy()
        if self.grasped:
            overhead_rgb[:, :, 1] = 0
            if self.hide_load:
                side_rgb[:, :, 1] = 0
        hand = obs.robot_state.end_effector_poses["primary"].position
        if self.hide_pregrasp and not self.during_step and self.unload_step is not None and (
            abs(hand[1] - self.payload[1]) < .032 and .05 < hand[2] - self.payload[2] < .095
        ):
            overhead_rgb[:, :, 1] = side_rgb[:, :, 1] = 0
        at_right_gate = (hand[1] - self.payload[1] < -.075 and abs(hand[2] - self.payload[2] - .08) < .025)
        if self.travel > .06 and at_right_gate:
            overhead_rgb[:, :, 0] = 0
            if not self.during_step and self.blank_reads:
                side_rgb[:, :, 0] = 0
                self.blank_reads -= 1
        return replace(obs, cameras={"agentview": replace(overhead, rgb=overhead_rgb),
                                     retainer_directional.SIDE_VIEW: replace(overhead, rgb=side_rgb)})


@pytest.mark.parametrize(("goal", "profile", "hide_load"), [
    (LEFT, PAYLOAD_FEEDBACK, False), (LEFT, PAYLOAD_FEEDBACK, True), (RIGHT, OPENING_FEEDBACK, False),
    (LEFT, TIMED_HANDOFF, False), (RIGHT, TIMED_HANDOFF, False),
    (LEFT, RETURN_CLEARANCE, False), (RIGHT, RETURN_CLEARANCE, False),
    (LEFT, STAGED_GRASP, False), (RIGHT, STAGED_GRASP, False),
    (LEFT, PREORIENTED_GRASP, False), (RIGHT, PREORIENTED_GRASP, False),
])
def test_public_view_feedback_reaches_transport_or_stops_on_absent_payload(tmp_path, goal, profile, hide_load):
    assignment = _assignment(0, "retained", goal, "C", "directional-fixture")
    request = experiments.ExperimentRequest.from_dict({**assignment, "sampling": {"retainer_side_view": True}})
    (tmp_path / "program.py").write_text(source_for("C", c_profile=PUBLIC_FEEDBACK, control_profile=profile))
    retainer_directional.execute(request, tmp_path, adapter_factory=partial(OcclusionFixture, hide_load=hide_load))
    pair_path, = tmp_path.glob("*/run-*/pair.json")
    pair = read(pair_path)
    diag = pair["public_policy_diagnostics"]
    native = pair["host_evaluation"]["score"]
    if hide_load:
        assert pair["failure_reason"] == "public_payload_motion_unconfirmed"
        assert native["lift_step"] is not None and native["place_step"] is None
        assert not any(row["phase"] == "payload_tracking_move" for row in diag["waypoints"])
    else:
        assert pair["failure_reason"] is None
        assert native["entry_step"] < native["lift_step"] < native["place_step"]
        assert diag["payload_transport_confirmed"]
        assert diag["payload_readouts"][0]["paired_overhead_payload_m"] is None
    if goal == RIGHT:
        gate = next(row for row in diag["directional_readouts"]
                    if row["id"] == diag["directional_handoff"]["observation"])
        assert gate["tab_m"] is None and gate["opening_camera"] == retainer_directional.SIDE_VIEW
        assert gate["sampled_step"] == gate["step"]
    if profile in (TIMED_HANDOFF, RETURN_CLEARANCE, STAGED_GRASP, PREORIENTED_GRASP):
        pickup_read = next(row for row in diag["directional_readouts"] if row["id"] == "pickup_before_grasp")
        ingress = diag["directional_handoff"]["ingress_start_step"]
        assert ingress < pickup_read["step"] < native["lift_step"]
    if profile in (STAGED_GRASP, PREORIENTED_GRASP):
        pregrasp = next(row for row in diag["directional_readouts"] if row["id"] == "pickup_pregrasp_remeasure")
        phases = {row["phase"]: row for row in diag["waypoints"]}
        descent = [phases[phase] for phase in ("pickup_pregrasp", "pickup_descend_upper", "pickup_descend")]
        assert native["entry_step"] <= pregrasp["step"] == pregrasp["sampled_step"]
        assert all(row["wrist_error_rad"] <= row["wrist_tolerance_rad"] for row in descent)
        assert all(row["target_m"][:2] == pregrasp["payload_m"][:2] for row in descent)
        assert descent[0]["target_m"][2] > descent[1]["target_m"][2] > descent[2]["target_m"][2]
        assert phases["pickup_close_hold"]["target_m"] == descent[-1]["target_m"]
        assert phases["pickup_close_hold"]["steps"] == 10
        if profile == PREORIENTED_GRASP:
            traces = sorted((pair_path.parent / "trace/calls").glob("*-move-to-joints/input.json"))
            assert read(traces[0])["args"][0][6] == pytest.approx(.785398 + .55)
            assert phases["opening_B_unload_clear"]["target_m"][0] == pytest.approx(.549, abs=.006)


def test_staged_grasp_retreats_when_fresh_pregrasp_payload_is_unavailable(tmp_path):
    assignment = _assignment(0, "retained", LEFT, "C", "directional-fixture")
    request = experiments.ExperimentRequest.from_dict({**assignment, "sampling": {"retainer_side_view": True}})
    (tmp_path / "program.py").write_text(source_for("C", c_profile=PUBLIC_FEEDBACK, control_profile=STAGED_GRASP))
    retainer_directional.execute(request, tmp_path, adapter_factory=partial(OcclusionFixture, hide_pregrasp=True))
    pair_path, = tmp_path.glob("*/run-*/pair.json")
    pair = read(pair_path)
    diag = pair["public_policy_diagnostics"]
    score = pair["host_evaluation"]["score"]
    assert pair["failed_phase"] == "pickup_pregrasp_remeasure"
    assert pair["failure_reason"] == "fresh_supported_payload_unavailable"
    assert score["entry_step"] is not None and score["lift_step"] is None
    assert diag["waypoints"][-1]["phase"] == "pickup_grasp_retreat"
    assert not any(row["phase"].startswith("pickup_descend") for row in diag["waypoints"])


def test_approach_does_not_promote_joint_timeout_to_arrival(monkeypatch):
    from types import SimpleNamespace

    source = source_for("C", c_profile=PUBLIC_FEEDBACK, control_profile=TIMED_HANDOFF)
    env = {}
    exec(source[:source.rindex("\nresult = {")], env)
    fixed = SimpleNamespace(ok=False, terminated=False, truncated=False, steps_executed=5,
                            final_observation=SimpleNamespace(timestamp_s=.25),
                            error=SimpleNamespace(details={"reason": "joint_convergence_timeout"}))
    monkeypatch.setitem(env, "move_to_joints", lambda *args, **kwargs: fixed)
    monkeypatch.setitem(env, "hand_xyz", lambda _: (.4, .1, .075))
    report = {"policy_diagnostics": {"waypoints": []}}
    assert env["approach_waypoint"](report, "pickup_outer", (.55, .1, .075), max_steps=5) is None
    assert report["motion_error"] == "joint_tracking_target_unreached"
    assert report["policy_diagnostics"]["waypoints"][0]["steps"] == 5


def test_c_reacquires_opening_in_same_episode_after_pair_is_temporarily_blind(tmp_path):
    assignment = _assignment(0, "retained", RIGHT, "C", "directional-fixture")
    request = experiments.ExperimentRequest.from_dict({**assignment, "sampling": {"retainer_side_view": True}})
    (tmp_path / "program.py").write_text(source_for("C", c_profile=PUBLIC_FEEDBACK, control_profile=OPENING_FEEDBACK))
    retainer_directional.execute(request, tmp_path,
                                 adapter_factory=partial(OcclusionFixture, transient_opening_loss=True))
    pair_path, = tmp_path.glob("*/run-*/pair.json")
    pair = read(pair_path)
    assert pair["failure_reason"] is None
    diag = pair["public_policy_diagnostics"]
    failed_read = next(row for row in diag["directional_readouts"] if row["id"] == "pickup_handoff_before_hold")
    assert failed_read["opening_m"] is None and failed_read["invalid_reason"] == "red_tab_unavailable"
    assert diag["directional_handoff"]["observation"] == "pickup_handoff_refresh"
    assert len(diag["opening_attempts"]) == 1


@pytest.mark.parametrize(("goal", "condition"), [(goal, condition) for goal in (LEFT, RIGHT)
                                               for condition in retainer_directional.CONDITIONS])
@pytest.mark.parametrize("profile", (TRACKED_CONTACT, LIFTED_CONTACT, EGRESS_CONTACT, TRACKED_EGRESS_CONTACT))
def test_tracked_contact_c_executes_both_successors(tmp_path, goal, condition, profile):
    request = experiments.ExperimentRequest.from_dict(_assignment(0, condition, goal, "C", "directional-fixture"))
    (tmp_path / "program.py").write_text(source_for(
        "C", c_profile=PUBLIC_FEEDBACK, control_profile=profile,
    ))
    retainer_directional.execute(request, tmp_path, adapter_factory=partial(SegmentedContactFixture))
    pair_path, = tmp_path.glob("*/run-*/pair.json")
    pair = read(pair_path)
    assert pair["failure_reason"] is None
    score = pair["host_evaluation"]["score"]
    assert score["direction_from_y"] == (1 if goal == LEFT else -1)
    assert score["entry_step"] < score["lift_step"] < score["place_step"]
    assert score["opening_continued"] and score["final_clear"]
    diag = pair["public_policy_diagnostics"]
    assert diag["control_profile"] == profile
    hold = diag["opening_hold"]
    window_end = next(reading for reading in diag["directional_readouts"] if reading["id"] == hold["observation"])
    assert window_end["sampled_step"] == hold["step"]
    phases = {row["phase"] for row in diag["waypoints"]}
    if profile in (EGRESS_CONTACT, TRACKED_EGRESS_CONTACT) and goal == LEFT:
        assert "opening_A_unload_clear" in phases
        assert "opening_A_unload" not in phases
        assert "opening_A_clear" not in phases
    if goal == LEFT and condition == "returning":
        assert [item["candidate"] for item in diag["opening_attempts"]] == ["A", "B"]
