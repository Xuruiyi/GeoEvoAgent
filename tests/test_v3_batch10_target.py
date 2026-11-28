"""Exercise the target adapter entry and scoring for both public requirements."""

from types import SimpleNamespace

import pytest

from geoevo import experiments
from geoevo import v3_batch10_target as target
from geoevo.open_compare import _check_source
from geoevo.v3_batch10_source import REVISED_PROFILE


@pytest.mark.parametrize("goal,direction", list(zip(target.GOALS, (target.policy.LEFT, target.policy.RIGHT), strict=True)))
def test_worker_binds_target_contract_and_normal_plant(tmp_path, monkeypatch, goal, direction):
    assignment = experiments.ExperimentRequest.from_dict(target.request(goal, "retained", 810, "C", "fixture"))
    plant = SimpleNamespace()
    saved = {}

    def make_native(recorder, **options):
        saved["plant"] = options
        return plant

    def execute_episode(request, root, **options):
        saved["worker"] = (request, root, options)
        adapter = options["adapter_factory"](
            object(), goal=request.goal, condition=request.condition, max_steps=request.max_steps,
            public_workorder=options["public_workorder"], invalid_sensor=False,
        )
        assert adapter is plant

    monkeypatch.setattr(target.native, "make_adapter", make_native)
    monkeypatch.setattr(target.experiments, "execute_episode", execute_episode)
    target.execute(assignment, tmp_path)
    assert saved["plant"] == {
        "seed": assignment.seed, "goal": direction, "condition": "retained",
        "max_steps": 1100, "invalid_sensor": False, "side_view": True,
    }
    assert plant.public_workorder == assignment.workorder
    assert saved["worker"][2]["host_evaluate"].keywords == {"goal": goal}
    assert len(plant.public_workorder["targets"]) == 2
    for arm in ("A", "B", "C"):
        _check_source(target.source_for(arm, profile=REVISED_PROFILE))


def test_independent_score_requires_continuous_aperture_and_inspection_clearance(monkeypatch):
    monkeypatch.setattr(target.scoring, "evaluate", lambda *_args, **_kwargs: {
        "success": True, "failure_reason": None, "held_open_step": 5, "lift_step": 9,
    })
    samples = [{"minimum_travel_m": .091, "hand_from_payload_m": [.09, 0, .2]} for _ in range(10)]
    final = {"directional_samples": samples, "payload_pad_error_m": [0., .003],
             "payload_speed_m_per_s": .001}
    goal = "wide-side-pick"
    assert target._evaluate({}, final, {}, goal=goal)["success"]
    samples[8]["minimum_travel_m"] = .080
    score = target._evaluate({}, final, {}, goal=goal)
    assert score["failure_reason"] == "requested_opening_not_held_through_lift"
    samples[8]["minimum_travel_m"] = .091
    samples[4]["hand_from_payload_m"][0] = .070
    score = target._evaluate({}, final, {}, goal=goal)
    assert score["failure_reason"] == "requested_inspection_clearance_not_held"
    assert score["continuous_inspection_clearance_m"] == .070


def test_target_unload_uses_calibrated_side_when_top_pair_is_rejected():
    generated = target.source_for("B", profile=REVISED_PROFILE).rsplit("\nresult = {", 1)[0]
    program = {}
    exec(generated, program)
    frames = {
        "agentview": {"opening_m": None, "invalid_reason": "geometry_disagreement"},
        "retainer_sideview": {"opening_m": .097, "invalid_reason": None},
    }
    program.update(unload_camera_reading=lambda report, obs, name: frames[name],
                   control_step=lambda obs: 328, hand_xyz=lambda obs: (.54, -.048, .118))
    obs = SimpleNamespace(timestamp_s=16.4, robot_state=SimpleNamespace(joint_positions={"primary": [0.] * 7}))
    report = {"policy_diagnostics": {"directional_readouts": []}}
    read = program["read_unload_boundary"]
    assert read(report, obs, "B", "first")["opening_camera"] == "retainer_sideview"

    frames["agentview"] = {"opening_m": .079, "invalid_reason": None}
    conflicted = read(report, obs, "B", "first")
    assert conflicted["opening_m"] is None
    assert conflicted["invalid_reason"] == "geometry_disagreement"
