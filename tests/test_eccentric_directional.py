from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from geoevo import eccentric_directional as task
from geoevo import eccentric_directional_policy as policy
from geoevo import eccentric_directional_study as study
from geoevo.eccentric_directional_score import LEFT, RIGHT, SOURCE, score
from geoevo.task_intake import workorder_request
from geoevo.workorder import bind_workorder


def test_versioned_order_and_matched_native_schedule():
    rows = study._schedule([57901, 57902])
    assert len(rows) == 8 and len({row["slot"] for row in rows}) == 8
    first, second = rows[:2]
    binding = {"seed", "condition", "partition", "max_steps", "timeout_s", "version", "q"}
    assert all(first[key] == second[key] for key in binding)
    assert first["workorder"]["targets"][0]["side_x"] == -1
    assert second["workorder"]["targets"][0]["side_x"] == 1
    assert not {"condition", "seed", "score", "reference_program"} & first["workorder"].keys()
    altered = deepcopy(first["workorder"])
    altered["targets"][0]["side_x"] = 1
    with pytest.raises(ValueError, match="targets"):
        bind_workorder(task.WORKER_MODULE, LEFT, altered)


@pytest.mark.parametrize("version", (task.VERSION, task.REVISED_VERSION))
def test_normal_worker_passes_only_the_bound_order(monkeypatch, tmp_path, version):
    request = workorder_request(task.WORKER_MODULE, task.public_workorder(LEFT), slot="left",
                                seed=57901, condition=task.CONDITIONS[0], partition=study.PARTITION, version=version)
    import json
    import sys

    monkeypatch.setattr(sys, "argv", [task.WORKER_MODULE, "--worker", "--output-root", str(tmp_path)])
    (tmp_path / "request.json").write_text(json.dumps(request.to_dict()))
    received = {}

    def execute(bound, output, **kwargs):
        received.update(request=bound, output=output, **kwargs)

    monkeypatch.setattr(task, "execute_episode", execute)
    task.main()
    assert received["request"] == request and received["output"] == tmp_path
    assert received["public_workorder"] == request.workorder
    assert "route_decision" in received["save_public_stages"]
    assert (received["host_project"] is task.project) == (version == task.REVISED_VERSION)


def _states(sign, *, contact=True, clear=True):
    columns = ["step", "x_m", "y_m", "z_m", "tilt_rad", "speed_mps", "supported", "on_pad",
               "bilateral", "hand_contact", "hand_z_m"]
    samples = [[1, 0., -.1, .91, 0., 0., False, False, True, True, .92],
               [2, sign * .09, 0., .91, 0., 0., False, False, True, True, .92],
               [3, 0., 0., .91, 0., 0., False, False, True, True, .92]]
    if contact:
        samples.extend([step, 0., 0., .83, 0., 0., False, True, False, False, 1. if clear else .94]
                       for step in range(4, 8))
    initial = {"pad_xy_m": [0., 0.], "samples": []}
    final = {**initial, "sample_columns": columns, "samples": samples, "lift_native": [1, 25],
             "stable_ticks": 4 if contact else 0, "hand_clear": contact and clear, "physical_violations": {}}
    return initial, final


def test_score_distinguishes_docking_placement_and_wrong_lane():
    assert score(*_states(-1), LEFT)["success"]
    assert score(*_states(1), RIGHT)["success"]
    assert score(*_states(-1), SOURCE)["success"]
    assert score(*_states(1), SOURCE)["success"]
    wrong = score(*_states(1), LEFT)
    assert wrong["stable_placement"] and wrong["hand_clear"] and not wrong["success"]
    assert wrong["violations"] == {"receiver_entry_outside_assigned_lane": 4}
    local = score(*_states(-1, contact=False), LEFT)
    assert local["approach"] and not local["violations"] and not local["success"]
    assert local["failure_reason"] == "stable_placement_incomplete"
    assert score(*_states(-1, clear=False), LEFT)["failure_reason"] == "release_clearance_incomplete"
    with pytest.raises(ValueError, match="Incomplete"):
        score(*_states(-1), LEFT, expected_steps=8)


def test_geometric_control_reads_the_same_public_order_and_has_both_routes():
    program = policy.source_for("C").rsplit("\nresult = {", 1)[0]
    observation = SimpleNamespace(timestamp_s=5.)
    routed = []
    namespace = {}
    exec(program, namespace)

    def waypoint(_report, phase, target):
        routed.append((phase, target))
        return observation

    namespace.update(target_on=lambda _obs, _channel: (0., 0., 0.), beam_marks=lambda _obs: None,
                     jaw_waypoint=waypoint)
    for goal, sign in ((LEFT, -1), (RIGHT, 1)):
        report = {"task_context": SimpleNamespace(metadata={"public_workorder": task.public_workorder(goal)}),
                  "policy_diagnostics": {}, "pad": (0., 0., 0.)}
        assert namespace["dock"](report, observation, 0., 0., .12)
        assert routed[-2][1][0] == sign * policy.STAGING_WAYPOINT_M
        assert report["policy_diagnostics"]["route"]["side_x"] == sign


def test_original_denominator_preserves_unstarted_and_missing_evidence(monkeypatch, tmp_path):
    rows = [{"assignment": row, "receipt": str(Path("fixture") / row["slot"]), "verified": False,
             "state": "not_started"} for row in study._schedule([57901, 57902])]
    rows[0]["state"] = "unresolved"
    monkeypatch.setattr(study, "_configuration", lambda _root: {
        "id": "fixture", "layouts": [57901, 57902], "requests": [row["assignment"] for row in rows],
    })
    monkeypatch.setattr(study.retainer_qualification, "_records", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(study, "_live_worker", lambda _path: False)
    result = study.report(tmp_path)
    assert result["registered"] == 8 and result["decision"] == "pending"
    assert result["states"]["not_started"] == 7 and result["states"]["unresolved"] == 1
