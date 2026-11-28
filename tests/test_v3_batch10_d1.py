"""Check the current-library D1 reclosure scorer and frozen public command path."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from geoevo import retainer_policy
from geoevo import v3_batch10_d1 as d1
from geoevo.m3_supplement import read


def _prior_delivery():
    decision = read(Path("outputs/v3-batch7/left-promotion/version/decision.json"))
    root = Path(decision["independent_source"][0]["run"])
    host = read(root / "pair.json")["host_evaluation"]
    result = read(root / "source/program-result.json")["result"]
    return host["initial"], host["final"], result


def _close_samples(final):
    updated = deepcopy(final)
    columns = updated["contact_sample_columns"]
    ix = {name: columns.index(name) for name in columns}
    for index in range(d1.CLOSE_TICKS + 1):
        direction = updated["directional_samples"][-1].copy()
        direction.update(step=direction["step"] + 1, travel_m=.001, minimum_travel_m=.001,
                         carrier_contact=index == 0)
        row = list(updated["contact_samples"][-1])
        for name, value in {"step": direction["step"], "carrier_m": .001, "carrier_velocity_m_per_s": 0.,
                            "tab_contact": index == 0, "carrier_contact": index == 0}.items():
            row[ix[name]] = value
        updated["directional_samples"].append(direction)
        updated["contact_samples"].append(row)
    updated["carrier_travel_m"] = .001
    return updated


def test_score_requires_native_reverse_and_retained_delivery():
    initial, final, result = _prior_delivery()
    missing = d1.evaluate(initial, final, result)
    assert missing["directional_score"]["success"]
    assert missing["failure_reason"] == "empty_carrier_reclosure_incomplete"

    closed = _close_samples(final)
    success = d1.evaluate(initial, closed, result)
    assert success["success"]
    closure = success["reclosure"]
    assert 0 < closure["delivery_clear_step"] < closure["reverse_step"]
    assert closure["travel_m"] == .001

    closed["directional_samples"][-3]["payload_contact"] = True
    failure = d1.evaluate(initial, closed, result)
    assert failure["process_violations"] == ["payload_disturbed_after_stable_delivery"]
    assert not failure["success"]


def test_same_end_state_without_native_reverse_is_incomplete():
    initial, prior, result = _prior_delivery()
    final = _close_samples(prior)
    tab_contact = final["contact_sample_columns"].index("tab_contact")
    final["contact_samples"][-d1.CLOSE_TICKS - 1][tab_contact] = False
    assert d1.evaluate(initial, final, result)["failure_reason"] == "empty_carrier_reclosure_incomplete"


@pytest.mark.parametrize("role,count", [("R1", 1), ("R2", 2)])
def test_public_program_executes_reverse_move_and_stable_hold(role, count):
    commands, waits = [], []
    obs = SimpleNamespace(robot_state=SimpleNamespace(joint_positions={"primary": [0.] * 7}))
    motion = SimpleNamespace(ok=True)
    globals_ = {"close_gripper": lambda: motion}
    source = d1.source_for(role).removesuffix(retainer_policy._MAIN)
    exec(compile(source, "reference.py", "exec"), globals_)
    reads = iter(((.598, -.064, -.009), (.520, -.064, -.009)))

    def waypoint(_report, phase, target, **kwargs):
        commands.append((phase, target, kwargs))
        return obs

    def hold(joints, *, max_steps):
        waits.append((joints, max_steps))
        return motion

    globals_.update(run_directional_delivery=lambda _report: True, waypoint=waypoint, move_to_joints=hold,
                    read_reclose_tab=lambda *_: next(reads))
    report = {"tab_origin": (.520, -.064, -.009)}
    assert globals_["run_policy"](report)
    pushes = [row for row in commands if row[0].startswith("reclose_push_")]
    assert len(pushes) == count
    assert all(row[2]["contact"] for row in pushes)
    assert commands[1][1][0] > .598 > pushes[0][1][0] > .520
    assert commands[-1][0] == "reclose_clear"
    assert waits == [([0.] * 7, 1)] * d1.CLOSE_TICKS


def test_no_motion_when_public_tab_is_missing():
    globals_ = {}
    source = d1.source_for("R1").removesuffix(retainer_policy._MAIN)
    exec(compile(source, "reference.py", "exec"), globals_)
    globals_.update(run_directional_delivery=lambda _report: True, read_reclose_tab=lambda *_: None)
    report = {"tab_origin": (.520, -.064, -.009)}
    assert not globals_["run_policy"](report)
    assert report["failed_phase"] == "reclose_binding"


def test_preflight_binds_independent_layouts_and_frozen_prefix():
    preflight = d1.preflight()
    assert not preflight["complete_route_available"]
    assert preflight["reference_admission"] == "credible_public_plan"
    assert min(preflight["new_path_joint_margin_rad"].values()) > .5
    requests = preflight["registered_reference_requests"]
    assert [(row["seed"], row["u"]) for row in requests] == [
        (79501, "R1"), (79501, "R2"), (79502, "R1"), (79502, "R2"),
    ]
    assert all(row["partition"] == d1.PARTITION and row["max_steps"] == 1100 and row["timeout_s"] == 210
               for row in requests)


def test_adapter_publishes_new_instruction_without_changing_plant(monkeypatch):
    received = {}
    adapter = SimpleNamespace()

    def make_adapter(recorder, **kwargs):
        received.update(kwargs)
        return adapter

    monkeypatch.setattr(d1.directional, "make_adapter", make_adapter)
    order = d1.public_workorder(d1.GOAL)
    result = d1._adapter(None, goal=d1.GOAL, public_workorder=order, side_view=True, seed=79501)
    assert received["goal"] == d1.LEFT and received["side_view"] is True
    assert result.public_workorder == order
    task = result.registry.resolve("retainer_directional:0")
    assert task.language == order["instruction"]
    assert task.camera_names == d1.retainer_task.TASK.camera_names


def test_reference_early_stop_is_independent_per_layout():
    assignments = [{"seed": seed, "u": role} for seed in d1.LAYOUTS for role in d1.ROLES]
    config = {"requests": assignments, "workers": 2}

    def records(states):
        return [{"assignment": assignment, "disposition": state}
                for assignment, state in zip(assignments, states, strict=True)]

    assert d1.next_wave(config, records(["not_started"] * 4), assignments) == assignments[::2]
    started = records(["compliant", "not_started", "failed", "not_started"])
    assert d1.stage_decision(config, started) == "pending"
    assert d1.next_wave(config, started, assignments[1::2]) == assignments[-1:]
    assert d1.stage_decision(config, records(["compliant", "not_started", "failed", "compliant"])) == "reference_passed"
    assert (d1.stage_decision(config, records(["compliant", "not_started", "failed", "violation"]))
            == "reference_gate_failed")
