from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from cap_harness.contracts import ErrorCode
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutionResult, ProgramExecutor
from geoevo import alignment_policy, experiments, retainer_policy
from geoevo.workorder_events import (
    decision,
    execution_evidence,
    handoff,
    observation,
    project_alignment,
    terminal,
)


def test_observation_and_execution_have_independent_failure_states():
    late = observation(
        "read", phase="entry", source="fixture", frame="robot0_base", units={"offset": "m"},
        sampled_step=4, available_step=8, valid=True, validity_domain="visible marker",
    )
    used = decision(
        "opening", reading=late, decision_step=6, commitment_step=7, actual_action_index=8, execution_ok=False,
    )
    assert (used["read_status"], used["action_status"], used["actual_action_index"]) == ("late", "execution_failed", 8)
    missed = decision(
        "entry", reading=None, decision_step=6, commitment_step=None, actual_action_index=None, execution_ok=False,
    )
    assert (missed["read_status"], missed["action_status"]) == ("missing_read", "not_reached")
    rejected = decision(
        "entry", reading=late, decision_step=8, commitment_step=8, actual_action_index=None,
        execution_ok=False, attempted=True,
    )
    assert (rejected["read_status"], rejected["action_status"]) == ("timely", "execution_failed")


@pytest.mark.parametrize(("ready", "checked", "start", "delivered", "expected"), [
    (True, 8, 8, True, "completed"),
    (False, 8, 8, True, "false_ready"),
    (True, 9, None, False, "expired"),
    (True, 8, 9, True, "expired"),
    (True, 8, 8, False, "successor_failed"),
    (True, 8, None, False, "not_reached"),
])
def test_same_run_handoff_reconciles_claim_and_native_evidence(ready, checked, start, delivered, expected):
    record = handoff(
        readiness={"stable": True, "clear": True}, ready_step=5, valid_through_step=8,
        checked_step=checked, successor_start_step=start, native_ready=ready, successor_success=delivered,
    )
    assert record["status"] == expected


@pytest.mark.parametrize(("source", "wrapper"), [
    (alignment_policy.source_for("C"), alignment_policy.with_structured_handoff),
    (retainer_policy.source_for("empty", "feedback"), retainer_policy.with_structured_handoff),
])
def test_augmented_frozen_program_keeps_the_normal_driver(source, wrapper):
    augmented = wrapper(source)
    validation = ProgramExecutor(ToolRegistry()).execute_program(augmented)
    assert validation.error.code is ErrorCode.EXECUTION_FAILED
    assert "get_task_context" in validation.error.message
    assert "def handoff_gate" in augmented and "workorder_handoff" in augmented


def test_retainer_rechecks_current_state_before_issuing_pick():
    source = retainer_policy.with_structured_handoff(retainer_policy.source_for("empty", "feedback"))
    namespace = {}
    exec(source.removesuffix(retainer_policy._MAIN), namespace)
    ready = SimpleNamespace(timestamp_s=1.0)
    camera = SimpleNamespace(timestamp_s=1.0)
    robot = SimpleNamespace(base_frame="robot0_base")
    current = SimpleNamespace(timestamp_s=1.0, cameras={"agentview": camera}, robot_state=robot)
    picked = []
    targets = {0: (.07, 0, 0), 1: (.2, 0, 0)}

    def pick(report, cube):
        picked.append(cube)
        return True

    namespace.update(
        finish_open=lambda report: ready,
        get_observation=lambda camera: current,
        get_task_context=lambda: SimpleNamespace(metadata={"public_workorder": {"stability": {"steps": 3}}}),
        target_on=lambda obs, channel: targets[channel],
        hand_xyz=lambda obs: (0, 0, .1),
        pick_place=pick,
    )

    def start():
        return {"tab_origin": (0, 0, 0), "policy_diagnostics": {
            "pushes": [{"load_tab_m": (.07, 0, 0), "offload_cube_m": (.2, 0, 0)}],
        }}

    report = start()
    assert namespace["common_successor"](report)
    assert picked == [(.2, 0, 0)]
    assert report["policy_diagnostics"]["workorder_handoff"]["successor_start_step"] == 20
    current.timestamp_s = 1.2
    report = start()
    assert not namespace["common_successor"](report)
    assert report["failed_phase"] == "handoff_recheck" and report["motion_error"] == "expired"
    assert len(picked) == 1


def test_alignment_rechecks_bound_workpiece_before_moving_successor():
    source = alignment_policy.with_structured_handoff(alignment_policy.source_for("C"))
    namespace = {}
    exec(source.removesuffix(alignment_policy._DRIVER), namespace)
    declared = {
        "step": 8, "datum_m": (.1, 0, 0), "receiver_m": (.2, .1, 0), "center_m": (.1, 0, 0),
        "datum_yaw_rad": .03, "yaw_error_rad": .02, "position_error_m": .002,
        "valid": True, "stable": True, "clear": True, "grasp_ready": True,
    }
    rebound = dict(declared)
    camera = SimpleNamespace(timestamp_s=.4)
    current = SimpleNamespace(timestamp_s=.4, cameras={"agentview": camera})
    commands = []

    def carry(report, reading, target, yaw, action):
        commands.append((reading["center_m"], target, yaw, action))
        return True

    namespace.update(
        get_observation=lambda camera: current,
        get_task_context=lambda: SimpleNamespace(metadata={"public_workorder": {"stability": {"steps": 4}}}),
        legacy_bind=lambda report, obs, phase: dict(rebound),
        hand_xyz=lambda observation: (0, 0, .15),
        legacy_carry_place=carry,
    )

    def start():
        return {"policy_diagnostics": {}, "workorder": {"position_tolerance_m": .018, "yaw_tolerance_rad": .14}}

    report = start()
    assert namespace["carry_place"](report, declared, None, None, "C")
    assert commands == [((.1, 0, 0), (.2, .1, 0), .05, "C")]
    rebound["center_m"] = (.15, 0, 0)
    report = start()
    assert not namespace["carry_place"](report, declared, None, None, "C")
    assert report["failed_phase"] == "handoff_recheck"
    assert report["policy_diagnostics"]["workorder_handoff"]["readiness"]["same_workpiece"] is False
    assert len(commands) == 1


def test_alignment_rebind_preserves_reading_that_triggered_frozen_fallback():
    unread = {"step": 0, "valid": False, "frame": "robot0_base", "camera_timestamp_s": 0.0}
    rebound = {"step": 4, "valid": True, "frame": "robot0_base", "camera_timestamp_s": 0.2}
    projected = project_alignment({
        "run_id": "fixture", "case_id": "fallback", "planned": {"goal": "alignment_source"},
        "host_evaluation": {"score": {"actual_first_contact": {"step": 5, "action": "C"}}, "final": {}},
        "public_policy_diagnostics": {
            "decision": {
                "step": 0, "readout": unread, "rebound_readout": rebound, "selected": "C", "candidate": "C",
                "selector": {"action": "C", "reason": "invalid_or_out_of_scope"},
            },
            "commands": [{"role": "align_grasp", "begin_step": 4, "end_step": 7}],
        },
    })
    action = projected["decisions"][0]
    assert action["observation_id"] == "entry_rebind" and action["read_status"] == "timely"
    assert action["controller"]["frozen_selection"] == {
        "observation_id": "entry", "action": "C", "reason": "invalid_or_out_of_scope", "fallback_to_C": True,
    }
    assert projected["observations"][0]["valid"] is False


def test_alignment_receiver_placement_and_final_clearance_are_independent():
    receiver = (0.2, 0.1, 0.8)
    trace = [
        {
            "step": step, "position_m": receiver, "hand_m": (0.2, 0.1, 0.88),
            "receiver_contact": True, "grasp": False, "contact": False,
            "supported": True, "up_z": 1.0, "linear_speed_m_s": 0.0, "angular_speed_rad_s": 0.0,
        }
        for step in range(5, 10)
    ]
    projected = project_alignment({
        "run_id": "fixture", "case_id": "clearance", "planned": {"goal": "alignment_position"},
        "host_evaluation": {
            "score": {
                "native_handoff": {"qualified": True},
                "successor": {"lift_step": 3, "placed_and_clear": False},
            },
            "final": {"alignment_samples": trace, "receiver_m": receiver},
        },
    })
    outcome = projected["terminal"]
    assert outcome["predecessor_met"] and outcome["successor_success"]
    assert outcome["native_successor_evidence"]["stable_receiver_placement"]
    assert outcome["final_clear"] is False and outcome["success"] is False


@pytest.mark.parametrize(("native_ready", "full_success"), [(True, True), (False, False)])
def test_ordinary_episode_receipt_uses_contract_without_replacing_native_score(
    monkeypatch, tmp_path, native_ready, full_success,
):
    from cap_harness import api, run
    from geoevo import robosuite_bridge

    class FakeRecorder:
        def __init__(self, **kwargs):
            self.root = tmp_path / "record"
            (self.root / "trace").mkdir(parents=True)
            (self.root / "logs").mkdir()
            self.events = (self.root / "trace/events.jsonl").open("w", encoding="utf-8")
            self.run_id = "fixture-run"
            self.timing = SimpleNamespace(measure=lambda phase: nullcontext())
            self.serializer = SimpleNamespace(dump=lambda path, value: path.write_text(json.dumps(value)))
            self.terminal_reason = None
            self.truncated = False

        def finalize(self, **result):
            self.events.close()
            outcome.update(result)

        def close_incomplete(self, exc):
            self.events.close()

    endpoint = {"slider_open": True, "hand_clear": True}

    class FixtureAdapter:
        @property
        def native_env(self):
            return self

        def endpoint(self):
            return endpoint

        def reset(self, task, seed):
            return object()

        def check_success(self):
            return True

        def close(self):
            pass

    outcome = {}
    monkeypatch.setattr(experiments, "RunRecorder", FakeRecorder)
    monkeypatch.setattr(robosuite_bridge, "read_public_sample", lambda observation: {})
    monkeypatch.setattr(api, "CapApi", lambda *args, **kwargs: SimpleNamespace(get_task_context=dict))
    monkeypatch.setattr(
        run, "run_program_with_api", lambda **kwargs: ProgramExecutionResult(True, {}, "", ()),
    )

    def projector(pair):
        return execution_evidence(
            pair, observations=[], decisions=[],
            handoff=handoff(
                readiness={"clear": True}, ready_step=5, checked_step=5, valid_through_step=7,
                successor_start_step=5, native_ready=native_ready, successor_success=True,
            ),
            terminal=terminal(
                predecessor_met=native_ready, final_clear=True, successor_required=True,
                successor_success=True, process_violations=[],
            ),
        )

    experiments.execute_episode(
        experiments.ExperimentRequest("fixture"), tmp_path,
        adapter_factory=lambda *args, **kwargs: FixtureAdapter(), host_project=projector,
    )
    pair = json.loads((tmp_path / "record/pair.json").read_text())
    assert pair["host_evaluation"]["endpoint_success"] is True
    assert pair["host_evaluation"]["workorder_contract_success"] is full_success
    assert outcome["task_success"] is full_success
    assert pair["workorder_execution"]["terminal"]["completed_success"] is full_success
    assert pair["failure_reason"] == (None if full_success else "false_ready")
