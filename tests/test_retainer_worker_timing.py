import ast
import json
from types import SimpleNamespace

import pytest

from geoevo.retainer_directional_policy import BOUNDED_RETAINED_RELEASE, PUBLIC_FEEDBACK, source_for
from geoevo.retainer_worker_timing import trace_timing


@pytest.mark.parametrize(("widths", "opened", "count"), [([.40, .95], True, 2), ([.94] * 30, False, 30)])
def test_retained_release_waits_for_measured_opening(widths, opened, count):
    source = source_for("C", c_profile=PUBLIC_FEEDBACK, control_profile=BOUNDED_RETAINED_RELEASE)
    tree = ast.parse(source)
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "open_until_clear")
    assert 'open_until_clear(report, "pickup_open")' in source
    assert 'open_until_clear(report, "place_release")' in source

    calls = []

    def set_grippers(positions):
        calls.append(positions)
        state = SimpleNamespace(gripper_positions={"primary": widths[len(calls) - 1]})
        return SimpleNamespace(ok=True, final_observation=SimpleNamespace(robot_state=state, step=100 + len(calls)))

    namespace = {"set_grippers": set_grippers, "control_step": lambda obs: obs.step}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "<retained release>", "exec"), namespace)
    report = {"policy_diagnostics": {}}
    assert namespace["open_until_clear"](report, "place_release") is opened
    assert calls == [{"primary": 1.0}] * count
    rows = [{"phase": "place_release", "first_action_step": 101, "end_step": 102,
             "steps": 2, "gripper_position": .95}] if opened else []
    assert report["policy_diagnostics"].get("gripper_openings", []) == rows


def test_interrupted_release_records_native_ticks_without_inventing_completion(tmp_path):
    trace = tmp_path / "trace/events.jsonl"
    trace.parent.mkdir()
    episode = tmp_path / "episode/steps.jsonl"
    episode.parent.mkdir()
    samples = [{"step_index": step, "robot_state": {"gripper_positions": {"primary": width}}}
               for step, width in [(1, .6), (2, .8), (3, .96)]]
    episode.write_text("\n".join(json.dumps(row) for row in samples))
    event = {"category": "program", "event": "span_start", "span_id": "1", "name": "open_gripper",
             "timestamp": "2026-11-26T16:51:26.737910Z", "simulator_time_s": 0.0}
    trace.write_text(json.dumps(event))
    row = {"run": str(tmp_path), "run_id": "run-known", "steps": 3, "termination": "wall_timeout",
           "wall_s": 210.07, "assignment": {"timeout_s": 210}}
    timing = trace_timing(row)
    assert timing["worker_seconds"] == 210
    assert timing["supervisor_tail_s"] == .07
    assert timing["incomplete_call"]["recorded_control_steps"] == 3
    assert timing["open_gripper_intervals"][0]["first_measured_open_step"] == 3
    assert timing["open_gripper_intervals"][0]["command_returned"] is False
    assert timing["scored_place_step"] is None
    assert timing["scored_final_clear"] is None
