"""Test the frozen public program and first-wave native acceptance without stepping MuJoCo."""

from dataclasses import asdict
from types import SimpleNamespace

from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from geoevo import gate_egress_policy as policy
from geoevo import gate_egress_program as batch
from geoevo import gate_egress_report as score
from geoevo.gate_egress_geometry import public
from geoevo.gate_egress_timing import action_sites
from geoevo.m3_supplement import read

FAKE_VISION = '''
bindings = {"handle": 0, "release": 0}
landmarks = {
    "handle": (.5, .12, .018), "release": (.5, -.12, .018),
    "chute": (.54, .04, .066), "target": (.58, .07, .02), "payload": (.48, .02, .03),
}

def visible(observation, name):
    if name == "payload" and bindings["release"] >= 3:
        return (.62, -.08, .03)
    return landmarks[name]

def chute_response(report, observation):
    return .024

def bound_handle(observation, name, origin):
    bindings[name] += 1
    if bindings[name] == 2:
        return None
    if bindings[name] == 3:
        return (origin[0] + (.036 if name == "release" else .021), origin[1], origin[2])
    return origin
'''


class PublicStub:
    def __init__(self, *, fail_first_motion=False):
        self.steps = 0
        self.fail_first_motion = fail_first_motion
        self.joints = [0.] * 7

    def observation(self, camera="agentview"):
        assert camera == "agentview"
        state = SimpleNamespace(
            end_effector_poses={"primary": SimpleNamespace(position=(.45, .08, .07), quaternion_wxyz=(1, 0, 0, 0))},
            joint_positions={"primary": self.joints},
        )
        return SimpleNamespace(timestamp_s=self.steps / 20, robot_state=state)

    def _motion(self, steps, *, failure=False):
        self.steps += steps
        error = SimpleNamespace(details={"reason": "joint_convergence_timeout"}, message="bounded test") if failure else None
        return SimpleNamespace(
            ok=not failure, steps_executed=steps, terminated=False, truncated=False, error=error,
            final_observation=self.observation(), final_errors={"primary": .10 if failure else 0.0},
        )

    def move(self, joints, tolerance, max_steps):
        self.joints = list(joints)
        assert tolerance in (.007, .017, .03)
        assert max_steps + self.steps <= 799
        return self._motion(max_steps if self.fail_first_motion else 1, failure=self.fail_first_motion)

    def gripper(self):
        assert self.steps + 30 <= 799
        return self._motion(30)

    @staticmethod
    def context():
        return {"goal": "release_to_marked_receiver"}

    def execute(self, q, u, **kwargs):
        source = policy.source_for(q, u, **kwargs)
        registry = ToolRegistry()
        for name, func in {
            "get_task_context": self.context, "get_observation": self.observation,
            "close_gripper": self.gripper, "open_gripper": self.gripper, "move_to_joints": self.move,
        }.items():
            registry.register(func, name=name, layer="shared", capability="offline-test", public=True)
        probe = source.index("result = {")
        result = ProgramExecutor(registry).execute_program(source[:probe] + FAKE_VISION + source[probe:])
        assert result.ok, result.error
        return result.result


def test_compiled_entry_actions_use_carry_and_strict_original_tolerances():
    stub = PublicStub()
    result = stub.execute("empty", "forward_first", entry_check=True)
    diag = result["policy_diagnostics"]
    assert "failed_phase" not in result
    assert list(score._action_cost(diag["actions"], stub.steps)) == [
        "entry_close", "inline_stage", "inline_engage", "inline_push", "inline_unload",
        "inline_lift", "inline_clear", "release_stage", "release_engage", "release_push",
        "release_unload", "release_lift", "release_clear", "settle",
    ]
    stages = {waypoint["phase"]: waypoint for waypoint in diag["waypoints"]}
    assert stages["inline_stage"]["segment_limit"] == 192
    assert stages["inline_engage"]["segment_limit"] == 192 + 56 - 1
    assert stages["inline_push"]["tolerance_rad"] == .007
    assert stages["inline_lift"]["tolerance_rad"] == .017
    assert stages["settle"]["steps"] == 38
    assert diag["push_readouts"][0]["loaded_handle_m"] is None
    assert diag["push_readouts"][0]["clear_s"] < stages["release_stage"]["start_s"] + .05


def test_failed_joint_target_stops_without_extra_actions_or_tolerance_relaxation():
    stub = PublicStub(fail_first_motion=True)
    result = stub.execute("empty", "forward_first", entry_check=True)
    assert stub.steps == 222
    assert result["failed_phase"] == "inline_stage"
    assert result["motion_error"] == "joint_convergence_timeout"
    assert len(result["policy_diagnostics"]["actions"]) == 2


def test_full_reference_uses_bounded_public_recovery_actions():
    stub = PublicStub()
    result = stub.execute("probe_forward", "reference", threshold=0.0)
    diag = result["policy_diagnostics"]
    assert "failed_phase" not in result
    costs = score._action_cost(diag["actions"], stub.steps)
    assert costs["pick_open"] == costs["pick_close"] == costs["place_release"] == 30
    assert costs["settle"] == 38
    assert costs["recovery_settle"] == 12
    assert any(row["next_action"] == "recover_workpiece" for row in diag["decisions"])


def test_no_extra_step_entry_and_full_assignments():
    cfg = read(batch.CONFIG)
    expected_sites = [("command_segment", "move_to_joints"), ("gripper_action", "close_gripper"),
                      ("gripper_action", "open_gripper")]
    requests = {}
    for name in batch.PANELS:
        spec = batch.panel_spec(cfg, name, threshold=0.0)
        rows = [r for stage in spec["stages"]
                for r in batch.planned_requests(spec, stage, goal=batch.GOAL, version=batch.VERSION)]
        requests[name] = [asdict(r) for r in rows]
        for stage in spec["stages"].values():
            for path in stage["paths"]:
                source = policy.source_for(*path["args"], **path["kwargs"])
                assert action_sites(source) == expected_sites
                assert public(source).usable_steps == 799
    assert [len(requests[name]) for name in batch.PANELS] == [2, 6, 8, 12, 4, 8]
    assert len({(r["seed"], r["condition"], r["u"])
                for name in ("entry-first", "entry-rest") for r in requests[name]}) == 8


def test_false_gate_order_from_earlier_yellow_pad_contact_is_rejected():
    red = {"step": 3, "substep": 1, "directed_normal_x": -1.0}
    yellow = {"step": 9, "substep": 2, "directed_normal_x": 1.0}
    row = {
        "design": ["empty", "back_first"], "termination": "program_completed", "constraints": [],
        "state": "undetermined_failure",
        "strokes": {
            "inline": {"first_planned_fingerpad_contact": red, "slide_before_m": 0.,
                       "slide_loaded_m": -.016, "slide_clear_m": -.012, "public_clear_delta_m": -.013,
                       "public": {"clear_chute_y_delta_m": -.018, "clear_s": .4}},
            "release": {"first_planned_fingerpad_contact": yellow, "slide_before_m": 0., "slide_loaded_m": .04},
        },
        "host_events": {"stopper_cleared": {"step": 11, "substep": 4, "stopper_m": -.040},
                        "support_departure": {"step": 11, "substep": 5}},
        "load_bearing_contact_summary": [
            {"other_geom": "release_tab", "gripper_surface": "fingerpad", "first": yellow},
        ],
        "planned_pad_contacts": {"inline": [red], "release": [yellow]},
    }
    criteria = read(batch.CONFIG)["entry_criteria"]
    assert score._entry_evidence(row, criteria)["entry_qualified"]
    row["load_bearing_contact_summary"][0]["first"] = dict(yellow, step=8)
    assert not score._entry_evidence(row, criteria)["entry_qualified"]
    row["load_bearing_contact_summary"][0]["first"] = yellow
    row["planned_pad_contacts"]["inline"] = [dict(red, directed_normal_x=.1)]
    assert not score._entry_evidence(row, criteria)["entry_qualified"]
