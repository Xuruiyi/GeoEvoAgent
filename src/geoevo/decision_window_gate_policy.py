"""Public RGB-D feedback for the rolling-workpiece diversion gate."""

from __future__ import annotations

import math

from geoevo.retainer_policy import public_helpers as retainer_helpers

POLICY_REVISION = "diversion-public-v1"
PUBLIC_API = """
Set the magenta chute with the red handle, push the yellow release, and leave the
green workpiece stably in the blue receiver with the hand clear. Coordinates are
meters in the Panda base. Use get_observation("agentview"), move_to_joints,
open_gripper and close_gripper. You may probe, wait, reverse, rebind or recover
the released workpiece. No native contact, condition, seed or host scores are public.

visible(observation, name) returns a calibrated RGB-D position for handle, release,
chute, target or payload. gate_motion(report, x_displacement, phase) moves the
handle toward a signed absolute displacement from entry and withdraws. trial(report,
direction) makes a bounded lateral probe and saves the observed chute Y response.
common_successor(report, direction) can probe, assess, reverse and recover.
complete(report, direction, phase) explicitly sets a first direction, checks and
corrects the setting using public feedback, then releases and recovers if needed.
A Q defines q(report) and may set a finite response. A U defines u(report).
A free source defines run_policy(report). The same fixed entry closes the hand
and binds all visible parts. Helpers and allowed actions are the same for all routes.
"""
PUBLIC_EVIDENCE = (
    "Public diagnostics preserve RGB-D-based decisions with observation time, measured"
    " chute Y response, selected direction, and waypoint timestamps."
)
INITIAL_QS = {
    "empty": "def q(report):\n    return True\n",
    "probe_forward": "def q(report):\n    return trial(report, 1)\n",
    "probe_back": "def q(report):\n    return trial(report, -1)\n",
}
INITIAL_US = {
    "forward_first": 'def u(report):\n    return common_successor(report, 1)\n',
    "back_first": 'def u(report):\n    return common_successor(report, -1)\n',
}
SHARED_FREE_SOURCE = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = "empty"
    mark(report, "after_q", report["before_q"])
    report["u_started"] = True
    report["selected_u"] = "strong"
    return common_successor(report, 1)
'''


def public_diagnostics(report, label, number, numbers):
    return {
        "decisions": [
            [label(row.get("phase")), number(row.get("at_s")), number(row.get("reading_m")),
             number(row.get("direction")), label(row.get("next_action"))]
            for row in report.get("decisions", [])[-10:] if isinstance(row, dict)
        ],
        "waypoints": [
            [label(row.get("phase")), number(row.get("end_s")), numbers(row.get("hand_m"))]
            for row in report.get("waypoints", [])[-8:] if isinstance(row, dict)
        ],
    }


_RETAINER = retainer_helpers()
_COMMON = (
    _RETAINER[:_RETAINER.index("def push_unload(")]
    + _RETAINER[_RETAINER.index("def pick_place("):_RETAINER.index("def common_successor(")]
)
_TASK_HELPERS = '''
def mark(report, name, observation):
    if observation is not None:
        report[name] = observation
        report["policy_diagnostics"]["phase_s"][name] = observation.timestamp_s
    return observation


def visible(observation, name):
    camera = observation.cameras["agentview"]
    red, green, blue = (camera.rgb[:, :, i].astype("float64") for i in range(3))
    if name == "handle":
        mask = (red > 1.70 * green) & (red > 1.75 * blue)
    elif name == "release":
        mask = (red > 2.15 * blue) & (green > 1.70 * blue) & (red > 60) & (green > 55)
    elif name == "chute":
        mask = (red > 1.55 * green) & (blue > 1.55 * green) & (red > 60) & (blue > 50)
    elif name == "payload":
        mask = (green > 1.60 * red) & (green > 1.55 * blue)
    elif name == "target":
        mask = (blue > 1.48 * green) & (blue > 1.70 * red)
    else:
        return None
    depth = camera.depth_m
    rows, cols = (mask & (depth > 0)).nonzero()
    if len(rows) < 5:
        return None
    depths = depth[rows, cols]
    k = camera.intrinsics
    dx = (cols - k[0, 2]) * depths / k[0, 0]
    dy = (rows - k[1, 2]) * depths / k[1, 1]
    base = camera.camera_pose.as_matrix()
    bx, by, bz = [
        base[i, 0] * dx + base[i, 1] * dy + base[i, 2] * depths + base[i, 3]
        for i in range(3)
    ]
    heights = sorted(bz.tolist())
    top = heights[int(0.84 * (len(heights) - 1))]
    top_points = bz >= top - (0.008 if name == "payload" else 0.004)
    xs, ys = sorted(bx[top_points].tolist()), sorted(by[top_points].tolist())
    return xs[len(xs) // 2], ys[len(ys) // 2], top


def decision(report, phase, observation, reading, direction, action):
    report["policy_diagnostics"]["decisions"].append({
        "phase": phase, "at_s": observation.timestamp_s, "reading_m": reading,
        "direction": direction, "next_action": action,
    })


def chute_response(report, observation):
    tip = visible(observation, "chute")
    return None if tip is None else tip[1] - report["origins"]["chute"][1]


def push(report, name, displacement, phase):
    origin = report["origins"][name]
    current = visible(get_observation("agentview"), name)
    if current is None:
        fail(report, phase + "_binding", name + "_unobserved")
        return None, None
    x, y, top = current
    target = origin[0] + displacement
    direction = 1 if target >= x else -1
    # Approach from the side that can exert the chosen signed force.
    near = x - direction * 0.063
    high = top + 0.122
    contact_z = top - 0.039
    if waypoint(report, phase + "_stage", (near, y, high)) is None:
        return None, None
    if waypoint(report, phase + "_engage", (near, y, contact_z)) is None:
        return None, None
    loaded = waypoint(
        report, phase + "_push", (target - direction * 0.020, y, contact_z),
        contact=True, max_steps=65,
    )
    if loaded is None:
        return None, None
    if waypoint(report, phase + "_withdraw", (near, y, contact_z)) is None:
        return loaded, None
    clear = waypoint(report, phase + "_clear", (near, y, high))
    return loaded, clear


def gate_motion(report, displacement, phase):
    return push(report, "handle", displacement, phase)


def trial(report, direction):
    loaded, after = gate_motion(report, direction * 0.020, "q")
    if after is None:
        return False
    reading = chute_response(report, after)
    report["response"] = reading
    report["trial_direction"] = direction
    mark(report, "q_loaded", loaded)
    mark(report, "after_q", after)
    decision(report, "q_observed", after, reading, direction, "continue_from_same_episode")
    return True


def settle(report, source, ticks):
    joints = source.robot_state.joint_positions["primary"]
    observation = source
    for tick in range(ticks):
        action = move_to_joints(joints, tolerance=0.03, max_steps=1)
        observation = action.final_observation
        if observation is None or action.terminated or action.truncated:
            fail(report, "settle", "settle_interrupted")
            return None
    return observation


def release(report):
    mark(report, "before_release", get_observation("agentview"))
    ignored, cleared = push(report, "release", 0.061, "release")
    if cleared is None:
        return False
    after = settle(report, cleared, 38)
    if after is None:
        return False
    mark(report, "after_stroke", after)
    center = visible(after, "payload")
    pad = report["pad_origin"]
    if center is None:
        return fail(report, "receiver_binding", "green_workpiece_unobserved")
    if abs(center[0] - pad[0]) < 0.041 and abs(center[1] - pad[1]) < 0.036 and center[2] < pad[2] + 0.038:
        return True
    mark(report, "recovery_binding", after)
    decision(report, "receiver_feedback", after, None, 0, "recover_workpiece")
    # Same manipulation chain available to every controller. Only recover a
    # released workpiece, using its current RGB-D binding.
    support = report["origins"]["payload"]
    if center[0] < support[0] + 0.075:
        return fail(report, "release", "workpiece_still_on_entry_support")
    if not pick_place(report, center):
        return False
    return settle(report, get_observation("agentview"), 12) is not None


def complete(report, direction, phase):
    ignored, after = gate_motion(report, direction * 0.045, phase + "_first")
    if after is None:
        return False
    mark(report, "gate_first_setting", after)
    response = chute_response(report, after)
    if response is None:
        return fail(report, phase + "_feedback", "magenta_chute_unobserved")
    if response < 0.021:
        reverse = -direction if response < -0.007 else direction
        decision(report, phase + "_feedback", after, response, reverse, "redirect_before_release")
        ignored, after = gate_motion(report, reverse * 0.047, phase + "_redirect")
        if after is None:
            return False
        direction = reverse
        response = chute_response(report, after)
    mark(report, "gate_final_setting", after)
    if response is None or response < 0.021:
        return fail(report, phase + "_final", "chute_did_not_reach_observed_receiver_side")
    decision(report, phase + "_release", after, response, direction, "release")
    return release(report)


def common_successor(report, first_direction):
    response = report["response"]
    if response is not None and abs(response) >= 0.007 and report.get("trial_direction") in (-1, 1):
        direction = report["trial_direction"] if response > 0 else -report["trial_direction"]
        decision(report, "q_feedback", report["after_q"], response, direction, "set_chute")
        return complete(report, direction, "control")
    # The ordinary controller can inline exactly the low-load probe and
    # feedback that the explicit Q path uses. Both first preferences are legal.
    loaded, after = gate_motion(report, first_direction * 0.020, "inline")
    if after is None:
        return False
    mark(report, "inline_loaded", loaded)
    response = chute_response(report, after)
    direction = -first_direction if response is not None and response < -0.007 else first_direction
    decision(report, "inline_feedback", after, response, direction, "set_chute")
    return complete(report, direction, "control")
'''

_MAIN = '''
result = {
    "task_context": get_task_context(), "q_started": False, "u_started": False,
    "response": None, "policy_diagnostics": {"waypoints": [], "decisions": [], "phase_s": {}},
    "readout_resolution_m": 0.006,
}
if not close_gripper().ok:
    fail(result, "entry_close", "gripper_close_failed")
else:
    start = mark(result, "before_q", get_observation("agentview"))
    result["origins"] = {
        name: visible(start, name) for name in ("handle", "release", "chute", "payload", "target")
    }
    result["pad_origin"] = result["origins"]["target"]
    if any(position is None for position in result["origins"].values()):
        result["policy_diagnostics"]["entry_bindings"] = result["origins"]
        fail(result, "entry_binding", "required_color_unobserved")
    elif not run_policy(result) and "failed_phase" not in result:
        fail(result, "policy", "policy_returned_failure")
    mark(result, "after_u", get_observation("agentview"))
'''
_ROUTER = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = q_name
    if not q(report):
        return False
    if "after_q" not in report:
        mark(report, "after_q", get_observation("agentview"))
    response = report["response"]
    high = threshold is not None and response is not None and response > threshold
    report["u_started"] = True
    report["selected_u"] = high_name if high else low_name
    return high_control(report) if high else low_control(report)
'''
_REFERENCE = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = trial_name
    if not trial(report, 1):
        return False
    response = report["response"]
    if response is None:
        return fail(report, "reference", "q_chute_response_missing")
    direction = 1 if response > threshold else -1
    report["u_started"] = True
    report["selected_u"] = "reference"
    decision(report, "q_choice", report["after_q"], response, direction, "set_chute")
    return complete(report, direction, "reference")
'''


def public_helpers():
    return "\n".join((_COMMON, _TASK_HELPERS))


def compile_free(source):
    return "\n".join((public_helpers(), source, _MAIN))


def compile_route(q_source, low_source, high_source=None, *, q_name, low_name,
                  high_name=None, threshold=None):
    split = high_source is not None
    if split != (high_name is not None) or split != (threshold is not None):
        raise ValueError("A split requires a high control, name and threshold")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("The response threshold must be finite")
    settings = (
        f"q_name = {q_name!r}\nlow_name = {low_name!r}\n"
        f"high_name = {high_name!r}\nthreshold = {threshold!r}\n"
    )
    controls = low_source + "\nlow_control = u\n"
    if high_source is not None:
        controls += high_source + "\nhigh_control = u\n"
    return compile_free("\n".join((settings, q_source, controls, _ROUTER)))


def source_for(q, u, *, threshold=None):
    if u == "strong":
        return compile_free(SHARED_FREE_SOURCE)
    if u == "reference":
        if q != "probe_forward" or threshold is None or not math.isfinite(threshold):
            raise ValueError("Reference requires the preregistered trial and calibrated threshold")
        values = f"trial_name = {q!r}\nthreshold = {threshold!r}\n"
        return compile_free(values + _REFERENCE)
    return compile_route(INITIAL_QS[q], INITIAL_US[u], q_name=q, low_name=u)
