"""Public CaP programs for the retainer task."""

from __future__ import annotations

import math

from geoevo.m3_task_policy import _HELPERS as PANDA_HELPERS

POLICY_REVISION = "retainer-public-v4"
PUBLIC_API = """
Open the red carrier at least 60 mm by pushing its red tab, unload the gripper
from it, then pick the green cube from its actual location and place it on the
blue pad. Release it and lift clear. Do not knock the cube off its tray before
picking or push the tray beyond 105 mm. The horizon is 1100 steps and 210 wall
seconds. Meters and poses are in the robot base.

The public camera agentview provides RGB-D, calibration and public robot state.
target_on(observation, channel) returns the XYZ of the red tab (0), green cube
(1) or blue pad (2), or None. hand_xyz(observation), pose_joints(x, y, z), and
waypoint(report, phase, target, contact=False, max_steps=50) use the calibrated
Panda joint controller. move_to_joints, get_observation, open_gripper and
close_gripper are available to all methods. Any nonterminal joint tracking
residual during contact can be inspected and corrected with public feedback.

The driver closes the gripper at the normal closed-carrier entry and captures
report["before_q"]. q(report) runs there and can return a finite meter-valued
response in report["response"]. trial(report, stroke) physically pushes and
unloads; it stores the final public readout. U follows in the same episode and
can choose any legal public action, including repeating trials and rebinding.
finish_open(report) pushes to the full opening and unloads. pick_place(report,
center) approaches, picks, lifts, transfers, releases and clears. A complete
free proposal defines run_policy(report) and can also call common_policy.
fail(report, phase, message) records a public failure and returns False.
No native contact, true condition label, seed or scoring state is public.
"""

SHARED_Q = "def q(report):\n    return True\n"
INITIAL_QS = {
    "empty": SHARED_Q,
    "short_release": "def q(report):\n    return trial(report, 0.030)\n",
    "long_release": "def q(report):\n    return trial(report, 0.049)\n",
}
INITIAL_US = {
    "feedback": "def u(report):\n    return common_successor(report)\n",
    "indexed": "def u(report):\n    return indexed_successor(report)\n",
}
SHARED_FREE_SOURCE = """
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = "empty"
    report["after_q"] = report["before_q"]
    report["response"] = 0.0
    report["u_started"] = True
    report["selected_u"] = "feedback"
    return common_successor(report)
"""

_PANDA_JOINT_SOURCE = PANDA_HELPERS[
    PANDA_HELPERS.index("def pose_joints("):PANDA_HELPERS.index("def planar(")
]

_HELPERS = """
import math


def fail(report, phase, message):
    report["failed_phase"] = phase
    report["motion_error"] = message
    return False


def hand_xyz(observation):
    pose = observation.robot_state.end_effector_poses["primary"]
    return tuple(float(entry) for entry in pose.position)


def target_on(observation, channel):
    camera = observation.cameras["agentview"]
    rgb = camera.rgb
    depth = camera.depth_m
    dominant = rgb[:, :, channel]
    mask = ((depth > 0) & (dominant > 1.65 * rgb[:, :, (channel + 1) % 3])
            & (dominant > 1.65 * rgb[:, :, (channel + 2) % 3]))
    rows, columns = mask.nonzero()
    z = depth[rows, columns]
    if len(z) < 8:
        return None
    k = camera.intrinsics
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    t = camera.camera_pose.as_matrix()
    wx = t[0, 0] * x + t[0, 1] * y + t[0, 2] * z + t[0, 3]
    wy = t[1, 0] * x + t[1, 1] * y + t[1, 2] * z + t[1, 3]
    wz = t[2, 0] * x + t[2, 1] * y + t[2, 2] * z + t[2, 3]
    heights = sorted(wz.tolist())
    top = heights[int(0.85 * (len(heights) - 1))]
    upper = wz >= top - 0.004
    xs = sorted(wx[upper].tolist())
    ys = sorted(wy[upper].tolist())
    return (xs[len(xs) // 2], ys[len(ys) // 2], top)


def waypoint(report, phase, target, contact=False, max_steps=65, turned=False):
    joints = pose_joints(*target)
    if turned:
        joints = joints[:6] + (joints[6] + math.pi / 2,)
    motion = move_to_joints(
        joints, tolerance=0.007 if contact else 0.017, max_steps=max_steps,
    )
    after = motion.final_observation
    hand = None if after is None else hand_xyz(after)
    reason = None if motion.ok else motion.error.details.get("reason")
    report["policy_diagnostics"]["waypoints"].append({
        "phase": phase, "target_m": target, "hand_m": hand,
        "end_s": None if after is None else after.timestamp_s,
        "steps": motion.steps_executed, "reason": reason,
    })
    bounded_cartesian = hand is not None and math.dist(hand, target) <= 0.016
    residual = ((contact or bounded_cartesian) and after is not None
                and not (motion.terminated or motion.truncated)
                and reason == "joint_convergence_timeout")
    if not (motion.ok or residual):
        fail(report, phase, "joint_tracking_" + str(reason))
        return None
    return after


def push_unload(report, stroke, prefix):
    origin = report["tab_origin"]
    current = target_on(get_observation("agentview"), 0)
    if current is None:
        fail(report, prefix + "_binding", "red_tab_unobserved")
        return None
    x, y, z = current
    near = x - 0.079
    if waypoint(report, prefix + "_stage", (near, y, z + 0.072)) is None:
        return None
    if waypoint(report, prefix + "_engage", (near, y, z - 0.039)) is None:
        return None
    pushed = waypoint(report, prefix + "_push", (origin[0] - 0.024 + stroke, y, z - 0.039),
                      contact=True, max_steps=60)
    if pushed is None:
        return None
    under_load = target_on(pushed, 0)
    if waypoint(report, prefix + "_unload", (origin[0] - 0.079, y, z - 0.039)) is None:
        return None
    after = waypoint(report, prefix + "_clear", (origin[0] - 0.079, y, z + 0.085))
    if after is None:
        return None
    unloaded = target_on(after, 0)
    cube = target_on(after, 1)
    report["policy_diagnostics"]["pushes"].append({
        "phase": prefix, "stroke_command_m": stroke, "load_s": pushed.timestamp_s,
        "offload_s": after.timestamp_s, "load_tab_m": under_load,
        "offload_tab_m": unloaded, "offload_cube_m": cube,
    })
    return after


def trial(report, stroke):
    after = push_unload(report, stroke, "q")
    if after is None:
        return False
    tab = target_on(after, 0)
    report["response"] = None if tab is None else tab[0] - report["tab_origin"][0]
    return True


def finish_open(report):
    after = push_unload(report, 0.085, "u_open")
    if after is not None:
        report["after_stroke"] = after
    return after


def pick_place(report, center):
    if center is None:
        return fail(report, "pick_binding", "green_cube_unobserved")
    pad = report["pad_origin"]
    x, y, z = center
    report["policy_diagnostics"]["pickup_target_m"] = center
    if not open_gripper().ok:
        return fail(report, "pick_open", "gripper_open_failed")
    if waypoint(report, "pick_above", (x, y, z + 0.158), turned=True) is None:
        return False
    if waypoint(report, "pick_hover", (x, y, z + 0.043), turned=True) is None:
        return False
    if waypoint(report, "pick_descend", (x, y, z - 0.012), turned=True) is None:
        return False
    if not close_gripper().ok:
        return fail(report, "pick_close", "gripper_close_failed")
    lifted = waypoint(report, "pick_lift", (x, y, z + 0.133), turned=True)
    if lifted is None:
        return False
    if waypoint(report, "place_above", (pad[0], pad[1], z + 0.133), turned=True) is None:
        return False
    if waypoint(report, "place_descend", (pad[0], pad[1], pad[2] + 0.030), turned=True) is None:
        return False
    if not open_gripper().ok:
        return fail(report, "place_release", "gripper_release_failed")
    return waypoint(report, "place_clear", (pad[0], pad[1], pad[2] + 0.225), turned=True) is not None


def common_successor(report):
    off = finish_open(report)
    return off is not None and pick_place(report, target_on(off, 1))


def indexed_successor(report):
    off = finish_open(report)
    if off is None:
        return False
    x, y, z = report["cube_origin"]
    response = report["response"]
    parked = report["selected_q"] == "empty" or response is None or response >= 0.017
    tab = target_on(off, 0)
    offset = 0.080 if tab is None else max(0.0, tab[0] - report["tab_origin"][0])
    if parked:
        offset = max(0.060, offset)
    cube = target_on(off, 1)
    return pick_place(report, (x + offset, y, z) if cube is None else (x + offset, cube[1], cube[2]))


def common_policy(report):
    return common_successor(report)
"""

_MAIN = """
result = {
    "task_context": get_task_context(), "q_started": False, "u_started": False,
    "response": None, "policy_diagnostics": {"waypoints": [], "pushes": []},
}
if not close_gripper().ok:
    fail(result, "entry_close", "gripper_close_failed")
else:
    start = get_observation("agentview")
    result["before_q"] = start
    result["tab_origin"] = target_on(start, 0)
    result["cube_origin"] = target_on(start, 1)
    result["pad_origin"] = target_on(start, 2)
    if any(result[key] is None for key in ("tab_origin", "cube_origin", "pad_origin")):
        fail(result, "entry_binding", "required_color_unobserved")
    elif not run_policy(result) and "failed_phase" not in result:
        fail(result, "policy", "policy_returned_failure")
    result["after_u"] = get_observation("agentview")
"""

_ROUTER = """
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = q_name
    ok = q(report)
    report["after_q"] = get_observation("agentview")
    if not ok:
        return False
    if q_name == "empty":
        report["response"] = 0.0
    response = report["response"]
    report["u_started"] = True
    high = threshold is not None and response is not None and response > threshold
    report["selected_u"] = high_name if high else low_name
    return high_control(report) if high else low_control(report)
"""


def public_helpers():
    return _PANDA_JOINT_SOURCE + _HELPERS


def compile_free(source):
    return "\n".join((public_helpers(), source, _MAIN))


def compile_route(q_source, low_source, high_source=None, *, q_name, low_name, high_name=None, threshold=None):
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


def source_for(q, u):
    if u == "reference":
        return compile_route(INITIAL_QS[q], INITIAL_US["feedback"], q_name=q, low_name=u)
    if u == "strong":
        return compile_free(SHARED_FREE_SOURCE)
    return compile_route(INITIAL_QS[q], INITIAL_US[u], q_name=q, low_name=u)


_STRUCTURED_HANDOFF = '''
def common_successor(report):
    off = finish_open(report)
    if off is None:
        return False
    stability = get_task_context().metadata["public_workorder"]["stability"]
    ready = round(off.timestamp_s * 20)
    deadline = ready + stability.get("max_start_delay_steps", stability["steps"])
    current = get_observation("agentview")
    checked = round(current.timestamp_s * 20)
    sampled = round(current.cameras["agentview"].timestamp_s * 20)
    tab = target_on(current, 0)
    cube = target_on(current, 1)
    stroke = report["policy_diagnostics"]["pushes"][-1]
    loaded = stroke["load_tab_m"]
    previous_cube = stroke["offload_cube_m"]
    readiness = {
        "fresh_geometry": ready <= sampled <= checked,
        "opening_observed": loaded is not None and loaded[0] - report["tab_origin"][0] >= .054,
        "clear": tab is not None and hand_xyz(current)[2] >= tab[2] + .060,
        "rebound_payload": previous_cube is not None and cube is not None
                           and math.dist(previous_cube, cube) <= .012,
    }
    status = handoff_gate(all(readiness.values()), ready, deadline, checked)
    claim = {
        "readiness": readiness, "ready_step": ready, "valid_through_step": deadline,
        "checked_step": checked, "status": status,
        "reading": {
            "sampled_step": sampled,
            "available_step": checked, "frame": current.robot_state.base_frame, "tab_m": tab, "cube_m": cube,
        },
    }
    report["policy_diagnostics"]["workorder_handoff"] = claim
    if status != "ready":
        return fail(report, "handoff_recheck", status)
    claim["successor_start_step"] = checked
    return pick_place(report, cube)
'''


def with_structured_handoff(source):
    """Reuse the frozen feedback route with a public timed pickup gate."""
    from geoevo.workorder_events import PUBLIC_HANDOFF_SOURCE

    if not source.endswith(_MAIN) or INITIAL_US["feedback"] not in source:
        raise ValueError("Source is missing the frozen retainer feedback route")
    return source.removesuffix(_MAIN) + PUBLIC_HANDOFF_SOURCE + _STRUCTURED_HANDOFF + _MAIN
