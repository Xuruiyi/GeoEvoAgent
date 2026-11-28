"""Public RGB-D beam binding, bounded lift, and transport programs."""

from __future__ import annotations

from geoevo.retainer_policy import public_helpers as retainer_helpers

READOUT_FLOOR_M = .006
DECISION_THRESHOLD_M = .008
TRIAL_RISE_M = .018
REGRIP_OFFSET_M = .049
TURNED = False

PUBLIC_API = """
Pick up the grey beam and place it flat centered on the blue pad, release and
clear. Both colored tips and the pad are available via agentview RGB-D. The
motor commands and observations are in the ordinary Panda CaP interface.
Beam geometry, not physical condition, is public. Tip height difference is
green minus red in robot base meters. get_observation works whenever needed.
Q and U share one episode. Reference and starting policy may use slow lifting,
rebind either marker, put back and regrasp or adapt while approaching the pad.
"""
INITIAL_QS = {
    "empty": "def q(report):\n    return True\n",
    "trial": "def q(report):\n    return shallow_test(report)\n",
}
INITIAL_US = {
    "feedback": "def u(report):\n    return carry(report, True)\n",
    "center": "def u(report):\n    return carry(report, False)\n",
}
SHARED_FREE_SOURCE = """
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = "empty"
    report["after_q"] = report["before_q"]
    report["u_started"] = True
    report["selected_u"] = "strong"
    return carry(report, True)
"""

_HELPERS = """
def beam_marks(observation):
    red = target_on(observation, 0)
    green = target_on(observation, 1)
    if red is None or green is None:
        return None
    span = math.dist(red, green)
    if not 0.113 <= span <= 0.161:
        return None
    return red, green


def beam_center(marks):
    red, green = marks
    return tuple((r + g) / 2 for r, g in zip(red, green))


def jaw_waypoint(report, phase, point, max_steps=65):
    return waypoint(report, phase, point, max_steps=max_steps, turned=turned)


def bind_readout(report, observation, phase):
    marks = beam_marks(observation)
    response = None
    center = None
    if marks is not None:
        red, green = marks
        center = beam_center(marks)
        response = green[2] - red[2] - report["entry_tip_difference_m"]
    report["policy_diagnostics"]["readouts"].append({
        "phase": phase, "timestamp_s": observation.timestamp_s, "valid": marks is not None,
        "response_m": response, "beam_center_m": center, "tip_positions_m": marks,
    })
    return response, center


def clamp_at(report, point, label):
    x, y, z = point
    grip = (x, y, z - .012)
    if not open_gripper().ok:
        return fail(report, label, "gripper_open_failed")
    if jaw_waypoint(report, label + "_above", (x, y, z + .117)) is None:
        return False
    if jaw_waypoint(report, label + "_hover", (x, y, z + .042)) is None:
        return False
    if jaw_waypoint(report, label + "_descend", grip) is None:
        return False
    if not close_gripper().ok:
        return fail(report, label, "gripper_close_failed")
    report["grip"] = grip
    report["policy_diagnostics"]["grasps"].append({"phase": label, "target_m": grip})
    return True


def shallow_test(report):
    if not clamp_at(report, report["origin"], "q_grasp"):
        return False
    x, y, z = report["grip"]
    test = jaw_waypoint(report, "q_lift", (x, y, z + trial_rise_m), max_steps=30)
    if test is None:
        return False
    response, test_center = bind_readout(report, test, "q_lift")
    report["response"] = response
    return True


def put_back(report, response):
    x, y, z = report["grip"]
    if jaw_waypoint(report, "put_back", (x, y, z), max_steps=40) is None:
        return False
    if not open_gripper().ok:
        return fail(report, "put_back_release", "gripper_open_failed")
    clear = jaw_waypoint(report, "put_back_clear", (x, y, z + .105))
    if clear is None:
        return False
    marks = beam_marks(clear)
    if marks is None:
        return fail(report, "regrasp_binding", "beam_tips_unobserved")
    red, green = marks
    center = beam_center(marks)
    tip = red if response > 0 else green
    fraction = regrip_offset_m / .068
    grasp = tuple(c + fraction * (t - c) for c, t in zip(center, tip))
    return clamp_at(report, grasp, "regrasp")


def carry(report, adaptive):
    if "grip" not in report and not clamp_at(report, report["origin"], "u_grasp"):
        return False
    adjusted = False
    response = report["response"]
    if adaptive and response is not None and abs(response) >= decision_threshold_m:
        if not put_back(report, response):
            return False
        adjusted = True

    x, y, z = report["grip"]
    for rise in (.014, .030, .053):
        sample = jaw_waypoint(report, "normal_lift", (x, y, z + rise), max_steps=38)
        if sample is None:
            return False
        response, center = bind_readout(report, sample, "normal_lift")
        if adaptive and not adjusted and response is not None and abs(response) >= decision_threshold_m:
            if not put_back(report, response):
                return False
            x, y, z = report["grip"]
            adjusted = True
        elif adaptive and center is not None and center[2] < report["origin"][2] + rise - .020:
            # Attempt a lawful rebind if the workpiece has not followed the hand.
            if adjusted:
                return fail(report, "normal_lift", "beam_failed_to_follow_regrasp")
            retry = jaw_waypoint(report, "rebind_clear", (x, y, z + .11))
            marks = None if retry is None else beam_marks(retry)
            if marks is None or not clamp_at(report, beam_center(marks), "rebind_grasp"):
                return fail(report, "rebind_grasp", "beam_unavailable_for_recovery")
            x, y, z = report["grip"]
            adjusted = True

    lifted = jaw_waypoint(report, "carry_lift", (x, y, z + .118))
    if lifted is None:
        return False
    report["after_stroke"] = lifted
    carry_response, center = bind_readout(report, lifted, "carry_lift")
    hand = hand_xyz(lifted)
    if adaptive and center is not None:
        dx, dy = hand[0] - center[0], hand[1] - center[1]
    else:
        dx = x - report["origin"][0]
        dy = y - report["origin"][1]
    px, py, pz = report["pad"]
    tx, ty = px + dx, py + dy
    if jaw_waypoint(report, "carry_above_pad", (tx, ty, z + .118)) is None:
        return False
    if jaw_waypoint(report, "place_descend", (tx, ty, pz + .034)) is None:
        return False
    if not open_gripper().ok:
        return fail(report, "place_release", "gripper_release_failed")
    return jaw_waypoint(report, "place_clear", (tx, ty, pz + .224)) is not None
"""

_MAIN = """
result = {
    "task_context": get_task_context(), "q_started": False, "u_started": False,
    "response": None, "readout_resolution_m": readout_floor_m,
    "policy_diagnostics": {"waypoints": [], "readouts": [], "grasps": []},
}
start = get_observation("agentview")
result["before_q"] = start
marks = beam_marks(start)
result["pad"] = target_on(start, 2)
if marks is None or result["pad"] is None:
    fail(result, "entry_binding", "required_rgbd_marker_unobserved")
else:
    result["origin"] = beam_center(marks)
    result["entry_tip_difference_m"] = marks[1][2] - marks[0][2]
    if not run_policy(result) and "failed_phase" not in result:
        fail(result, "policy", "policy_returned_failure")
result["after_u"] = get_observation("agentview")
"""

_ROUTER = """
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = q_name
    passed = q(report)
    report["after_q"] = get_observation("agentview")
    if not passed:
        return False
    response = report["response"]
    high = threshold is not None and response is not None and response > threshold
    report["u_started"] = True
    report["selected_u"] = high_name if high else low_name
    return high_control(report) if high else low_control(report)
"""


def public_helpers():
    base = retainer_helpers()
    helpers = base[:base.index("def push_unload(")]
    constants = (
        f"turned = {TURNED!r}\ntrial_rise_m = {TRIAL_RISE_M!r}\n"
        f"regrip_offset_m = {REGRIP_OFFSET_M!r}\n"
        f"decision_threshold_m = {DECISION_THRESHOLD_M!r}\n"
        f"readout_floor_m = {READOUT_FLOOR_M!r}\n"
    )
    return helpers + constants + _HELPERS


def compile_free(source):
    return "\n".join((public_helpers(), source, _MAIN))


def compile_route(q_source, low_source, high_source=None, *, q_name, low_name, high_name=None, threshold=None):
    import math

    split = high_source is not None
    if split != (high_name is not None) or split != (threshold is not None):
        raise ValueError("A split requires a high control, name and threshold")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("The response threshold must be finite")
    settings = f"q_name = {q_name!r}\nlow_name = {low_name!r}\nhigh_name = {high_name!r}\nthreshold = {threshold!r}\n"
    controls = low_source + "\nlow_control = u\n"
    if high_source is not None:
        controls += high_source + "\nhigh_control = u\n"
    return compile_free("\n".join((settings, q_source, controls, _ROUTER)))


def source_for(q, u):
    if u == "strong" and q == "empty":
        return compile_free(SHARED_FREE_SOURCE)
    if u == "reference" and q == "trial":
        return compile_route(INITIAL_QS[q], INITIAL_US["feedback"], q_name=q, low_name=u)
    return compile_route(INITIAL_QS[q], INITIAL_US[u], q_name=q, low_name=u)
