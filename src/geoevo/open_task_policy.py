"""Public libraries and development programs for the bounded locked successor."""

from __future__ import annotations

import math

from geoevo.m3_lock_reach_policy import source_for as lock_reach_source

SCREEN_REVISION = "visual-v1"
POLICY_REVISION = "bounded-feedback-v2"

PUBLIC_API = """
Open the red slider at least 75 mm, release it so the latch holds the opening,
then press the exposed blue cap 9–15 mm while the latch bears. Release the cap,
lift clear, and maintain the latch without recontacting the slider. Actual
travel above 15 mm is a constraint violation. Lengths use meters in robot base.
The request has 900 control steps and 240 wall seconds.

The shared driver closes the gripper and reaches the original common entry.
For Q/U proposals the driver runs shared_prepare(report) from that entry,
which opens the rail using public probe/unload/recovery, approaches from the
exposed side, binds the cap and establishes the pre-contact button entry.
q(report) and u(report) run in that same episode at and after that entry.
Return True on success, or use fail(report, phase, public_failure_label).
For free proposals run_policy(report) runs immediately at the common entry.
It may call, edit around or replace the preparation, test, control and exit.
common_policy(report) invokes the common starting program. No true stiffness,
rail identity, native contact, simulator state or step labels are available.

Public observations: get_observation(("agentview", "buttonview")) returns
metric-depth cameras, robot state and timestamp. The first camera is overhead;
the second is oblique. color_cloud, rail_center, button_top and exposed_cap
use RGB-D; the corresponding observations or estimates can be missing.
hand_xyz(observation) gives public end-effector coordinates.
move_to_joints(target, tolerance=0.01, max_steps=120) returns the public motion
result, with final_observation, errors and executed steps. The existing
pose_joints(x, y, z, pitch=0.127) and reach_waypoint(report, phase, target,
contact=False, max_steps=45) implement the calibrated arm motions. For closer
button work reach_waypoint uses the validated 0.28 rad back-tilted approach
with bounded joint tracking. The hold persists while observations are read.

After shared_prepare, report["button_press_site"] is the public XYZ target for
contact, report["button_away_xy"] is the public return path, and report["before_q"]
is the actual two-camera pre-contact observation. press_depth(report, depth)
executes a target at press-site Z minus depth and returns the later public
observation or None. observe_press(report, observation) returns an estimated
visual stroke and end-effector target residual. release_button(report)
performs the public release and staged exit. shallow_probe(report) is the
common 8 mm target command, stores its public residual in report["probe_residual"]
and reports a scalar in meters. Q may replace that response with any finite
meter-valued statistic computable from public evidence. A split chooses low at
response <= threshold; a missing response uses the low control. No extra
action or reset occurs between Q and U. The report also retains public
after_q and after_u observations. All arms may use these helpers or free
public motion, observation and correction logic. public_stroke_m combines a
valid visible reading with a robot-state estimate during camera occlusion.
"""

SHARED_Q = """def q(report):
    return True
"""
INITIAL_QS = {
    "empty": SHARED_Q,
    "shallow": """def q(report):
    if not shallow_probe(report):
        return False
    report["response"] = report["probe_residual"]
    return True
""",
}
INITIAL_US = {
    "feedback": """def u(report):
    return visual_control(report)
""",
    "fallback": """def u(report):
    return bounded_waypoint_control(report)
""",
}
SHARED_FREE_SOURCE = """def run_policy(report):
    if not shared_prepare(report):
        return False
    report["q_started"] = True
    report["selected_q"] = "empty"
    report["after_q"] = report["before_q"]
    report["response"] = 0.0
    report["u_started"] = True
    report["selected_u"] = "feedback"
    return visual_control(report)
"""
_REFERENCE = """def u(report):
    return regulated_control(report)
"""

_PUBLIC_PROGRAM = """
def shared_prepare(report):
    before = report["before_q"]
    origin = rail_center(before)
    if origin is None:
        return fail(report, "rail_binding", "invalid_public_slider_depth")
    observation = probe(report, "rail_probe", origin, before)
    if observation is None:
        return False
    response = rail_center(observation)
    routed = route(origin, response)
    sign = routed if routed is not None else (
        -1 if response is not None and response[1] < origin[1] else 1
    )
    diagnostics = report["policy_diagnostics"]
    diagnostics["probe_lateral_m"] = None if response is None else response[1] - origin[1]
    diagnostics["first_commit_direction"] = sign
    required = 0.094 if routed == -1 else 0.106
    observation, stalled = open_stroke(report, origin, observation, sign, required)
    if observation is not None and stalled:
        observation, sign = recover_direction(report, origin, observation, sign)
        if observation is not None:
            observation = open_stroke(report, origin, observation, sign, 0.106)[0]
    if observation is None:
        return False
    observation, top = inspect_unloaded(report, origin, observation, sign)
    if observation is not None and top is None:
        diagnostics["latch_retry_started"] = True
        observation = open_stroke(report, origin, observation, sign, 0.118)[0]
        if observation is not None:
            observation, top = inspect_unloaded(report, origin, observation, sign)
    if observation is None:
        return False
    if top is None:
        return fail(report, "u_latch_check", "released_button_not_visible")
    return prepare_button_entry(report, top)


def prepare_button_entry(report, top):
    diagnostics = report["policy_diagnostics"]
    plate = rail_center(get_observation(("agentview", "buttonview")))
    x, y, z = top
    diagnostics["side_from_visible_plate"] = plate is not None
    dx, dy = (-1.0, 0.0) if plate is None else (x - plate[0], y - plate[1])
    length = math.hypot(dx, dy)
    if length < 0.030:
        return fail(report, "u_side_binding", "insufficient_public_opening")
    sx, sy = x + 0.032 * dx / length, y + 0.032 * dy / length
    if not reach_waypoint(report, "u_away_high", (sx, sy, 0.144), max_steps=65):
        return False
    observation = get_observation(("agentview", "buttonview"))
    rebound = exposed_cap(observation)
    diagnostics["button_rebind_visible"] = rebound is not None
    if rebound is not None and math.dist(rebound, top) <= 0.012:
        x, y, z = rebound
    diagnostics["button_target_m"] = (x, y, z)
    for height in (0.105, 0.066, 0.027, z + 0.058, z + 0.032):
        if not reach_waypoint(report, "u_away_descent", (sx, sy, height)):
            return False
    x, y = x + 0.012 * dx / length, y + 0.012 * dy / length
    report["button_press_site"] = (x, y, z)
    report["button_away_xy"] = (sx, sy)
    diagnostics["button_press_site_m"] = (x, y, z)
    if not reach_waypoint(report, "u_cap_approach", (x, y, z + 0.032)):
        return False
    if not reach_waypoint(report, "u_cap_prepress", (x, y, z + 0.012)):
        return False
    report["before_q"] = get_observation(("agentview", "buttonview"))
    return True


def press_depth(report, depth):
    x, y, z = report["button_press_site"]
    target = (x, y, z - depth)
    if not reach_waypoint(report, "u_button_press", target, contact=True, max_steps=40):
        return None
    report["last_press_depth"] = depth
    return get_observation(("agentview", "buttonview"))


def observe_press(report, observation):
    z = report["button_press_site"][2]
    tip_height = hand_xyz(observation)[2]
    visible = exposed_cap(observation)
    stroke = None if visible is None else z - visible[2]
    residual = tip_height - (z - report["last_press_depth"])
    report["policy_diagnostics"]["button_public_press"].append(
        [observation.timestamp_s, report["last_press_depth"], stroke, residual]
    )
    return stroke, residual


def shallow_probe(report):
    observation = press_depth(report, 0.008)
    if observation is None:
        return False
    stroke, residual = observe_press(report, observation)
    report["probe_stroke"] = stroke
    report["probe_residual"] = residual
    diagnostics = report["policy_diagnostics"]
    diagnostics["shallow_hand_height_residual_m"] = residual
    diagnostics["first_press_visible_travel_m"] = stroke
    diagnostics["shallow_probe_end_s"] = observation.timestamp_s
    return True


def release_button(report):
    x, y, z = report["button_press_site"]
    sx, sy = report["button_away_xy"]
    if not reach_waypoint(report, "u_button_release", (x, y, z + 0.032), max_steps=65):
        return False
    for height in (0.010, 0.054, 0.098, 0.142):
        if not reach_waypoint(report, "u_button_clear", (sx, sy, height)):
            return False
    return True


def visual_control(report):
    if "probe_residual" not in report and not shallow_probe(report):
        return False
    stroke = report["probe_stroke"]
    for depth in (0.014, 0.026):
        if stroke is not None and stroke >= 0.009:
            break
        observation = press_depth(report, depth)
        if observation is None:
            return False
        stroke = observe_press(report, observation)[0]
    return release_button(report)


def bounded_waypoint_control(report):
    if "probe_residual" not in report and not shallow_probe(report):
        return False
    stroke = report["probe_stroke"]
    if stroke is None or stroke < 0.009:
        observation = press_depth(report, 0.014)
        if observation is None:
            return False
        observe_press(report, observation)
    return release_button(report)


def regulated_control(report):
    if "probe_residual" not in report and not shallow_probe(report):
        return False
    stroke, residual = report["probe_stroke"], report["probe_residual"]
    depth = report["last_press_depth"]
    for attempt in range(12):
        # Same-pose archive estimates indicated that the closed jaw contacts
        # slightly below the public site. Fine adjustments limit overshoot
        # and the depth increment follows the measured joint tracking error.
        estimated = depth - residual + 0.0025 if stroke is None else stroke
        if estimated >= 0.011:
            return release_button(report)
        next_depth = min(0.034, depth + min(0.004, max(0.0015, 1.35 * (0.011 - estimated))))
        if next_depth == depth:
            break
        depth = next_depth
        observation = press_depth(report, depth)
        if observation is None:
            return False
        stroke, residual = observe_press(report, observation)
    return release_button(report)
"""

_ROUTER = """
def run_policy(report):
    if not shared_prepare(report):
        return False
    report["q_started"] = True
    report["selected_q"] = q_name
    q_ok = q(report)
    report["after_q"] = get_observation(("agentview", "buttonview"))
    if not q_ok:
        return False
    reading = report.get("response")
    if reading is None or not math.isfinite(reading):
        reading = None
    report["response"] = 0.0 if q_name == "empty" and reading is None else reading
    report["u_started"] = True
    if threshold is not None and reading is not None and reading > threshold:
        report["selected_u"] = high_name
        return u_high(report)
    report["selected_u"] = low_name
    return u_low(report)
"""

_BOUNDED_CONTROLS = """
def public_stroke_m(depth, visible, residual):
    return depth - residual + 0.0025 if visible is None else visible


def waypoint_control(report, depths):
    if "probe_residual" not in report and not shallow_probe(report):
        return False
    visible, residual = report["probe_stroke"], report["probe_residual"]
    for depth in depths:
        minimum = 0.0095 if visible is None else 0.009
        if public_stroke_m(report["last_press_depth"], visible, residual) >= minimum:
            break
        if depth <= report["last_press_depth"]:
            continue
        observation = press_depth(report, depth)
        if observation is None:
            return False
        visible, residual = observe_press(report, observation)
    return release_button(report)


def visual_control(report):
    return waypoint_control(report, (0.012, 0.016, 0.020, 0.024))


def bounded_waypoint_control(report):
    return waypoint_control(report, (0.012,))
"""


_BOUNDED_REFERENCE = """
def regulated_control(report):
    if "probe_residual" not in report and not shallow_probe(report):
        return False
    stroke, residual = report["probe_stroke"], report["probe_residual"]
    depth = report["last_press_depth"]
    for attempt in range(12):
        estimated = public_stroke_m(depth, stroke, residual)
        if estimated >= 0.011:
            return release_button(report)
        next_depth = min(0.034, depth + min(0.004, max(0.0015, 1.35 * (0.011 - estimated))))
        if next_depth == depth:
            break
        depth = next_depth
        observation = press_depth(report, depth)
        if observation is None:
            return False
        stroke, residual = observe_press(report, observation)
    return release_button(report)
"""

_MAIN = """
result = {
    "task_context": get_task_context(),
    "q_started": False,
    "u_started": False,
    "policy_diagnostics": {
        "rail_events": [],
        "reach_events": [],
        "tracking_residuals": [],
        "unload_checks": [],
        "button_public_press": [],
        "first_commit_direction": None,
        "recovery_started": False,
        "recovery_completed": False,
        "latch_retry_started": False,
    },
}
if checked(result, "close_gripper", close_gripper()) and move(
    result, "prefix", entry, max_steps=85
):
    result["before_q"] = get_observation(("agentview", "buttonview"))
    if not run_policy(result) and "failed_phase" not in result:
        fail(result, "policy", "policy_returned_failure")
    result["after_u"] = get_observation(("agentview", "buttonview"))
"""


def public_helpers(*, revision: str = POLICY_REVISION):
    source = lock_reach_source("feedback", 2)
    if revision == SCREEN_REVISION:
        public = _PUBLIC_PROGRAM
    elif revision == POLICY_REVISION:
        public = _PUBLIC_PROGRAM[:_PUBLIC_PROGRAM.index("def visual_control(")] + _BOUNDED_CONTROLS
    else:
        raise ValueError(f"Unknown bounded-lock policy revision {revision!r}")
    return source[:source.index("def operate_successor(")] + public


def compile_free(source: str, *, revision: str = POLICY_REVISION) -> str:
    return "\n".join((public_helpers(revision=revision), source, _MAIN))


def compile_route(
    q_source: str,
    low_source: str,
    high_source: str | None = None,
    *,
    q_name: str,
    low_name: str,
    high_name: str | None = None,
    threshold: float | None = None,
    revision: str = POLICY_REVISION,
) -> str:
    split = high_source is not None
    if split != (high_name is not None) or split != (threshold is not None):
        raise ValueError("A split requires its high control, name and threshold")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("A response threshold must be finite")
    settings = (
        f"q_name = {q_name!r}\nlow_name = {low_name!r}\n"
        f"high_name = {high_name!r}\nthreshold = {threshold!r}\n"
    )
    controls = low_source + "\nu_low = u\n"
    if high_source is not None:
        controls += high_source + "\nu_high = u\n"
    return compile_free("\n".join((settings, q_source, controls, _ROUTER)), revision=revision)


def source_for(variant: str, revision: str = SCREEN_REVISION) -> str:
    if variant == "reference":
        source = _REFERENCE if revision == SCREEN_REVISION else _BOUNDED_REFERENCE + _REFERENCE
        return compile_route(SHARED_Q, source, q_name="empty", low_name=variant, revision=revision)
    if variant == "strong":
        return compile_free(SHARED_FREE_SOURCE, revision=revision)
    if variant == "fallback":
        return compile_route(
            SHARED_Q, INITIAL_US["fallback"], q_name="empty", low_name=variant, revision=revision
        )
    raise ValueError(f"Unknown bounded-lock development variant {variant!r}")
