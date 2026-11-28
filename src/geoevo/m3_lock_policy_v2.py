"""Use the observed successful stroke line and verify cap exposure after release."""

from __future__ import annotations

import math

from geoevo.m3_task_policy import public_helpers

VARIANTS = ("feedback", "reference", "adaptive", "short", "forced-negative", "forced-positive")

_PROGRAM = """
def rail_center(observation):
    x, y, z = color_cloud(observation, 0)
    top = (z >= 0.035) & (z <= 0.055)
    xs, ys = sorted(x[top].tolist()), sorted(y[top].tolist())
    if len(xs) < 8:
        return None
    low, high = int(0.05 * (len(ys) - 1)), int(0.95 * (len(ys) - 1))
    front = xs[int(0.90 * (len(xs) - 1))]
    camera = observation.cameras["agentview"]
    pixel_scale = (float(camera.camera_pose.position[2]) - float(z[top][0])) / camera.intrinsics[1, 1]
    return front - 0.022, (ys[low] + ys[high]) / 2, float(pixel_scale)


def rail_move(report, phase, start, x, y, *, contact=False, clear=False):
    table = lift_table if clear else stroke_table
    motion = move_to_joints(
        joints_for_xy(table, x, y), tolerance=0.022 if contact else 0.015,
        max_steps=44 if contact else 75,
    )
    after = motion.final_observation
    position = None if after is None else rail_center(after)
    report["policy_diagnostics"]["rail_events"].append({
        "phase": phase,
        "start_s": start.timestamp_s,
        "end_s": None if after is None else after.timestamp_s,
        "steps": motion.steps_executed,
        "target_xy_m": (x, y),
        "hand_xyz_m": None if after is None else hand_xyz(after),
        "slider_xy_m": None if position is None else position[:2],
    })
    return after if checked(report, phase, motion, contact=contact) else None


def probe(report, phase, origin, observation):
    x, y = origin[0] - 0.062, origin[1]
    hand = hand_xyz(observation)
    if hand[2] > 0.070:
        observation = rail_move(report, phase + "_hover", observation, x, y, clear=True)
        if observation is None:
            return None
    if abs(hand[0] - x) > 0.012 or abs(hand[1] - y) > 0.010 or hand[2] > 0.070:
        observation = rail_move(report, phase + "_approach", observation, x, y)
        if observation is None:
            return None
    observation = rail_move(report, phase + "_pulse", observation, origin[0] - 0.006, y, contact=True)
    if observation is None:
        return None
    return rail_move(report, phase + "_unload", observation, x, y)


def route(origin, response):
    if response is None or response[0] - origin[0] < 0.006:
        return None
    centered = response[1] - origin[1] - threshold_m
    if abs(centered) <= margin_m:
        return None
    return 1 if centered > 0 else -1


def travel(origin, position, sign):
    return ((position[0] - origin[0]) + sign * (position[1] - origin[1])) / math.sqrt(2)


def open_stroke(report, origin, observation, sign, required, short=False):
    x, y = origin[0] - 0.047, origin[1] - sign * 0.013
    if hand_xyz(observation)[2] > 0.070:
        observation = rail_move(report, "u_retry_hover", observation, x, y, clear=True)
        if observation is None:
            return None, False
    observation = rail_move(report, "u_stroke_align", observation, x, y)
    if observation is None:
        return None, False

    # Approach from opposite the branch, then follow the line used by the
    # successful recovery strokes. A steeper first move loads the corner.
    waypoints = ((0.003, 0.016), (0.019, 0.043), (0.034, 0.064))
    if short:
        waypoints += ((0.042, 0.069),)
    else:
        waypoints += ((0.051, 0.081), (0.064, 0.094))
        if required > 0.110:
            waypoints += ((0.071, 0.100),)
    for attempt, (dx, dy) in enumerate(waypoints):
        phase = "u_commit" if attempt == 0 else "u_stroke"
        observation = rail_move(
            report, phase, observation, origin[0] + dx, origin[1] + sign * dy, contact=True,
        )
        if observation is None:
            return None, False
        measured = rail_center(observation)
        if measured is None or attempt < 2:
            continue
        progress = travel(origin, measured, sign)
        if progress >= required:
            return observation, False
        if progress < 0.040:
            report["policy_diagnostics"]["stall_s"] = observation.timestamp_s
            return observation, True
    return observation, False


def recover_direction(report, origin, observation, failed_sign):
    diagnostics = report["policy_diagnostics"]
    diagnostics["recovery_started"] = True
    x = origin[0] - 0.075
    observation = rail_move(report, "u_backoff", observation, x, hand_xyz(observation)[1])
    if observation is not None:
        observation = rail_move(report, "u_recenter", observation, x, origin[1])
    if observation is not None:
        observation = probe(report, "u_reprobe", origin, observation)
    if observation is None:
        return None, None
    reread = route(origin, rail_center(observation))
    sign = reread if reread is not None and reread != failed_sign else -failed_sign
    diagnostics["recovery_completed"] = True
    diagnostics["recovery_retry_direction"] = sign
    return observation, sign


def exposed_cap(observation):
    x, y, z = color_cloud(observation, 2)
    cap = (z >= -0.115) & (z <= -0.045)
    if int(cap.sum()) < 12:
        return None
    xs, ys, zs = (sorted(axis[cap].tolist()) for axis in (x, y, z))
    # The released slider can expose a sliver of the cap without clearing a
    # pressing path. Require useful width from above as well as blue pixels.
    if xs[-1] - xs[0] < 0.013 or ys[-1] - ys[0] < 0.013:
        return None
    overhead = (float(xs[len(xs) // 2]), float(ys[len(ys) // 2]), float(zs[len(zs) // 2]))
    oblique = button_top(observation)
    if oblique is not None and math.hypot(oblique[0] - overhead[0], oblique[1] - overhead[1]) <= 0.015:
        return oblique
    return overhead


def inspect_unloaded(report, origin, observation, sign):
    report["after_stroke"] = observation
    before = rail_center(observation)
    before_travel = None if before is None else travel(origin, before, sign)
    x, y = hand_xyz(observation)[:2]
    observation = rail_move(report, "u_slider_unload", observation, x, y, clear=True)
    if observation is None:
        return None, None
    observation = get_observation(("agentview", "buttonview"))
    top = exposed_cap(observation)
    promising_open = before_travel is not None and before_travel >= 0.064
    if top is None and (promising_open or button_top(observation) is not None):
        # The wrist can occlude the cap from above in one branch even after
        # lifting. Read from behind the fixture before deciding to push again.
        observation = rail_move(
            report, "u_view_clear", observation, origin[0] - 0.075, origin[1], clear=True,
        )
        if observation is None:
            return None, None
        observation = get_observation(("agentview", "buttonview"))
        top = exposed_cap(observation)
    after = rail_center(observation)
    retained = None if after is None else travel(origin, after, sign)
    report["policy_diagnostics"]["unload_checks"].append({
        "timestamp_s": observation.timestamp_s,
        "before_m": before_travel,
        "retained_m": retained,
        "cap_visible": top is not None,
    })
    return observation, top


def operate_successor(report, top):
    if not planar(report, "u_button_hover", top[0], top[1], clear=True):
        return False
    current = button_top(get_observation("buttonview"))
    if current is not None and math.hypot(current[0] - top[0], current[1] - top[1]) <= 0.012:
        top = current
    report["policy_diagnostics"]["button_target_m"] = top
    x, y, z = top
    return (
        move(report, "u_button_approach", pose_joints(x, y, z + 0.035))
        and press_at(report, top, 0.032, tolerance=0.009, max_steps=55)
        and lift_after_press(report, top)
    )


def run_policy(report):
    before = report["before_q"]
    origin = rail_center(before)
    if origin is None:
        return fail(report, "q_binding", "invalid_public_slider_depth")
    report["q_started"] = True
    report["selected_q"] = "nudge" if variant == "adaptive" else "empty"
    report["after_q"] = before
    report["readout_resolution_m"] = origin[2]
    report["response"] = 0.0

    observation = before
    if variant == "adaptive":
        observation = probe(report, "q", origin, observation)
        if observation is None:
            return False
        response = rail_center(observation)
        report["after_q"] = observation
        report["response"] = None if response is None else response[1] - origin[1]
    report["u_started"] = True
    report["selected_u"] = variant

    response = None
    if variant in ("forced-negative", "forced-positive"):
        sign = -1 if variant == "forced-negative" else 1
        observation = rail_move(
            report, "u_precontact", observation, origin[0] - 0.062, origin[1] + sign * 0.024
        )
        routed = None
    else:
        if variant != "adaptive":
            observation = probe(report, "u_probe", origin, observation)
        if observation is None:
            return False
        response = rail_center(observation)
        routed = route(origin, response)
        sign = routed if routed is not None else (
            -1 if response is not None and response[1] < origin[1] else 1
        )
    if observation is None:
        return False

    diagnostics = report["policy_diagnostics"]
    diagnostics["probe_lateral_m"] = None if response is None else response[1] - origin[1]
    diagnostics["first_commit_direction"] = sign
    short = variant == "short"
    required = 0.080 if short else (0.094 if routed == -1 and variant != "reference" else 0.106)
    observation, stalled = open_stroke(report, origin, observation, sign, required, short=short)
    if observation is not None and stalled and not short:
        observation, sign = recover_direction(report, origin, observation, sign)
        if observation is not None:
            observation = open_stroke(report, origin, observation, sign, 0.106)[0]
    if observation is None:
        return False

    observation, top = inspect_unloaded(report, origin, observation, sign)
    if observation is not None and top is None and not short:
        diagnostics["latch_retry_started"] = True
        observation = open_stroke(report, origin, observation, sign, 0.118)[0]
        if observation is not None:
            observation, top = inspect_unloaded(report, origin, observation, sign)
    if observation is None:
        return False
    if top is None:
        retained = diagnostics["unload_checks"][-1]["retained_m"]
        reason = "released_button_not_visible" if retained is not None and retained >= 0.050 else (
            "opening_did_not_remain_after_unload"
        )
        return fail(report, "u_latch_check", reason)
    return operate_successor(report, top)


result = {
    "task_context": get_task_context(),
    "q_started": False,
    "u_started": False,
    "policy_diagnostics": {
        "rail_events": [],
        "tracking_residuals": [],
        "unload_checks": [],
        "first_commit_direction": None,
        "recovery_started": False,
        "recovery_completed": False,
        "latch_retry_started": False,
    },
}
if checked(result, "close_gripper", close_gripper()) and move(result, "prefix", entry, max_steps=85):
    result["before_q"] = get_observation("agentview")
    run_policy(result)
    result["after_u"] = get_observation("agentview")
"""


def make_program(
    variant: str,
    *,
    threshold_m: float = 0.000963,
    margin_m: float = 0.003851,
) -> str:
    """Generate one controller using the same public tools and joint calibration."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown locking rail policy {variant!r}")
    if not math.isfinite(threshold_m) or not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("response threshold and nonnegative margin must be finite")
    settings = f"variant = {variant!r}\nthreshold_m = {threshold_m!r}\nmargin_m = {margin_m!r}\n"
    return settings + public_helpers() + _PROGRAM


source_for = make_program
