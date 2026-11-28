"""Public policies for the spring-return slider, passive latch, and button."""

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
    position = rail_center(observation)
    if position is None:
        fail(report, "u_stroke_binding", "invalid_public_slider_depth")
        return None, False
    if hand_xyz(observation)[2] > 0.070:
        x, y = position[0] - 0.062, position[1]
        observation = rail_move(report, "u_retry_hover", observation, x, y, clear=True)
        if observation is not None:
            observation = rail_move(report, "u_retry_approach", observation, x, y)
        if observation is None:
            return None, False

    stalled = 0
    for attempt in range(7):
        progress = travel(origin, position, sign)
        if progress >= required:
            return observation, False
        step_cap = 0.025 if short and progress > 0.048 else 0.040
        step = min(step_cap, max(0.021, required + 0.027 - progress)) / math.sqrt(2)
        phase = "u_commit" if attempt == 0 else "u_stroke"
        observation = rail_move(
            report, phase, observation, position[0] - 0.040 + step,
            position[1] + sign * step, contact=True,
        )
        if observation is None:
            return None, False
        measured = rail_center(observation)
        if measured is None:
            fail(report, phase, "invalid_public_slider_depth")
            return None, False
        dx = measured[0] - position[0]
        dy = sign * (measured[1] - position[1])
        stalled = stalled + 1 if dx < 0.004 or dy < -0.004 else 0
        position = measured
        if stalled >= 2:
            report["policy_diagnostics"]["stall_s"] = observation.timestamp_s
            return observation, travel(origin, measured, sign) < 0.060
    return observation, travel(origin, position, sign) < 0.060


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


def inspect_unloaded(report, origin, observation, sign):
    report["after_stroke"] = observation
    before = rail_center(observation)
    x, y = hand_xyz(observation)[:2]
    observation = rail_move(report, "u_slider_unload", observation, x, y, clear=True)
    if observation is None:
        return None, None
    observation = get_observation(("agentview", "buttonview"))
    after = rail_center(observation)
    retained = None if after is None else travel(origin, after, sign)
    top = button_top(observation)
    report["policy_diagnostics"]["unload_checks"].append({
        "timestamp_s": observation.timestamp_s,
        "before_m": None if before is None else travel(origin, before, sign),
        "retained_m": retained,
        "successor_visible": top is not None,
    })
    return observation, top if retained is not None and retained >= 0.064 else None


def operate_successor(report, top):
    report["policy_diagnostics"]["button_target_m"] = top
    x, y, z = top
    return (
        planar(report, "u_button_hover", x, y, clear=True)
        and move(report, "u_button_approach", pose_joints(x, y, z + 0.035))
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
    required = 0.075 if short else (0.090 if routed == -1 and variant != "reference" else 0.106)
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
        reason = "released_button_not_visible" if retained is not None and retained >= 0.064 else (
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
