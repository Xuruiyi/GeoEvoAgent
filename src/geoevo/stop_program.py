"""Public CaP programs for the blind-stop pilot."""

from __future__ import annotations

import math

from geoevo.r0 import LIFT, STROKE
from geoevo.slider_program import ENTRY

QS = ("empty", "nudge")
US = ("feedback", "routed", "force_negative", "force_positive")

_PROGRAM = """
import math


def slider_center(observation):
    camera = observation.cameras["agentview"]
    rgb, depth = camera.rgb, camera.depth_m
    red = (rgb[:, :, 0] > 1.5 * rgb[:, :, 1]) & (rgb[:, :, 0] > 1.5 * rgb[:, :, 2])
    rows, columns = (red & (depth > 0)).nonzero()
    z = depth[rows, columns]
    k = camera.intrinsics
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    transform = camera.camera_pose.as_matrix()
    base_z = transform[2, 0] * x + transform[2, 1] * y + transform[2, 2] * z + transform[2, 3]
    top = (base_z >= 0.035) & (base_z <= 0.055)
    if len(top.nonzero()[0]) < 8:
        return None
    base_x = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2] * z + transform[0, 3]
    base_y = transform[1, 0] * x + transform[1, 1] * y + transform[1, 2] * z + transform[1, 3]
    xs, ys = sorted(base_x[top].tolist()), sorted(base_y[top].tolist())
    edge = xs[int(0.90 * (len(xs) - 1))]
    y_mid = (ys[int(0.05 * (len(ys) - 1))] + ys[int(0.95 * (len(ys) - 1))]) / 2
    return (edge - 0.022, y_mid, float(z[top][0] / k[1, 1]))


def hand_position(observation):
    position = observation.robot_state.end_effector_poses["primary"].position
    return (float(position[0]), float(position[1]), float(position[2]))


def joints_for_xy(table, x, y):
    radius = min(table[-1][0], max(table[0][0], math.hypot(x, y)))
    yaw = math.atan2(y, x)
    for left, right in zip(table[:-1], table[1:]):
        if radius <= right[0]:
            fraction = (radius - left[0]) / (right[0] - left[0])
            a, b, c = [start + (end - start) * fraction for start, end in zip(left[1], right[1])]
            return (yaw, a, 0.0, b, 0.0, c, 0.785398 + yaw)


def fail(report, phase, reason):
    report["failed_phase"] = phase
    report["motion_error"] = reason


def checked(report, phase, motion):
    if not motion.ok:
        fail(report, phase, str(motion.error))
    return motion.ok


def planar(report, phase, observation, x, y, *, contact=False, clear=False, limit=None):
    target = joints_for_xy(lift_table if clear else stroke_table, x, y)
    motion = move_to_joints(
        target, tolerance=0.022 if contact else 0.015,
        max_steps=limit if limit is not None else (44 if contact else 65)
    )
    after = motion.final_observation
    position = None if after is None else slider_center(after)
    reason = None if motion.ok else motion.error.details.get("reason", str(motion.error))
    report["policy_diagnostics"]["control_events"].append({
        "phase": phase,
        "start_s": observation.timestamp_s,
        "end_s": None if after is None else after.timestamp_s,
        "steps": motion.steps_executed,
        "target_xy_m": (x, y),
        "hand_xyz_m": None if after is None else hand_position(after),
        "slider_xy_m": None if position is None else position[:2],
        "joint_error_rad": motion.final_errors.get("primary"),
        "motion_reason": reason,
    })
    bounded_residual = (
        contact and after is not None and not (motion.terminated or motion.truncated)
        and reason == "joint_convergence_timeout"
    )
    if not (motion.ok or bounded_residual):
        fail(report, phase, str(motion.error))
        return None
    return after


def neutral_probe(report, phase, origin, observation):
    hand = hand_position(observation)
    x, y = origin[0] - 0.062, origin[1]
    if abs(hand[0] - x) > 0.012 or abs(hand[1] - y) > 0.010:
        observation = planar(report, phase + "_approach", observation, x, y)
        if observation is None:
            return None
    observation = planar(report, phase + "_pulse", observation, origin[0] - 0.006, y,
                         contact=True)
    if observation is None:
        return None
    # Read the slider after removing the push, so elastic rebound can separate
    # initial lateral slip from the displacement that remains under no load.
    return planar(report, phase + "_offload", observation, x, y)


def response_direction(origin, position):
    if position is None or position[0] - origin[0] < 0.006:
        return None
    centered = position[1] - origin[1] - threshold_m
    if abs(centered) <= margin_m:
        return None
    return 1 if centered > 0 else -1


def directional_stroke(report, origin, observation, sign):
    diagnostics = report["policy_diagnostics"]
    if diagnostics["first_commit_direction"] is None:
        diagnostics["first_commit_direction"] = sign
    position = slider_center(observation)
    if position is None:
        fail(report, "u_binding", "invalid_public_depth")
        return None, False
    stalled = 0
    for attempt in range(8):
        dx, dy = position[0] - origin[0], position[1] - origin[1]
        travel = (dx + sign * dy) / math.sqrt(2)
        if travel >= 0.084:
            return observation, True
        step_length = min(0.040, max(0.021, 0.113 - travel))
        axis_step = step_length / math.sqrt(2)
        phase = "u_commit" if attempt == 0 else "u_stroke"
        observation = planar(report, phase, observation, position[0] - 0.040 + axis_step,
                             position[1] + sign * axis_step, contact=True)
        if observation is None:
            return None, False
        measured = slider_center(observation)
        if measured is None:
            fail(report, phase, "invalid_public_depth")
            return observation, False
        dx_step = measured[0] - position[0]
        sign_step = sign * (measured[1] - position[1])
        stalled = stalled + 1 if dx_step < 0.004 or sign_step < -0.004 else 0
        position = measured
        if stalled >= 2:
            diagnostics["stall_s"] = observation.timestamp_s
            return observation, travel >= 0.070
    return observation, True


def recover(report, origin, observation):
    diagnostics = report["policy_diagnostics"]
    diagnostics["recovery_started"] = True
    diagnostics["recovery_start_s"] = observation.timestamp_s
    hand = hand_position(observation)
    observation = planar(report, "u_backoff", observation, origin[0] - 0.075, hand[1])
    if observation is None:
        return None
    observation = planar(report, "u_recenter", observation, origin[0] - 0.075, origin[1])
    if observation is not None:
        diagnostics["recovery_completed"] = True
        diagnostics["recovery_end_s"] = observation.timestamp_s
    return observation


def feedback(report, origin, observation, forced=None):
    # Both feedback paths share this exact controller. It may run its own copy
    # of the same centered short probe from the actual observed U entry state.
    diagnostics = report["policy_diagnostics"]
    sign = forced
    if sign is None:
        sign = response_direction(origin, slider_center(observation))
        if sign is None:
            observation = neutral_probe(report, "u_probe", origin, observation)
            if observation is None:
                return None
            sign = response_direction(origin, slider_center(observation))
        if sign is None:
            sign = 1
    else:
        # Align outside the fixture before loading a shoulder. A centered
        # approach would start measuring the mechanism before forced loading.
        observation = planar(report, "u_precontact", observation, origin[0] - 0.062,
                             origin[1] + sign * 0.024)
        if observation is None:
            return None

    observation, advanced = directional_stroke(report, origin, observation, sign)
    if advanced or observation is None or "failed_phase" in report:
        return observation
    observation = recover(report, origin, observation)
    if observation is None:
        return None
    observation = neutral_probe(report, "u_reprobe", origin, observation)
    if observation is None:
        return None
    reread = response_direction(origin, slider_center(observation))
    retry_sign = reread if reread is not None and reread != sign else -sign
    diagnostics["recovery_retry_direction"] = retry_sign
    return directional_stroke(report, origin, observation, retry_sign)[0]


def run_pair(report):
    if not checked(report, "close_gripper", close_gripper()) or not checked(
        report, "prefix", move_to_joints(entry, tolerance=0.015, max_steps=85)
    ):
        return
    before = get_observation("agentview")
    report["before_q"] = before
    origin = slider_center(before)
    if origin is None:
        fail(report, "q_binding", "invalid_public_depth")
        return
    diagnostics = report["policy_diagnostics"]
    diagnostics["before_q_center_m"] = origin[:2]
    report["q_started"] = True
    report["selected_q"] = selected_q
    after = before if selected_q == "empty" else neutral_probe(report, "q", origin, before)
    if after is None:
        return
    report["after_q"] = after
    position = slider_center(after)
    report["readout_resolution_m"] = origin[2]
    report["response"] = None if position is None else position[1] - origin[1]
    diagnostics["after_q_center_m"] = None if position is None else position[:2]
    diagnostics["q_elapsed_s"] = after.timestamp_s - before.timestamp_s
    if position is None:
        fail(report, "u_binding", "invalid_public_depth")
        return
    report["u_started"] = True
    report["selected_u"] = selected_u
    if selected_u == "routed":
        sign = response_direction(origin, position)
        diagnostics["routed_direction"] = sign
        if sign is None:
            fail(report, "u_route", "ambiguous_public_response")
            return
        observation = directional_stroke(report, origin, after, sign)[0]
    else:
        forced = -1 if selected_u == "force_negative" else (1 if selected_u == "force_positive" else None)
        observation = feedback(report, origin, after, forced)
    if observation is None:
        return
    report["after_stroke"] = observation
    if "failed_phase" not in report:
        diagnostics["lift_started"] = True
        hand = hand_position(observation)
        lifted = planar(report, "u_lift", observation, hand[0], hand[1], clear=True)
        if lifted is not None:
            observation = lifted
            diagnostics["clear_height_reached"] = hand_position(lifted)[2] >= 0.103
    report["after_u"] = observation


result = {
    "task_context": get_task_context(),
    "q_started": False,
    "u_started": False,
    "policy_diagnostics": {
        "control_events": [],
        "first_commit_direction": None,
        "recovery_started": False,
        "recovery_completed": False,
        "lift_started": False,
        "clear_height_reached": False,
    },
}
run_pair(result)
"""


def make_program(
    selected_q: str,
    selected_u: str,
    *,
    threshold_m: float = 0.0,
    margin_m: float = 0.0,
) -> str:
    """Compile a pair using only public observations and the common motion tools."""
    if selected_q not in QS or selected_u not in US:
        raise ValueError(f"unknown blind-stop pair {(selected_q, selected_u)}")
    if selected_q == "empty" and selected_u == "routed":
        raise ValueError("the specialist requires a public Q response")
    if not math.isfinite(threshold_m) or not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("response threshold and nonnegative margin must be finite")
    return (
        f"selected_q = {selected_q!r}\nselected_u = {selected_u!r}\n"
        f"threshold_m = {threshold_m!r}\nmargin_m = {margin_m!r}\n"
        f"entry = {ENTRY!r}\nstroke_table = {STROKE!r}\nlift_table = {LIFT!r}\n" + _PROGRAM
    )
