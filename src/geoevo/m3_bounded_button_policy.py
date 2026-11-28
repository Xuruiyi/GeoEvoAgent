"""Public CaP controls for the bounded-travel M3 spring-button supplement."""

from __future__ import annotations

import math

from geoevo.m3_bounded_button import PRESS_LIMIT_M, PRESS_TRAVEL_M, TASK
from geoevo.m3_task_policy import compile_free as compile_v6

PROBES = ("empty", "shallow")
CONTROLS = ("feedback", "shallow", "deep")
SHALLOW_COMMAND_M = 0.012
DEEP_COMMAND_M = 0.032
PUBLIC_OPEN_TRAVEL_M = 0.075

PUBLIC_API = f"""
{TASK.language}

All programs use the same public Panda joint commands, RGB-D from agentview and
buttonview, and measured arm poses and motion results. Shared helpers use the
red slider's change in visible front x to check opening. The optional bounded
shallow trial occurs after opening and button approach. Free policies can take
the same action inline, check progress, correct it, and lift clear. The public
shallow response is measured final hand z minus the commanded z, in meters.
The 12 mm and 32 mm commands specify hand target offsets below the observed cap.
The button's actual travel depends on gripper contact and the spring.
"""

_HELPERS = """
def prepare_bounded_button(report):
    start = slider_top(report["before_q"])
    if not shared_open(report):
        return None
    exposed = get_observation("agentview")
    opened = slider_top(exposed)
    if opened is None:
        opened = slider_top(report["after_stroke"])
    if opened is None or opened[0] - start[0] < public_open_travel_m:
        fail(report, "button_wait_for_open", "slider_opening_not_confirmed")
        return None
    report["policy_diagnostics"]["visible_slider_travel_m"] = opened[0] - start[0]
    return approach_button(report)


def visible_cap_travel(top, observation):
    pressed = button_top(observation)
    if pressed is None or math.hypot(top[0] - pressed[0], top[1] - pressed[1]) > 0.014:
        return None
    return top[2] - pressed[2]


def checked_press(report, phase, motion, top):
    if checked(report, phase, motion, contact=True):
        return True
    if motion.final_observation is not None and not (motion.terminated or motion.truncated):
        diagnostics = report["policy_diagnostics"]
        error = report["motion_error"]
        diagnostics["press_failure_clearance"] = lift_after_press(report, top)
        fail(report, phase, error)
    return False


def bounded_shallow(report, top):
    x, y, z = top
    target_z = z - shallow_command_m
    motion = move_to_joints(pose_joints(x, y, target_z), tolerance=0.015, max_steps=44)
    if not checked_press(report, "button_shallow_press", motion, top):
        return None
    observed = motion.final_observation
    measured_z = hand_xyz(observed)[2]
    diagnostics = report["policy_diagnostics"]
    diagnostics["shallow_target_z_m"] = target_z
    diagnostics["shallow_measured_z_m"] = measured_z
    diagnostics["shallow_hand_height_residual_m"] = measured_z - target_z
    diagnostics["shallow_visible_travel_m"] = visible_cap_travel(top, observed)
    diagnostics["shallow_steps"] = motion.steps_executed
    diagnostics["shallow_end_s"] = observed.timestamp_s
    return observed


def bounded_deep(report, top, start_s):
    diagnostics = report["policy_diagnostics"]
    diagnostics["deeper_press_started_s"] = start_s
    x, y, z = top
    motion = move_to_joints(pose_joints(x, y, z - deep_command_m), tolerance=0.009, max_steps=55)
    return checked_press(report, "button_deep_press", motion, top)


def bounded_feedback(report, top, observed):
    diagnostics = report["policy_diagnostics"]
    travel = diagnostics["shallow_visible_travel_m"]
    residual = diagnostics["shallow_hand_height_residual_m"]
    if travel is not None and travel >= required_button_travel_m:
        diagnostics["press_decision"] = "release_visible_press"
        return True
    if travel is None and residual_threshold_m is not None and residual <= residual_threshold_m:
        diagnostics["press_decision"] = "release_height_residual"
        return True
    diagnostics["press_decision"] = "correct_press" if travel is not None else "correct_occlusion"
    return bounded_deep(report, top, observed.timestamp_s)
"""

_PRESET = """
def run_policy(report):
    top = prepare_bounded_button(report)
    if top is None:
        return False
    before_trial = get_observation("agentview")
    report["before_q"] = before_trial
    report["q_started"] = True
    report["selected_q"] = probe_name
    report["after_q"] = before_trial
    report["response"] = None
    observed = None
    if probe_name == "shallow":
        observed = bounded_shallow(report, top)
        if observed is None:
            return False
        report["after_q"] = observed
        report["response"] = report["policy_diagnostics"]["shallow_hand_height_residual_m"]

    report["u_started"] = True
    report["selected_u"] = control_name
    diagnostics = report["policy_diagnostics"]
    if control_name == "deep":
        diagnostics["press_decision"] = "fixed_deepen"
        start_s = before_trial.timestamp_s if observed is None else observed.timestamp_s
        pressed = bounded_deep(report, top, start_s)
    else:
        if observed is None:
            observed = bounded_shallow(report, top)
        if observed is None:
            return False
        if control_name == "shallow":
            diagnostics["press_decision"] = "fixed_shallow"
            pressed = True
        else:
            pressed = bounded_feedback(report, top, observed)
    return pressed and lift_after_press(report, top)
"""


def compile_free(source: str, *, threshold_m: float | None = None) -> str:
    """Give a free control the same bounded-button helpers and common entry."""
    if threshold_m is not None and not math.isfinite(threshold_m):
        raise ValueError("shallow response threshold must be finite")
    settings = (
        f"shallow_command_m = {SHALLOW_COMMAND_M!r}\n"
        f"deep_command_m = {DEEP_COMMAND_M!r}\n"
        f"public_open_travel_m = {PUBLIC_OPEN_TRAVEL_M!r}\n"
        f"required_button_travel_m = {PRESS_TRAVEL_M!r}\n"
        f"button_travel_limit_m = {PRESS_LIMIT_M!r}\n"
        f"residual_threshold_m = {threshold_m!r}\n"
    )
    return compile_v6("\n".join((settings, _HELPERS, source)))


def source_for(probe: str, control: str, *, threshold_m: float | None = None) -> str:
    """Compile matched trial and inline programs using only public observations."""
    if probe not in PROBES or control not in CONTROLS:
        raise ValueError(f"unknown bounded-button program {(probe, control)}")
    if threshold_m is not None and control != "feedback":
        raise ValueError("only feedback programs use a response threshold")
    preset = f"probe_name = {probe!r}\ncontrol_name = {control!r}\n"
    return compile_free(preset + _PRESET, threshold_m=threshold_m)
