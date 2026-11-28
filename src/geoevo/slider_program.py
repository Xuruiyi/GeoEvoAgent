"""Handwritten CaP controls for the fixed M1 tabletop fixture."""

from __future__ import annotations

# Calibrated Panda joint targets, in radians, for the fixed tabletop geometry.
ENTRY = (0.0, 0.431377, 0.0, -2.664869, 0.0, 3.223471, 0.785398)
PROBE = (0.0, 0.650605, 0.0, -2.123846, 0.0, 2.901737, 0.785398)
FULL = (0.0, 0.781024, 0.0, -1.845940, 0.0, 2.754234, 0.785398)
SHORT = (0.0, 0.617901, 0.0, -2.196367, 0.0, 2.941495, 0.785398)
FULL_LIFT = (0.0, 0.540095, 0.0, -1.909124, 0.0, 2.576476, 0.785398)
SHORT_LIFT = (0.0, 0.336050, 0.0, -2.259932, 0.0, 2.723242, 0.785398)

_TRIALS = {"empty": (), "probe": (PROBE,)}
# The long stroke uses a waypoint so it can start either before or after the probe.
_CONTROLS = {"full": ((PROBE, FULL), FULL_LIFT), "short": ((SHORT,), SHORT_LIFT)}

_PROGRAM = """
def move(target):
    return move_to_joints(target, tolerance=0.015, max_steps=90)


def remember_error(report, phase, motion):
    if motion.ok:
        return True
    report["failed_phase"] = phase
    report["motion_error"] = str(motion.error)
    return False


result = {"task_context": get_task_context(), "q_started": False, "u_started": False}
if remember_error(result, "close_gripper", close_gripper()) and remember_error(
    result, "prefix", move(entry)
):
    result["before_q"] = get_observation("agentview")
    result["q_started"] = True
    q_ok = all(remember_error(result, "q", move(target)) for target in trial)
    result["after_q"] = get_observation("agentview")
    if q_ok:
        result["u_started"] = True
        if all(remember_error(result, "u_stroke", move(target)) for target in stroke):
            result["after_stroke"] = get_observation("agentview")
            remember_error(result, "u_withdraw", move(withdraw))
        result["after_u"] = get_observation("agentview")
"""


def program_source(q: str, u: str) -> str:
    """Compose a documented pair into one public program with an uninterrupted episode."""
    stroke, withdraw = _CONTROLS[u]
    return (
        f"entry = {ENTRY!r}\ntrial = {_TRIALS[q]!r}\nstroke = {stroke!r}\n"
        f"withdraw = {withdraw!r}\n{_PROGRAM}"
    )
