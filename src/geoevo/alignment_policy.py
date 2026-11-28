"""Shared public CaP actions and the closed-loop contact-alignment comparator."""

from __future__ import annotations

from geoevo import alignment_observations as observations
from geoevo.m3_task_policy import _HELPERS as PANDA_HELPERS

ACTIONS = ("center", "left", "right", "segmented")
C = "C"
FROZEN = "frozen"
POLICY_VERSION = "alignment-control-v3"

_PANDA_JOINT_SOURCE = PANDA_HELPERS[
    PANDA_HELPERS.index("def pose_joints("):PANDA_HELPERS.index("def planar(")
]

_HELPERS = '''
def phase_failure(report, phase, error):
    report["failed_phase"] = phase
    report["motion_error"] = error
    return None


def hand_xyz(observation):
    return tuple(float(value) for value in observation.robot_state.end_effector_poses["primary"].position)


def observation_step(observation):
    return round(observation.timestamp_s * CONTROL_HZ)


def bind(report, observation, phase):
    readout = read_alignment(observation)
    readout.update(phase=phase, step=observation_step(observation))
    report["policy_diagnostics"]["readouts"].append(readout)
    return readout


def waypoint(report, label, target, jaw_yaw=0.0, max_steps=35, contact=False):
    joints = pose_joints(*target)
    # Panda joint 7 rotates opposite the required workpiece yaw for a downward hand.
    bearing = math.atan2(target[1], target[0])
    joints = joints[:6] + (joints[6] + bearing - jaw_yaw,)
    current = get_robot_state().joint_positions["primary"]
    excursion = max(abs(goal - measured) for goal, measured in zip(joints, current))
    # The Robosuite joint rate measured in development is about .008 rad/tick.
    # Give large joint moves enough ticks while keeping the same per-move ceiling.
    ticks = min(120, max(max_steps, math.ceil(excursion / .0065) + 12))
    motion = move_to_joints(joints, tolerance=.009 if contact else .013, max_steps=ticks)
    observation = motion.final_observation
    reason = None if motion.ok else motion.error.details.get("reason")
    hand = None if observation is None else hand_xyz(observation)
    report["policy_diagnostics"]["waypoints"].append({
        "label": label, "target_m": target, "hand_m": hand, "steps": motion.steps_executed,
        "end_step": None if observation is None else observation_step(observation), "reason": reason,
    })
    residual = (
        reason == "joint_convergence_timeout" and hand is not None
        and not (motion.terminated or motion.truncated)
        and math.dist(hand, target) < (.021 if contact else .013)
    )
    if not (motion.ok or residual):
        report["motion_terminal"] = motion.terminated or motion.truncated
        return phase_failure(report, label, "joint_tracking_" + str(reason))
    return observation


def gripper(report, label, opened):
    result = open_gripper() if opened else close_gripper()
    if not result.ok:
        report["motion_terminal"] = result.terminated or result.truncated
        return phase_failure(report, label, "gripper_motion_failed")
    return result.final_observation


def append_command(report, action, role, label, start, stop):
    end = get_observation(CAMERA) if stop is None else stop
    report["policy_diagnostics"]["commands"].append({
        "action": action, "role": role, "label": label, "begin_step": observation_step(start),
        "end_step": observation_step(end),
    })


def level_path(report, label, start, end, z, jaw_yaw, *, contact=False):
    count = max(1, math.ceil(math.dist(start, end) / .018))
    for index in range(1, count + 1):
        fraction = index / count
        target = tuple(a + fraction * (b - a) for a, b in zip(start, end))
        step = waypoint(report, label, (*target, z), jaw_yaw, max_steps=18, contact=contact)
        if step is None:
            return None
    return step


def push_at(report, current, action, label, point, direction, travel, start_gap, inspection=None):
    start = tuple(axis - start_gap * v for axis, v in zip(point, direction))
    end = tuple(axis + travel * v for axis, v in zip(point, direction))
    z = current["center_m"][2] - .017
    high = current["datum_m"][2] + .166
    yaw = current["datum_yaw_rad"]
    commitment = gripper(report, label + "_close", False)
    if commitment is None:
        return None
    if waypoint(report, label + "_above", (*start, high), yaw) is None:
        append_command(report, action, "alignment", label, commitment, None)
        return None
    ready = waypoint(report, label + "_descent", (*start, z), yaw)
    if ready is None:
        append_command(report, action, "alignment", label, commitment, None)
        return None
    pushed = level_path(report, label + "_drive", start, end, z, yaw, contact=True)
    append_command(report, action, "alignment", label, commitment, pushed)
    if pushed is None:
        return None
    reverse = tuple(axis - .031 * v for axis, v in zip(end, direction))
    away = level_path(report, label + "_retreat", end, reverse, z, yaw)
    if away is None:
        return None
    return waypoint(report, label + "_clear", (*(inspection or start), high), yaw)


def rear_push(report, current, action, label, travel, lateral):
    center = current["center_m"]
    yaw = current["datum_yaw_rad"]
    error = current["yaw_error_rad"]
    direction = math.cos(yaw), math.sin(yaw)
    normal = -direction[1], direction[0]
    back = HALF_M[0] * abs(math.cos(error)) + HALF_M[1] * abs(math.sin(error))
    point = tuple(axis - back * v + lateral * side for axis, v, side in zip(center, direction, normal))
    return push_at(report, current, action, label, point, direction, travel, .036)


def tip_correction(report, current, action):
    error = current["yaw_error_rad"]
    heading = current["datum_yaw_rad"] + error
    sign = 1 if error >= 0 else -1
    axis = math.cos(heading), math.sin(heading)
    side = -sign * axis[1], sign * axis[0]
    center = current["center_m"]
    # Press the forward long side inward. The sign reverses with yaw, so the
    # torque is restorative in both public contexts.
    point = tuple(c + .043 * along + HALF_M[1] * cross for c, along, cross in zip(center, axis, side))
    inspection = center[0] - .113, center[1] + .028
    travel = -.015 + .009 * min(1, abs(error) / .20)
    return push_at(report, current, action, "segmented_tip", point, (-side[0], -side[1]),
                   travel, .048, inspection)


def candidate_action(report, evidence, action):
    dx = (evidence["datum_m"][0] - evidence["center_m"][0])
    nominal = min(.122, max(.023, dx - .011))
    offsets = {"center": 0.0, "left": .020, "right": -.020}
    if action != "segmented":
        return rear_push(report, evidence, action, action, nominal, offsets[action])
    first = rear_push(report, evidence, action, "segmented_first", nominal * .57, 0.0)
    if first is None:
        return None
    current = bind(report, first, "segmented_rebind")
    if not current["valid"]:
        return phase_failure(report, "segmented_rebind", current["status"])
    if abs(current["yaw_error_rad"]) <= .055:
        return first
    return tip_correction(report, current, action)


def clear_overhead(report, point, label):
    return waypoint(report, label, (point[0] - .074, point[1] + .037, point[2] + .165))


def hold(report, observation, count):
    joints = observation.robot_state.joint_positions["primary"]
    for tick in range(count):
        stayed = move_to_joints(joints, tolerance=.018, max_steps=2)
        if not stayed.ok:
            return phase_failure(report, "stable_hold", "hand_hold_failed")
        observation = stayed.final_observation
    return observation


def capture_handoff(report, observation, name):
    first = bind(report, observation, name + "_start")
    settled = hold(report, observation, report["workorder"]["stable_steps"])
    if settled is None:
        return None
    last = bind(report, settled, name + "_end")
    valid = first["valid"] and last["valid"]
    elapsed = settled.timestamp_s - observation.timestamp_s
    diagnostics = {
        **last,
        "readout": last,
        "window_start_step": observation_step(observation),
        "stable": bool(valid and elapsed >= (STABLE_STEPS - .1) / CONTROL_HZ
                       and math.dist(first["center_m"], last["center_m"]) <= .0035
                       and abs(signed_angle(first["yaw_error_rad"] - last["yaw_error_rad"])) <= .045),
        "clear": bool(last["datum_m"] is not None and hand_xyz(settled)[2] - last["datum_m"][2] >= .140),
    }
    report["policy_diagnostics"]["handoffs"].append(diagnostics)
    report["policy_diagnostics"]["handoff"] = diagnostics
    report.setdefault("after_stroke", settled)
    report["after_alignment"] = settled
    return diagnostics


def clamp(report, evidence, action, label, role):
    start = get_observation(CAMERA)
    center = evidence["center_m"]
    yaw = evidence["datum_yaw_rad"] + evidence["yaw_error_rad"]
    x, y, z = center
    if gripper(report, label + "_open", True) is None:
        return None
    if waypoint(report, label + "_above", (x, y, z + .114), yaw) is None:
        return None
    if waypoint(report, label + "_hover", (x, y, z + .028), yaw, max_steps=28) is None:
        return None
    if waypoint(report, label + "_descend", (x, y, z - .021), yaw, max_steps=28) is None:
        return None
    closed = gripper(report, label + "_close", False)
    if closed is None:
        return None
    lifted = waypoint(report, label + "_lift", (x, y, z + .095), yaw)
    append_command(report, action, role, label, start, lifted)
    if lifted is None:
        return None
    seen = bind(report, lifted, label + "_lift_check")
    if seen["valid"] and seen["center_m"][2] - z < .045:
        return phase_failure(report, label, "workpiece_did_not_follow")
    return {"center_m": center, "yaw_rad": yaw, "lifted": seen}


def carry_place(report, evidence, target, target_yaw, action, *, correction=False):
    label = "correct" if correction else "transfer"
    picked = clamp(report, evidence, action, label, "align_grasp" if correction else "pickup")
    if picked is None:
        return None
    start = get_observation(CAMERA)
    x, y, z = target
    observed_lift = picked["lifted"]
    if observed_lift["valid"] and not correction:
        hand = hand_xyz(start)
        x += hand[0] - observed_lift["center_m"][0]
        y += hand[1] - observed_lift["center_m"][1]
    if waypoint(report, label + "_travel", (x, y, z + .148), target_yaw) is None:
        return None
    if waypoint(report, label + "_near", (x, y, z + .053), target_yaw, max_steps=32) is None:
        return None
    if waypoint(report, label + "_place", (x, y, z + .025), target_yaw, max_steps=28) is None:
        return None
    if gripper(report, label + "_release", True) is None:
        return None
    if waypoint(report, label + "_withdraw", (x, y, z + .162), target_yaw) is None:
        return None
    cleared = clear_overhead(report, (x, y, z), label + "_clear")
    append_command(report, action, "correction" if correction else "place", label, start, cleared)
    return cleared


def closed_loop_choice(readout, workorder):
    if workorder["requires_transfer"] and readout["grasp_ready"]:
        return "C"
    if workorder["position_tolerance_m"] <= .020:
        return "center"
    return "segmented"


def looks_aligned(handoff, workorder):
    return (
        handoff["valid"] and handoff["stable"] and handoff["clear"]
        and handoff["position_error_m"] <= max(.006, workorder["position_tolerance_m"] - POSITION_READOUT_MARGIN_M)
        and abs(handoff["yaw_error_rad"]) <= max(.04, workorder["yaw_tolerance_rad"] - YAW_READOUT_MARGIN_RAD)
    )


def rebind_clear(report, phase):
    observation = get_observation(CAMERA)
    x, y, z = hand_xyz(observation)
    high = max(z, .080)
    if waypoint(report, phase + "_lift", (x, y, high)) is None:
        return None
    return waypoint(report, phase + "_view", (min(x, .41), y, high))


def correct_alignment(report, evidence, phase):
    if not evidence["valid"] or not evidence["grasp_ready"]:
        return phase_failure(report, phase, "workpiece_not_rebound_for_correction")
    corrected = carry_place(
        report, evidence, evidence["datum_m"], evidence["datum_yaw_rad"], "C",
        correction=True,
    )
    return None if corrected is None else capture_handoff(report, corrected, phase)


def complete_workorder(report, handoff, action, adaptive):
    if adaptive and not looks_aligned(handoff, report["workorder"]):
        if not handoff["valid"]:
            rebound = rebind_clear(report, "closed_loop_rebind")
            if rebound is None:
                return None
            handoff = bind(report, rebound, "closed_loop_rebind")
        handoff = correct_alignment(report, handoff, "closed_loop_handoff")
        if handoff is None:
            return None
    if not report["workorder"]["requires_transfer"]:
        return handoff
    receiver = handoff["receiver_m"] or report["receiver_m"]
    if not handoff["valid"] or receiver is None:
        return phase_failure(report, "transfer_binding", "required_rgbd_marker_unobserved")
    after = carry_place(
        report, handoff, receiver, handoff["datum_yaw_rad"] + handoff["yaw_error_rad"], action,
    )
    return None if after is None else hold(report, after, STABLE_STEPS)


def run_alignment(report, start):
    evidence = bind(report, start, "entry")
    diagnostics = report["policy_diagnostics"]
    decision = {"step": observation_step(start), "candidate": None, "readout": evidence}
    diagnostics["decision"] = decision
    if requested_action == "frozen":
        choice = choose_action(evidence["context"], report["workorder"], evidence["valid"])
        selected = choice["action"]
        decision["selector"] = choice
    else:
        selected = requested_action
    adaptive = selected == "C" or requested_action == "frozen"
    decision["selected"] = selected
    if adaptive and not evidence["valid"]:
        rebound = rebind_clear(report, "entry_rebind")
        if rebound is None:
            return None
        evidence = bind(report, rebound, "entry_rebind")
        decision["rebound_readout"] = evidence
    if not evidence["valid"]:
        return phase_failure(report, "entry_binding", evidence["status"])
    report["receiver_m"] = evidence["receiver_m"]
    action = closed_loop_choice(evidence, report["workorder"]) if selected == "C" else selected
    decision["candidate"] = action
    report["q_started"] = True
    report["selected_q"] = "empty"
    report["after_q"] = start
    report["u_started"] = True
    report["selected_u"] = action
    if action == "C":
        handoff = correct_alignment(report, evidence, "direct_handoff")
        return None if handoff is None else complete_workorder(report, handoff, action, True)
    post_action = candidate_action(report, evidence, action)
    if post_action is None:
        if not adaptive or report.get("motion_terminal"):
            return None
        diagnostics["recovery_from"] = {"phase": report.pop("failed_phase"), "reason": report.pop("motion_error")}
        rebound = rebind_clear(report, "push_recovery")
        if rebound is None:
            return None
        handoff = correct_alignment(report, bind(report, rebound, "push_recovery"), "recovery_handoff")
        return None if handoff is None else complete_workorder(report, handoff, action, False)
    handoff = capture_handoff(report, post_action, "common_handoff")
    if handoff is None:
        return None
    report["response"] = handoff["position_error_m"]
    return complete_workorder(report, handoff, action, adaptive)
'''

_DRIVER = '''
result = {
    "workorder": get_task_context().metadata["workorder"],
    "q_started": False, "u_started": False, "response": None,
    "readout_resolution_m": POSITION_READOUT_MARGIN_M,
    "policy_diagnostics": {"commands": [], "waypoints": [], "readouts": [], "handoffs": []},
}
result["before_q"] = get_observation(CAMERA)
if run_alignment(result, result["before_q"]) is None and "failed_phase" not in result:
    phase_failure(result, "alignment", "incomplete_public_program")
result["after_u"] = get_observation(CAMERA)
'''


def source_for(action, *, selector_source=None):
    """Render a self-contained public program for an action, C or a frozen selector."""
    if action not in (*ACTIONS, C, FROZEN) or (action == FROZEN) != (selector_source is not None):
        raise ValueError("A frozen route needs its selector, and a fixed route needs a registered action")
    constants = (
        f"requested_action = {action!r}\n"
        f"HALF_M = {observations.HALF_M!r}\n"
        f"CONTROL_HZ = {observations.CONTROL_HZ!r}\n"
        f"STABLE_STEPS = {observations.STABLE_STEPS!r}\n"
        f"POSITION_READOUT_MARGIN_M = {observations.POSITION_READOUT_MARGIN_M!r}\n"
        f"YAW_READOUT_MARGIN_RAD = {observations.YAW_READOUT_MARGIN_RAD!r}\n"
    )
    return "\n".join((
        "import math", constants, observations.public_source(), _PANDA_JOINT_SOURCE,
        selector_source or "", _HELPERS, _DRIVER,
    ))


_STRUCTURED_HANDOFF = '''
legacy_bind = bind
legacy_carry_place = carry_place


def bind(report, observation, phase):
    reading = legacy_bind(report, observation, phase)
    reading["camera_timestamp_s"] = observation.cameras[CAMERA].timestamp_s
    return reading


def carry_place(report, evidence, target, target_yaw, action, *, correction=False):
    if correction:
        return legacy_carry_place(report, evidence, target, target_yaw, action, correction=True)
    stability = get_task_context().metadata["public_workorder"]["stability"]
    ready = evidence["step"]
    deadline = ready + stability.get("max_start_delay_steps", stability["steps"])
    current = get_observation(CAMERA)
    checked = observation_step(current)
    rebound = bind(report, current, "handoff_recheck")
    readiness = {
        "stable": evidence["stable"],
        "fresh_geometry": ready <= round(rebound["camera_timestamp_s"] * CONTROL_HZ) <= checked,
        "clear": bool(rebound["datum_m"] is not None
                      and hand_xyz(current)[2] - rebound["datum_m"][2] >= .140),
        "within_tolerance": looks_aligned(evidence, report["workorder"]),
        "same_workpiece": bool(rebound["valid"] and rebound["grasp_ready"] and rebound["receiver_m"] is not None
                               and math.dist(evidence["center_m"], rebound["center_m"]) <= .0035
                               and abs(signed_angle(evidence["yaw_error_rad"] - rebound["yaw_error_rad"])) <= .045),
    }
    status = handoff_gate(all(readiness.values()), ready, deadline, checked)
    claim = {
        "readiness": readiness, "ready_step": ready, "valid_through_step": deadline,
        "checked_step": checked, "status": status, "reading": rebound,
    }
    report["policy_diagnostics"]["workorder_handoff"] = claim
    if status != "ready":
        return phase_failure(report, "handoff_recheck", status)
    claim["successor_start_step"] = checked
    return legacy_carry_place(
        report, rebound, rebound["receiver_m"], rebound["datum_yaw_rad"] + rebound["yaw_error_rad"], action,
    )
'''


def with_structured_handoff(source):
    """Reuse a frozen alignment program with a versioned public successor gate."""
    from geoevo.workorder_events import PUBLIC_HANDOFF_SOURCE

    if not source.endswith(_DRIVER):
        raise ValueError("Source is missing the frozen alignment driver")
    return source.removesuffix(_DRIVER) + PUBLIC_HANDOFF_SOURCE + _STRUCTURED_HANDOFF + _DRIVER
