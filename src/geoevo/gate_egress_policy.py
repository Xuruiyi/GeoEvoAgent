"""Frozen positive-75-degree public policy and control-step allocations."""

from geoevo import gate_access_policy as prior

VERSION = "diversion-gate-v4-egress-75"
WRIST_DEGREES = 75
REQUEST_STEPS = 800
GRIPPER_STEPS = 30
SETTLE_STEPS = 38
RECOVERY_SETTLE_STEPS = 12
RED = (192, 56, 74, 20, 44, 36)
YELLOW = (72, 56, 84, 20, 44, 34)
RESET_RED = (104, 56, 172, 20, 44, 36)
RECOVERY_JOINTS = 65
PHASES = ("stage", "engage", "push", "unload", "lift", "clear")
CONTACT_CAP = 13
TRANSIT_CAP = 15
CONTACT_TOLERANCE = .007
TRANSIT_TOLERANCE = .017
SOLVABILITY_THRESHOLD_M = 0.0
FULL_ROUTE_READOUT_M = .021

_ACTIONS = '''
def action_row(report, phase, motion, before, requested, point, joints, tolerance,
               index, count, remaining, cap):
    after = motion.final_observation
    error = motion.error
    reason = ("reached" if motion.ok else "terminated" if motion.terminated else
              "truncated" if motion.truncated else error.details.get("reason", error.message))
    row = {
        "phase": phase, "target_m": point, "requested_target_m": requested,
        "target_joints_rad": joints, "tolerance_rad": tolerance,
        "subtarget_index": index, "subtarget_count": count,
        "segment_remaining_before": remaining, "segment_remaining_after": remaining - motion.steps_executed,
        "request_remaining_before": usable_steps - before,
        "request_remaining_after": usable_steps - before - motion.steps_executed,
        "max_steps": cap, "steps": motion.steps_executed,
        "start_s": before / 20,
        "end_s": None if after is None else after.timestamp_s,
        "hand_m": None if after is None else hand_xyz(after),
        "hand_quat_wxyz": None if after is None else [
            float(item) for item in after.robot_state.end_effector_poses["primary"].quaternion_wxyz
        ],
        "actual_joints_rad": None if after is None else [
            float(item) for item in after.robot_state.joint_positions["primary"]
        ],
        "joint_error_rad": motion.final_errors.get("primary"), "call_ok": motion.ok,
        "reason": reason,
    }
    report["steps_used"] += motion.steps_executed
    report["policy_diagnostics"]["actions"].append(row)
    return row


def gripper_action(report, phase, opening):
    before = report["steps_used"]
    if usable_steps - before < gripper_steps:
        fail(report, phase, "request_budget_before_gripper")
        return False
    motion = open_gripper() if opening else close_gripper()
    row = action_row(report, phase, motion, before, 1.0 if opening else 0.0,
                     None, None, None, 1, 1, gripper_steps, gripper_steps)
    report["policy_diagnostics"]["waypoints"].append(row)
    return motion.ok or fail(report, phase, row["reason"])


def command_segment(report, phase, observation, target, points, limit, *, contact=False, holding=False, short=False):
    before = report["steps_used"]
    nominal = limit
    if entry_only and not holding:
        # Only already saved control ticks can move to a later entrance phase.
        report["entry_deadline"] += nominal
        limit = min(report["entry_deadline"], usable_steps - settle_steps) - before
    remaining = limit
    commands = []
    points_count = len(points)
    for index, point in enumerate(points, 1):
        used = report["steps_used"]
        cap = min(remaining, usable_steps - used)
        if holding:
            cap = min(cap, 1)
        elif short:
            cap = min(cap, contact_cap if contact else transit_cap)
        if cap < 1:
            reason = "request_budget" if usable_steps == used else "segment_step_limit"
            fail(report, phase, reason)
            report["policy_diagnostics"]["unissued_target"] = {
                "phase": phase, "requested_target_m": target, "subtarget": point,
                "subtarget_index": index, "subtarget_count": points_count,
                "segment_remaining": remaining, "request_remaining": usable_steps - used,
                "reason": reason,
            }
            observation = None
            break
        joints = list(point) if holding else contact_joints(point, True)
        position = target if holding else point
        tolerance = .03 if holding else contact_tolerance if contact else transit_tolerance
        motion = move_to_joints(joints, tolerance=tolerance, max_steps=cap)
        row = action_row(report, phase, motion, used, target, position, joints,
                         tolerance, index, points_count, remaining, cap)
        commands.append(row)
        remaining -= motion.steps_executed
        live_hold = holding and row["reason"] == "joint_convergence_timeout"
        if not (motion.ok or live_hold):
            if contact and motion.final_observation is not None:
                after = motion.final_observation
                name = "release" if phase == "release_push" else "handle"
                binding = bound_handle(after, name, report["origins"][name])
                row.update(public_handle_binding_m=binding,
                           public_handle_visibility="bound" if binding is not None else "unobserved",
                           public_chute_y_delta_m=chute_response(report, after))
                mark(report, phase.removesuffix("_push") + "_loaded", after)
            reason = ("request_budget" if row["request_remaining_after"] == 0
                      and row["reason"] == "joint_convergence_timeout" else row["reason"])
            fail(report, phase, reason)
            observation = None
            break
        observation = motion.final_observation
    if commands:
        report["policy_diagnostics"]["waypoints"].append({
            **commands[-1], "target_m": target, "start_s": before / 20, "steps": limit - remaining,
            "nominal_segment_limit": nominal,
            "commands": commands, "segment_limit": limit,
            "unissued_subtargets": points_count - len(commands),
            "segment_termination": report["motion_error"] if observation is None else "completed",
        })
    return observation


def handle_waypoint(report, phase, observation, target, limit):
    return command_segment(report, phase, observation, target, [target], limit)


def handle_segment(report, phase, observation, target, limit, *, contact=False):
    points = contact_segments(hand_xyz(observation), target)
    return command_segment(report, phase, observation, target, points, limit, contact=contact, short=True)


def settle(report, source, ticks):
    joints = list(source.robot_state.joint_positions["primary"])
    phase = "recovery_settle" if ticks == recovery_settle_steps else "settle"
    return command_segment(report, phase, source, hand_xyz(source), [joints] * ticks, ticks, holding=True)


def pick_place(report, center):
    x, y, z = center
    pad = report["pad_origin"]
    report["policy_diagnostics"]["pickup_target_m"] = center
    before_grasp = (
        ("pick_above", (x, y, z + .158)), ("pick_hover", (x, y, z + .043)),
        ("pick_descend", (x, y, z - .012)),
    )
    after_grasp = (
        ("pick_lift", (x, y, z + .133)), ("place_above", (pad[0], pad[1], z + .133)),
        ("place_descend", (pad[0], pad[1], pad[2] + .030)),
    )
    if not gripper_action(report, "pick_open", True):
        return False
    after = get_observation("agentview")
    for phase, target in before_grasp:
        after = handle_waypoint(report, phase, after, target, recovery_joint_steps)
        if after is None:
            return False
    if not gripper_action(report, "pick_close", False):
        return False
    for phase, target in after_grasp:
        after = handle_waypoint(report, phase, after, target, recovery_joint_steps)
        if after is None:
            return False
    if not gripper_action(report, "place_release", True):
        return False
    return handle_waypoint(report, "place_clear", after,
                           (pad[0], pad[1], pad[2] + .225), recovery_joint_steps) is not None
'''

_COMPLETE = '''
def set_and_release(report, observation, direction, phase):
    response = chute_response(report, observation)
    if response is None:
        return fail(report, phase + "_feedback", "magenta_chute_unobserved")
    # If the public marker already reaches the receiver-side setting, release
    # from the current supported state. Otherwise make one measured correction.
    if response < full_route_readout_m:
        decision(report, phase + "_feedback", observation, response, direction, "set_chute")
        ignored, observation = gate_motion(report, direction * .045, phase + "_first")
        if observation is None:
            return False
        response = chute_response(report, observation)
    if response is None or response < full_route_readout_m:
        return fail(report, phase + "_final", "chute_did_not_reach_observed_receiver_side")
    mark(report, "gate_final_setting", observation)
    decision(report, phase + "_release", observation, response, direction, "release")
    return release(report)


def common_successor(report, first_direction):
    response = report["response"]
    if response is not None and abs(response) >= ordinary_readout_m and report.get("trial_direction") in (-1, 1):
        direction = report["trial_direction"] if response > 0 else -report["trial_direction"]
        return set_and_release(report, report["after_q"], direction, "control")
    loaded, after = gate_motion(report, first_direction * red_probe_m, "inline")
    if after is None:
        return False
    mark(report, "inline_loaded", loaded)
    response = chute_response(report, after)
    direction = -first_direction if response is not None and response < -ordinary_readout_m else first_direction
    return set_and_release(report, after, direction, "control")
'''

_REFERENCE = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = "probe_forward"
    if not trial(report, 1):
        return False
    response = report["response"]
    if response is None:
        return fail(report, "reference", "q_chute_response_missing")
    direction = 1 if response > threshold else -1
    report["u_started"] = True
    report["selected_u"] = "reference"
    return set_and_release(report, report["after_q"], direction, "reference")
'''


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one compiler anchor: {old}")
    return source.replace(old, new)


def source_for(q, u, *, entry_check=False, threshold=None):
    source = prior.source_for(q, u, entry_check=entry_check, threshold=threshold)
    if u == "reference":
        source = source[:source.index("def run_policy(")] + _REFERENCE + source[source.index("result = {"):]
    settings = {
        "wrist_deg": WRIST_DEGREES, "usable_steps": REQUEST_STEPS - 1, "gripper_steps": GRIPPER_STEPS,
        "red_caps": RED, "yellow_caps": YELLOW, "reset_red_caps": RESET_RED,
        "settle_steps": SETTLE_STEPS, "recovery_settle_steps": RECOVERY_SETTLE_STEPS,
        "recovery_joint_steps": RECOVERY_JOINTS, "full_route_readout_m": FULL_ROUTE_READOUT_M,
        "ordinary_readout_m": .007, "contact_cap": CONTACT_CAP, "transit_cap": TRANSIT_CAP,
        "entry_only": entry_check,
        "contact_tolerance": CONTACT_TOLERANCE, "transit_tolerance": TRANSIT_TOLERANCE,
    }
    if entry_check:
        settings.update(entry_u=u, entry_direction=1 if u == "forward_first" else -1)
    elif u == "reference":
        settings["threshold"] = threshold
    source = "".join(f"{key} = {value!r}\n" for key, value in settings.items()) + source
    source = _replace(source, "(outside, y, high)", "(outside, y, (z + high) / 2)")
    # Drop overridden legacy wrappers to keep the compiled public program auditable.
    source = source[:source.index("def waypoint(")] + source[source.index("def mark("):]
    source = _replace(source, "joints[6] + math.pi / 2", "joints[6] + math.radians(wrist_deg)")
    source = source[:source.index("def handle_waypoint(")] + _ACTIONS + source[source.index("def push("):]
    source = _replace(source, source[source.index('    turned = report.get("handle_wrist_turned"'):
                                     source.index("    if loaded is None:")], '''    stage, engage, stroke, off, up, side = (
        yellow_caps if name == "release" else
        reset_red_caps if report.get("red_strokes", 0) else red_caps
    )
    if name == "handle":
        report["red_strokes"] = report.get("red_strokes", 0) + 1
    staged = handle_waypoint(report, phase + "_stage", None, targets["stage"], stage)
    if staged is None:
        return None, None
    engaged = handle_waypoint(report, phase + "_engage", staged, targets["engage"], engage)
    if engaged is None:
        return None, None
    loaded = handle_segment(report, phase + "_push", engaged, targets["push"], stroke, contact=True)
''')
    for old, new in (
        ('loaded, unload, max_steps=30', 'loaded, unload, off'),
        ('unloaded, lift, max_steps=70) is None:', 'unloaded, lift, up)\n    if lifted is None:'),
        ('if handle_segment(report, phase + "_lift"', 'lifted = handle_segment(report, phase + "_lift"'),
        ('phase + "_clear", targets["clear"], max_steps=38', 'phase + "_clear", lifted, targets["clear"], side'),
        ('"waypoints": [], "decisions": [], "phase_s": {}', '"waypoints": [], "decisions": [], "phase_s": {}, "actions": []'),
        ('if not close_gripper().ok:\n    fail(result, "entry_close", "gripper_close_failed")\nelse:',
         'result["steps_used"] = 0\nresult["entry_deadline"] = gripper_steps\nif gripper_action(result, "entry_close", False):'),
    ):
        source = _replace(source, old, new)
    start = source.index("def settle(", source.index("def trial("))
    source = source[:start] + source[source.index("def release(", start):]
    source = source.replace("cleared, 38)", "cleared, settle_steps)")
    source = _replace(source, 'get_observation("agentview"), 12)', 'get_observation("agentview"), recovery_settle_steps)')
    end = source.index("def complete(")
    start = source.index("\ndef run_policy(", end) if entry_check or u in ("strong", "reference") else source.index("\nq_name = ", end)
    return source[:end] + _COMPLETE + source[start:]
