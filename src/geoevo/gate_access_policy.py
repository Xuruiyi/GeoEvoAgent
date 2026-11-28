"""Public control for the frozen v2 diversion mechanism with the wrist turned."""

from __future__ import annotations

from geoevo import decision_window_gate_policy as baseline

VERSION = "diversion-gate-v3-wrist"
READOUT_MARGIN_M = 0.006
RED_PROBE_M = 0.020
RELEASE_COMMAND_M = 0.036
RELEASE_READOUT_M = 0.027
STROKE_SEGMENT_M = 0.008

_GEOMETRY = '''
def handle_targets(current, origin, displacement, name):
    x, y, top = current
    target = origin[0] + displacement
    direction = 1 if target >= x else -1
    near = x - direction * 0.060
    high = top + 0.113
    contact_z = top - 0.015
    return direction, {
        "stage": (near, y, high),
        "engage": (near, y, contact_z),
        "push": (target - direction * 0.024, y, contact_z),
        "clear": (near, y + (0.080 if name == "handle" else -0.080), high),
    }


def contact_joints(target, turned):
    joints = pose_joints(*target)
    return joints[:6] + (joints[6] + math.pi / 2,) if turned else joints


def contact_segments(first, last):
    count = max(1, math.ceil(math.dist(first, last) / stroke_segment_m))
    return [
        tuple(start + (end - start) * index / count for start, end in zip(first, last))
        for index in range(1, count + 1)
    ]


def unload_targets(loaded_xyz, direction, high):
    x, y, z = loaded_xyz
    outside = x - direction * 0.024
    return (outside, y, z), (outside, y, high)
'''

_BINDING = '''
def bound_handle(observation, name, origin):
    camera = observation.cameras["agentview"]
    red, green, blue = (camera.rgb[:, :, i].astype("float64") for i in range(3))
    if name == "handle":
        mask = (red > 1.70 * green) & (red > 1.75 * blue)
    else:
        mask = (red > 2.15 * blue) & (green > 1.70 * blue) & (red > 60) & (green > 55)
    depth = camera.depth_m
    rows, cols = (mask & (depth > 0)).nonzero()
    depths = depth[rows, cols]
    k = camera.intrinsics
    dx = (cols - k[0, 2]) * depths / k[0, 0]
    dy = (rows - k[1, 2]) * depths / k[1, 1]
    base = camera.camera_pose.as_matrix()
    bx, by, bz = [
        base[i, 0] * dx + base[i, 1] * dy + base[i, 2] * depths + base[i, 3]
        for i in range(3)
    ]
    surface = (
        (abs(bz - origin[2]) <= 0.005) & (abs(by - origin[1]) <= 0.022)
        & (abs(bx - origin[0]) <= 0.100)
    )
    xs, ys = sorted(bx[surface].tolist()), sorted(by[surface].tolist())
    # The 28-mm tab spans about eight pixels. A narrow remaining sliver is
    # recorded as occluded since its centroid would move with the arm.
    if len(xs) < 12 or xs[-1] - xs[0] < 0.018 or ys[-1] - ys[0] < 0.021:
        return None
    return (xs[len(xs) // 2], ys[len(ys) // 2], origin[2])
'''

_MOTION = '''
def handle_waypoint(report, phase, target, *, turned=True, contact=False, max_steps=50, rows=None):
    joints = contact_joints(target, turned)
    motion = move_to_joints(joints, tolerance=0.007 if contact else 0.017, max_steps=max_steps)
    after = motion.final_observation
    reason = None if motion.ok else motion.error.details.get("reason")
    live_timeout = (
        after is not None and not (motion.terminated or motion.truncated)
        and reason == "joint_convergence_timeout"
    )
    hand = None if after is None else hand_xyz(after)
    status = "completed" if motion.ok else "tracking_timeout" if live_timeout else "interrupted"
    if rows is None:
        rows = report["policy_diagnostics"]["waypoints"]
    rows.append({
        "phase": phase, "target_m": target, "target_joints_rad": joints, "hand_m": hand,
        "end_s": None if after is None else after.timestamp_s,
        "steps": motion.steps_executed, "reason": reason,
        "joint_error_rad": motion.final_errors.get("primary"),
        "call_ok": motion.ok, "motion_status": status,
    })
    if motion.ok or (contact and live_timeout and math.dist(hand, target) <= 0.012):
        return after
    fail(report, phase, "joint_tracking_" + str(reason))
    return None


def handle_segment(report, phase, observation, target, *, contact=False, max_steps=55):
    start = observation.timestamp_s
    commands = []
    remaining = max_steps
    for index, point in enumerate(contact_segments(hand_xyz(observation), target)):
        if remaining <= 0:
            fail(report, phase, "segment_step_limit")
            observation = None
            break
        observation = handle_waypoint(
            report, phase + "_" + str(index + 1), point, contact=contact,
            max_steps=min(13 if contact else 15, remaining), rows=commands,
        )
        remaining -= commands[-1]["steps"]
        if observation is None:
            report["failed_phase"] = phase
            break
    if commands:
        report["policy_diagnostics"]["waypoints"].append({
            **commands[-1], "phase": phase, "target_m": target, "start_s": start,
            "requested_target_m": target,
            "steps": max_steps - remaining, "commands": commands,
        })
    return observation


def push(report, name, displacement, phase):
    origin = report["origins"][name]
    current = bound_handle(get_observation("agentview"), name, origin)
    if current is None:
        fail(report, phase + "_binding", name + "_unobserved")
        return None, None
    direction, targets = handle_targets(current, origin, displacement, name)
    turned = report.get("handle_wrist_turned", False)
    if handle_waypoint(report, phase + "_stage", targets["stage"], turned=turned) is None:
        return None, None
    if not turned:
        if handle_waypoint(report, phase + "_wrist_turn", targets["stage"], max_steps=80) is None:
            return None, None
        report["handle_wrist_turned"] = True
    engaged = handle_waypoint(report, phase + "_engage", targets["engage"])
    if engaged is None:
        return None, None
    loaded = handle_segment(
        report, phase + "_push", engaged, targets["push"], contact=True, max_steps=84,
    )
    if loaded is None:
        return None, None
    loaded_binding = bound_handle(loaded, name, origin)
    mark(report, phase + "_loaded", loaded)
    readings = report["policy_diagnostics"].setdefault("push_readouts", [])
    reading = {
        "phase": phase, "direction": direction, "requested_slide_displacement_m": displacement,
        "load_s": loaded.timestamp_s, "clear_s": None, "pre_handle_m": current,
        "loaded_handle_m": loaded_binding, "clear_handle_m": None,
        "loaded_chute_y_delta_m": chute_response(report, loaded), "clear_chute_y_delta_m": None,
        "public_progress_status": "withdrawal_incomplete",
    }
    readings.append(reading)
    unload, lift = unload_targets(hand_xyz(loaded), direction, targets["stage"][2])
    unloaded = handle_segment(report, phase + "_unload", loaded, unload, max_steps=30)
    if unloaded is None:
        return loaded, None
    if handle_segment(report, phase + "_lift", unloaded, lift, max_steps=70) is None:
        return loaded, None
    clear = handle_waypoint(report, phase + "_clear", targets["clear"], max_steps=38)
    if clear is None:
        return loaded, None
    after = get_observation("agentview")
    mark(report, phase + "_withdrawn", after)
    rebound = bound_handle(after, name, origin)
    reading.update(clear_s=after.timestamp_s, clear_handle_m=rebound,
                   clear_chute_y_delta_m=chute_response(report, after))
    if rebound is None:
        reading["public_progress_status"] = "occluded"
        fail(report, phase + "_rebind", name + "_unobserved_after_withdrawal")
        return loaded, None
    net = rebound[0] - origin[0]
    travel = direction * (rebound[0] - current[0])
    reading.update(public_net_displacement_m=net, public_directed_travel_m=travel)
    if name == "release":
        progress = net >= release_readout_m
    else:
        progress = travel >= readout_margin_m
        # An already reached setpoint is meaningful for continuation, but
        # does not count as new motion or qualify an entry stroke.
        if not progress and abs(net - displacement) <= readout_margin_m:
            reading["public_progress_status"] = "already_set"
            return loaded, after
    if not progress:
        status = "wrong_direction" if travel <= -readout_margin_m else "insufficient"
        reading["public_progress_status"] = status
        fail(report, phase + "_rebind", name + "_" + status)
        return loaded, None
    reading["public_progress_status"] = "confirmed"
    return loaded, after
'''

_ENTRY = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = "empty"
    mark(report, "after_q", report["before_q"])
    report["u_started"] = True
    report["selected_u"] = entry_u
    loaded, after = gate_motion(report, entry_direction * red_probe_m, "inline")
    if after is None:
        return False
    reading = report["policy_diagnostics"]["push_readouts"][-1]
    if reading["public_progress_status"] != "confirmed":
        return fail(report, "inline_rebind", "new_red_handle_progress_unconfirmed")
    response = chute_response(report, after)
    if response is None:
        return fail(report, "inline_rebind", "chute_unobserved_after_red_withdrawal")
    if abs(response) < readout_margin_m:
        return fail(report, "inline_rebind", "chute_response_below_readout_margin")
    decision(report, "inline_feedback", after, response, entry_direction, "verify_release_entry")
    mark(report, "before_release", after)
    ignored, cleared = push(report, "release", release_command_m, "release")
    if cleared is None:
        return False
    final = settle(report, cleared, 38)
    if final is None:
        return False
    mark(report, "after_stroke", final)
    return True
'''


def _replace_helpers(source):
    start = source.index("def push(")
    end = source.index("def gate_motion(", start)
    source = source[:start] + _GEOMETRY + _BINDING + _MOTION + "\n\n" + source[end:]
    return source.replace(
        'push(report, "release", 0.061, "release")',
        'push(report, "release", release_command_m, "release")',
    )


def public_helpers():
    settings = (
        f"readout_margin_m = {READOUT_MARGIN_M!r}\n"
        f"red_probe_m = {RED_PROBE_M!r}\n"
        f"release_command_m = {RELEASE_COMMAND_M!r}\n"
        f"release_readout_m = {RELEASE_READOUT_M!r}\n"
        f"stroke_segment_m = {STROKE_SEGMENT_M!r}\n"
    )
    return settings + _replace_helpers(baseline.public_helpers())


def source_for(q, u, *, entry_check=False, threshold=None):
    if entry_check:
        if q != "empty" or u not in ("forward_first", "back_first"):
            raise ValueError("Entry checks use empty Q and a registered first direction")
        direction = 1 if u == "forward_first" else -1
        source = baseline.compile_free(f"entry_u = {u!r}\nentry_direction = {direction}\n" + _ENTRY)
    else:
        source = baseline.source_for(q, u, threshold=threshold)
    return public_helpers() + source[len(baseline.public_helpers()):]
