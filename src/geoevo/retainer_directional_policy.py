"""Public directional retainer programs on the legacy calibrated Panda tools."""

from __future__ import annotations

from geoevo.retainer_policy import compile_free

VERSION = "retainer-directional-v1"
SCORING_VERSION = "retainer-directional-host-v1"
INSPECTION = "retainer_inspection"
LEFT = "retainer_pick_from_left"
RIGHT = "retainer_pick_from_right"
DIRECTIONS = {LEFT: 1, RIGHT: -1}
GOALS = (INSPECTION, *DIRECTIONS)
CANDIDATES = {"A": .087, "B": .096}
PROGRAMS = (*CANDIDATES, "C")
PUBLIC_FEEDBACK = "public-feedback-v1"
SEGMENTED_CONTACT = "segmented-contact-v2"
TRACKED_CONTACT = "segmented-contact-v3"
LIFTED_CONTACT = "segmented-contact-v4"
EGRESS_CONTACT = "segmented-contact-v5"
TRACKED_EGRESS_CONTACT = "segmented-contact-v6"
PAYLOAD_FEEDBACK = "segmented-contact-v7"
OPENING_FEEDBACK = "segmented-contact-v8"
TIMED_HANDOFF = "segmented-contact-v9"
RETURN_CLEARANCE = "segmented-contact-v10"
BOUNDED_RETAINED_RELEASE = "segmented-contact-v11-retained"
STAGED_GRASP = "segmented-contact-v12"
PREORIENTED_GRASP = "segmented-contact-v13"
PAIRED_UNLOAD = "segmented-contact-v14"
SAME_VIEW_PREGRASP = "segmented-contact-v15"
SIDE_VIEW_PROFILES = (PAYLOAD_FEEDBACK, OPENING_FEEDBACK, TIMED_HANDOFF, RETURN_CLEARANCE,
                      BOUNDED_RETAINED_RELEASE)
CONTROL_PROFILES = (SEGMENTED_CONTACT, TRACKED_CONTACT, LIFTED_CONTACT, EGRESS_CONTACT, TRACKED_EGRESS_CONTACT,
                    *SIDE_VIEW_PROFILES, STAGED_GRASP, PREORIENTED_GRASP, PAIRED_UNLOAD, SAME_VIEW_PREGRASP)
UNLOAD_FRAME_PHASES = ("opening_unload_baseline", *(
    f"opening_unload_{stage}_{role}" for stage in ("first", "retest", "clear") for role in CANDIDATES
))
GRASP_FRAME_PHASES = ("pickup_handoff_views", "pickup_pregrasp_views")
TRACKED_EGRESS_OFFSET_X_M = -.024
TRACKED_EGRESS_RISE_M = .131
TRACKED_EGRESS_STEPS = 96
MIN_OPEN_M = .060
MAX_OPEN_M = .105
READOUT_MARGIN_M = .004
STABLE_STEPS = 5
HANDOFF_TTL_STEPS = 2
CLEAR_HAND_Z = .995
CORRIDOR_OUTER_M = .075
CORRIDOR_INNER_M = .032
CORRIDOR_X_M = .027
CORRIDOR_Z_MIN_M = .012
CORRIDOR_Z_MAX_M = .098

_POLICY = """
def control_step(obs):
    return int(round(obs.timestamp_s * 20))


def read_opening(report, obs, event_id):
    tab = target_on(obs, 0)
    payload = target_on(obs, 1)
    opening = None if tab is None else tab[0] - report["tab_origin"][0]
    stamp = obs.cameras["agentview"].timestamp_s
    sampled = None if stamp is None else int(round(stamp * 20))
    row = {
        "id": event_id, "step": control_step(obs), "sampled_step": sampled, "opening_m": opening,
        "payload_m": payload, "hand_m": hand_xyz(obs),
    }
    report["policy_diagnostics"]["directional_readouts"].append(row)
    return row


def opening_ready(reading):
    opening = reading["opening_m"]
    return (opening is not None and min_open + readout_margin <= opening <= max_open - readout_margin
            and reading["payload_m"] is not None and reading["sampled_step"] == reading["step"])


def stable_reading(report, phase):
    first = get_observation("agentview")
    start = read_opening(report, first, phase + "_before_hold")
    state = first.robot_state
    joints = state.joint_positions["primary"]
    last = first
    for index in range(stable_steps):
        motion = move_to_joints(joints, max_steps=1)
        if not motion.ok:
            fail(report, phase, "stationary_window_execution_failed")
            return None, False
        last = motion.final_observation
    current = read_opening(report, last, phase)
    ready = (opening_ready(start) and opening_ready(current)
             and current["step"] - start["step"] >= stable_steps
             and abs(current["opening_m"] - start["opening_m"]) <= readout_margin)
    return current, ready


def carrier_clear(tab, obs):
    return hand_xyz(obs)[2] >= tab[2] + .115


def evaluate_open(report, candidate):
    readout = read_opening(report, get_observation("agentview"), "before_push_" + candidate)
    attempt = {
        "candidate": candidate, "observation": readout["id"], "decision_step": readout["step"],
        "commitment_step": readout["step"], "actual_action_index": None, "execution_ok": False,
    }
    report["policy_diagnostics"]["opening_attempts"].append(attempt)
    if readout["opening_m"] is None:
        return fail(report, "opening_binding", "red_tab_unobserved")
    if readout["sampled_step"] != readout["step"]:
        return fail(report, "opening_binding", "red_tab_stale")
    waypoint_count = len(report["policy_diagnostics"]["waypoints"])
    off = push_unload(report, candidate_strokes[candidate], "opening_" + candidate)
    for command in report["policy_diagnostics"]["waypoints"][waypoint_count:]:
        if command["phase"] == "opening_" + candidate + "_push" and command["end_s"] is not None and command["steps"] > 0:
            attempt["commitment_step"] = int(round(command["end_s"] * 20)) - command["steps"]
            attempt["actual_action_index"] = attempt["commitment_step"] + 1
            attempt["execution_ok"] = command["reason"] is None or off is not None
    if off is None:
        return False
    phase = "opening_clear_" + candidate
    tab = target_on(off, 0)
    if tab is None:
        return fail(report, phase, "red_tab_unobserved_after_unload")
    if not carrier_clear(tab, off):
        hand = hand_xyz(off)
        off = waypoint(report, phase, (hand[0], hand[1], tab[2] + .132))
        if off is None:
            return False
    report["after_stroke"] = off
    current, ready = stable_reading(report, "opening_hold_" + candidate)
    if current is None:
        return False
    report["policy_diagnostics"]["opening_hold"] = {"step": current["step"], "public_ready": ready}
    return ready


def stage_pickup(report, side):
    initial = get_observation("agentview")
    center = target_on(initial, 1)
    if center is None:
        return fail(report, "pickup_binding", "green_cube_unobserved")
    x, y, top = center
    if not open_gripper().ok:
        return fail(report, "pickup_open", "gripper_open_failed")
    outside = y + side * .102
    if waypoint(report, "pickup_outer_high", (x, outside, top + .145), turned=True) is None:
        return False
    if waypoint(report, "pickup_outer", (x, outside, top + .061), turned=True) is None:
        return False
    current, stable = stable_reading(report, "pickup_handoff")
    if current is None:
        return False
    center = current["payload_m"]
    hand = current["hand_m"]
    corridor = center is not None and side * (hand[1] - center[1]) >= corridor_outer
    if corridor:
        corridor = (abs(hand[0] - center[0]) <= corridor_x
                    and .010 <= hand[2] - center[2] <= .073)
    ready = stable and corridor
    checked = control_step(get_observation("agentview"))
    expires = current["step"] + handoff_ttl
    gate = handoff_gate(ready, current["step"], expires, checked + 1)
    claim = {
        "ready_step": current["step"], "valid_through_step": expires, "checked_step": checked,
        "readiness": {"held_open": stable, "corridor": corridor}, "gate": gate,
        "ingress_start_step": None, "execution_ok": False,
    }
    report["policy_diagnostics"]["directional_handoff"] = claim
    if gate != "ready":
        return fail(report, "pickup_handoff", gate)
    report["u_started"] = True
    x, y, top = center
    before = len(report["policy_diagnostics"]["waypoints"])
    inner = waypoint(report, "pickup_ingress", (x, y + side * .018, top + .061), turned=True)
    if len(report["policy_diagnostics"]["waypoints"]) > before:
        command = report["policy_diagnostics"]["waypoints"][-1]
        if command["steps"] > 0:
            claim["ingress_start_step"] = int(round(command["end_s"] * 20)) - command["steps"] + 1
            claim["execution_ok"] = inner is not None
    if inner is None:
        return False
    if waypoint(report, "pickup_descend", (x, y, top - .012), turned=True) is None:
        return False
    if not close_gripper().ok:
        return fail(report, "pickup_close", "gripper_close_failed")
    lifted = waypoint(report, "pickup_lift", (x, y, top + .133), turned=True)
    if lifted is None:
        return False
    # Recovery uses public lift evidence and stays in the same episode. A lost
    # grasp stops before transport, leaving the outcome to the independent host.
    cube = target_on(lifted, 1)
    if cube is None:
        cube = target_on(get_observation("agentview"), 1)
    if cube is None or cube[2] <= top + .040:
        return fail(report, "pickup_lift", "public_lift_unconfirmed")
    px, py, pz = report["pad_origin"]
    if waypoint(report, "place_above", (px, py, top + .133), turned=True) is None:
        return False
    if waypoint(report, "place_descend", (px, py, pz + .030), turned=True) is None:
        return False
    if not open_gripper().ok:
        return fail(report, "place_release", "gripper_release_failed")
    return waypoint(report, "place_clear", (px, py, pz + .225), turned=True) is not None


def run_policy(report):
    goal = report["task_context"].metadata["public_workorder"]["goal"]
    report["policy_diagnostics"]["directional_readouts"] = []
    report["policy_diagnostics"]["opening_attempts"] = []
    report["q_started"] = True
    report["selected_q"] = "closed_entry"
    report["selected_u"] = program_name
    report["after_q"] = report["before_q"]
    side = direction_signs.get(goal)
    first = program_name
    if program_name == "C":
        first = "A" if side is None or side > 0 else "B"
    if not evaluate_open(report, first):
        if program_name != "C" or "failed_phase" in report:
            if "failed_phase" not in report:
                return fail(report, "opening_hold", "opening_not_retained")
            return False
        report["policy_diagnostics"]["fallback"] = {"from": first, "reason": "opening_not_retained"}
        if not evaluate_open(report, "B" if first == "A" else "A"):
            if "failed_phase" not in report:
                return fail(report, "opening_hold", "opening_not_retained_after_correction")
            return False
    if side is None:
        return True
    return stage_pickup(report, side)
"""


_PUBLIC_FEEDBACK = """
def fresh_opening(report, reading_id):
    reading = read_opening(report, get_observation("agentview"), reading_id)
    if reading["opening_m"] is None or reading["sampled_step"] != reading["step"]:
        reading = read_opening(report, get_observation("agentview"), reading_id)
    return reading


def on_pickup_corridor(current, side):
    center, hand = current["payload_m"], current["hand_m"]
    return (center is not None and side * (hand[1] - center[1]) >= corridor_outer
            and abs(hand[0] - center[0]) <= corridor_x and .010 <= hand[2] - center[2] <= .073)


def retreat_above(report, phase, observation, clearance_z):
    x, y, z = hand_xyz(observation)
    return waypoint(report, phase, (x, y, max(z, clearance_z)), turned=True) is not None


def refresh_handoff(report, current, stable, side):
    if stable and not on_pickup_corridor(current, side):
        x, y, top = current["payload_m"]
        obs = get_observation("agentview")
        if not retreat_above(report, "pickup_recenter_retreat", obs, top + .145):
            return None, False
        outside = y + side * .102
        if waypoint(report, "pickup_recenter_high", (x, outside, top + .145), turned=True) is None:
            return None, False
        if waypoint(report, "pickup_recenter_outer", (x, outside, top + .061), turned=True) is None:
            return None, False
    return stable_reading(report, "pickup_handoff_refresh")


def regrasp_once(report, cube, center, side, lifted):
    if cube is None or math.dist(cube, center) > .012:
        return False
    x, y, top = cube
    if not opening_ready(read_opening(report, lifted, "before_same_side_regrasp")):
        return False
    hand = hand_xyz(lifted)
    if abs(hand[0] - x) > corridor_x or not -.032 <= side * (hand[1] - y) <= .032:
        return False
    if not open_gripper().ok:
        return fail(report, "pickup_regrasp_open", "gripper_open_failed")
    if waypoint(report, "pickup_regrasp_descend", (x, y, top - .012), turned=True) is None:
        return False
    if not close_gripper().ok:
        return fail(report, "pickup_regrasp_close", "gripper_close_failed")
    after = waypoint(report, "pickup_regrasp_lift", (x, y, top + .133), turned=True)
    if after is None:
        return False
    cube = target_on(get_observation("agentview"), 1)
    return cube is not None and cube[2] > top + .040


def pick_with_feedback(report, side, first):
    if stage_pickup(report, side):
        return True
    diagnostics = report["policy_diagnostics"]
    gate = diagnostics.get("directional_handoff", {})
    if ("fallback" in diagnostics or not gate.get("public_opening_low")
            or gate.get("ingress_start_step") is not None):
        return False
    observation = get_observation("agentview")
    center = target_on(observation, 1)
    if center is None or not retreat_above(report, "pickup_reopen_retreat", observation, center[2] + .145):
        return False
    diagnostics["handoff_before_reopen"] = gate
    diagnostics.pop("directional_handoff")
    diagnostics["fallback"] = {"from": first, "reason": "opening_lost_before_ingress"}
    report.pop("failed_phase", None)
    report.pop("motion_error", None)
    if not evaluate_open(report, "B" if first == "A" else "A"):
        if "failed_phase" not in report:
            return fail(report, "opening_hold", "opening_not_retained_after_correction")
        return False
    return stage_pickup(report, side)
"""


_SEGMENTED_CONTACT = """
def opening_estimate(report, tab, payload):
    if tab is None or payload is None:
        return None
    origin = report["tab_origin"]
    displacement = tab[0] - origin[0]
    # The supported cube supplies a second image-space sampling phase.
    # Reject inconsistent geometry and keep the red label as the primary bind.
    cube_origin = report["cube_origin"]
    cube_displacement = payload[0] - cube_origin[0]
    if abs(displacement - cube_displacement) > .008 or abs(tab[1] - origin[1]) > .012:
        return None
    return (displacement + cube_displacement) / 2


def refresh_read(report, obs, event_id):
    row = read_opening(report, obs, event_id)
    if row["opening_m"] is None or row["sampled_step"] != row["step"]:
        row["id"] += "_rejected"
        row = read_opening(report, get_observation("agentview"), event_id)
    return row


def directional_push(report, candidate):
    prefix = "opening_" + candidate
    if candidate == "A":
        return push_unload(report, candidate_strokes[candidate], prefix)
    origin = report["tab_origin"]
    tab = target_on(get_observation("agentview"), 0)
    if tab is None:
        fail(report, prefix + "_binding", "red_tab_unobserved")
        return None
    x, y, z = tab
    near = x - .079
    if waypoint(report, prefix + "_stage", (near, y, z + .072)) is None:
        return None
    if waypoint(report, prefix + "_engage", (near, y, z - .039)) is None:
        return None
    pushed = waypoint(report, prefix + "_push", (origin[0] + .030, y, z - .026),
                      contact=True, max_steps=50)
    if pushed is None:
        return None
    pushed = waypoint(report, prefix + "_push_extend", (origin[0] + .068, y, z - .021),
                      contact=True, max_steps=70)
    if pushed is None:
        return None
    under_load = target_on(pushed, 0)
    if waypoint(report, prefix + "_unload", (origin[0] - .079, y, z - .039)) is None:
        return None
    after = waypoint(report, prefix + "_clear", (origin[0] - .079, y, z + .085))
    if after is None:
        return None
    report["policy_diagnostics"]["pushes"].append({
        "phase": prefix, "stroke_command_m": .092, "load_s": pushed.timestamp_s,
        "offload_s": after.timestamp_s, "load_tab_m": under_load,
        "offload_tab_m": target_on(after, 0), "offload_cube_m": target_on(after, 1),
    })
    return after
"""


def _contact_policy(policy):
    return _SEGMENTED_CONTACT + policy.replace(
        'opening = None if tab is None else tab[0] - report["tab_origin"][0]',
        'opening = opening_estimate(report, tab, payload)',
    ).replace(
        'read_opening(report, first, phase + "_before_hold")',
        'refresh_read(report, first, phase + "_before_hold")',
    ).replace(
        'read_opening(report, last, phase)',
        'refresh_read(report, last, phase)',
    ).replace(
        'off = push_unload(report, candidate_strokes[candidate], "opening_" + candidate)',
        'off = directional_push(report, candidate)',
    ).replace(
        '    report["q_started"] = True',
        '    report["policy_diagnostics"]["control_profile"] = control_profile\n'
        '    report["policy_diagnostics"]["opening_guard_m"] = readout_margin\n'
        '    report["q_started"] = True',
    )


def _tracked_contact_policy(policy):
    return policy.replace(
        "abs(displacement - cube_displacement) > .008",
        "abs(displacement - cube_displacement) > .012",
    ).replace(
        '{"step": current["step"], "public_ready": ready}',
        '{"step": current["step"], "public_ready": ready, "observation": current["id"]}',
    ).replace(
        '        row = read_opening(report, get_observation("agentview"), event_id)\n    return row',
        '        obs = get_observation("agentview")\n'
        '        row = read_opening(report, obs, event_id)\n'
        '    if event_id.startswith("opening_hold_"):\n'
        '        frame = "opening_window_begin" if event_id.endswith("_before_hold") else "opening_window_end"\n'
        '        report[frame] = obs\n'
        '    return row',
    ).replace(
        '"payload_m": payload, "hand_m": hand_xyz(obs),',
        '"tab_m": tab, "payload_m": payload, "hand_m": hand_xyz(obs),',
    ).replace(
        '(x, outside, top + .145)',
        '(x - .016 if side < 0 else x, outside, top + .145)',
    ).replace(
        '(x, outside, top + .061)',
        '(x - .016 if side < 0 else x, outside, top + .061)',
    ).replace(
        '(x, y + side * .018, top + .061)',
        '(x - .016 if side < 0 else x, y + side * .018, top + .061)',
    )


def _lifted_contact_policy(policy):
    return policy.replace(
        '    if candidate == "A":\n        return push_unload(report, candidate_strokes[candidate], prefix)\n',
        "",
    ).replace(
        '    pushed = waypoint(report, prefix + "_push", (origin[0] + .030, y, z - .026),\n'
        '                      contact=True, max_steps=50)\n'
        '    if pushed is None:\n'
        '        return None\n'
        '    pushed = waypoint(report, prefix + "_push_extend", (origin[0] + .068, y, z - .021),\n'
        '                      contact=True, max_steps=70)',
        '    if candidate == "A":\n'
        '        pushed = waypoint(report, prefix + "_push", (origin[0] + .054, y, z - .031),\n'
        '                          contact=True, max_steps=78)\n'
        '    else:\n'
        '        pushed = waypoint(report, prefix + "_push", (origin[0] + .030, y, z - .026),\n'
        '                          contact=True, max_steps=50)\n'
        '        if pushed is None:\n'
        '            return None\n'
        '        pushed = waypoint(report, prefix + "_push_extend", (origin[0] + .068, y, z - .021),\n'
        '                          contact=True, max_steps=70)',
    ).replace(
        '"stroke_command_m": .092',
        '"stroke_command_m": .078 if candidate == "A" else .092',
    )


def _egress_contact_policy(policy):
    return policy.replace(
        '    if waypoint(report, prefix + "_unload", (origin[0] - .079, y, z - .039)) is None:\n'
        '        return None\n'
        '    after = waypoint(report, prefix + "_clear", (origin[0] - .079, y, z + .085))',
        '    if candidate == "A":\n'
        '        after = waypoint(report, prefix + "_unload_clear", (origin[0] - .079, y, z + .138))\n'
        '    else:\n'
        '        if waypoint(report, prefix + "_unload", (origin[0] - .079, y, z - .039)) is None:\n'
        '            return None\n'
        '        after = waypoint(report, prefix + "_clear", (origin[0] - .079, y, z + .085))',
    )


def _competitive_policy(policy: str) -> str:
    return _PUBLIC_FEEDBACK + policy.replace(
        'read_opening(report, get_observation("agentview"), "before_push_" + candidate)',
        'fresh_opening(report, "before_push_" + candidate)',
    ).replace(
        '    center = current["payload_m"]\n'
        '    hand = current["hand_m"]\n'
        '    corridor = center is not None and side * (hand[1] - center[1]) >= corridor_outer\n'
        '    if corridor:\n'
        '        corridor = (abs(hand[0] - center[0]) <= corridor_x\n'
        '                    and .010 <= hand[2] - center[2] <= .073)\n',
        '    if not stable or not on_pickup_corridor(current, side):\n'
        '        current, stable = refresh_handoff(report, current, stable, side)\n'
        '        if current is None:\n'
        '            return False\n'
        '    center = current["payload_m"]\n'
        '    corridor = on_pickup_corridor(current, side)\n',
    ).replace(
        '    report["policy_diagnostics"]["directional_handoff"] = claim',
        '    claim["observation"] = current["id"]\n'
        '    opening = current["opening_m"]\n'
        '    claim["public_opening_low"] = (opening is not None and current["sampled_step"] == current["step"]\n'
        '                                   and opening < min_open + readout_margin)\n'
        '    report["policy_diagnostics"]["directional_handoff"] = claim',
    ).replace(
        '        return fail(report, "pickup_lift", "public_lift_unconfirmed")',
        '        if not regrasp_once(report, cube, center, side, lifted):\n'
        '            if "failed_phase" not in report:\n'
        '                return fail(report, "pickup_lift", "public_lift_unconfirmed")\n'
        '            return False',
    ).replace('    return stage_pickup(report, side)', '    return pick_with_feedback(report, side, first)')


_PAYLOAD_VIEW_SOURCE = '''
def side_target(observation, channel):
    camera = observation.cameras["retainer_sideview"]
    rgb, depth = camera.rgb, camera.depth_m
    dominant = rgb[:, :, channel]
    mask = ((depth > 0) & (dominant > 1.65 * rgb[:, :, (channel + 1) % 3])
            & (dominant > 1.65 * rgb[:, :, (channel + 2) % 3]))
    rows, columns = mask.nonzero()
    z = depth[rows, columns]
    if len(z) < 8:
        return None, len(z)
    k = camera.intrinsics
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    t = camera.camera_pose.as_matrix()
    wx = t[0, 0] * x + t[0, 1] * y + t[0, 2] * z + t[0, 3]
    wy = t[1, 0] * x + t[1, 1] * y + t[1, 2] * z + t[1, 3]
    wz = t[2, 0] * x + t[2, 1] * y + t[2, 2] * z + t[2, 3]
    heights = sorted(wz.tolist())
    top = heights[int(0.80 * (len(heights) - 1))]
    upper = wz >= top - .007
    xs, ys = sorted(wx[upper].tolist()), sorted(wy[upper].tolist())
    return (xs[len(xs) // 2], ys[len(ys) // 2], top), len(z)


def read_payload(report, phase):
    obs = get_observation(("agentview", "retainer_sideview"))
    step = control_step(obs)
    hand = hand_xyz(obs)
    cube, pixels = side_target(obs, 1)
    stamp = obs.cameras["retainer_sideview"].timestamp_s
    sampled = None if stamp is None else int(round(stamp * 20))
    row = {"id": phase, "step": step, "sampled_step": sampled, "hand_m": hand,
           "payload_m": cube, "green_pixels": pixels, "paired_overhead_payload_m": target_on(obs, 1)}
    report["policy_diagnostics"].setdefault("payload_readouts", []).append(row)
    return row


def near_lifted_payload(row, start_top):
    cube, hand = row["payload_m"], row["hand_m"]
    return (row["sampled_step"] == row["step"] and cube is not None and cube[2] >= start_top + .040
            and math.dist(cube, hand) <= .055)


def confirm_transport(report, start_top):
    first = read_payload(report, "lifted_payload")
    if not near_lifted_payload(first, start_top):
        return False
    x, y, z = first["hand_m"]
    pad_y = report["pad_origin"][1]
    offset = math.copysign(.026, pad_y - y)
    if waypoint(report, "payload_tracking_move", (x, y + offset, z + .010), turned=True) is None:
        return False
    after = read_payload(report, "transported_payload")
    if not near_lifted_payload(after, start_top):
        return False
    before_offset = tuple(cube - hand for cube, hand in zip(first["payload_m"], first["hand_m"]))
    after_offset = tuple(cube - hand for cube, hand in zip(after["payload_m"], after["hand_m"]))
    moved = math.copysign(1, offset) * (after["payload_m"][1] - first["payload_m"][1]) >= .012
    follows = moved and math.dist(before_offset, after_offset) <= .018
    report["policy_diagnostics"]["payload_transport_confirmed"] = follows
    return follows
'''


def _payload_feedback(policy):
    check = '''    cube = target_on(lifted, 1)
    if cube is None:
        cube = target_on(get_observation("agentview"), 1)
    if cube is None or cube[2] <= top + .040:
'''
    recovery = '''        if not regrasp_once(report, cube, center, side, lifted):
            if "failed_phase" not in report:
                return fail(report, "pickup_lift", "public_lift_unconfirmed")
            return False'''
    policy = policy.replace(check + recovery, check + '''        if cube is not None and math.dist(cube, center) <= .012:
            if not regrasp_once(report, cube, center, side, lifted):
                return fail(report, "pickup_lift", "bounded_regrasp_unconfirmed")''')
    policy = policy.replace(check + '        return fail(report, "pickup_lift", "public_lift_unconfirmed")\n', "")
    policy = policy.replace(
        '    px, py, pz = report["pad_origin"]',
        '    if not confirm_transport(report, top):\n'
        '        if "failed_phase" not in report:\n'
        '            return fail(report, "pickup_lift", "public_payload_motion_unconfirmed")\n'
        '        return False\n'
        '    px, py, pz = report["pad_origin"]',
    ).replace(
        '    return waypoint(report, "place_clear", (px, py, pz + .225), turned=True) is not None',
        '    if waypoint(report, "place_clear", (px, py, pz + .205), turned=True) is None:\n'
        '        return False\n'
        '    read_payload(report, "released_payload")\n'
        '    return True',
    )
    return _PAYLOAD_VIEW_SOURCE + policy


_OPENING_VIEW_SOURCE = '''
def opening_view(report, obs, tab, payload):
    opening = opening_estimate(report, tab, payload)
    if opening is not None:
        return opening, payload, "agentview", None, None
    if "retainer_sideview" not in obs.cameras:
        return None, payload, "agentview", None, "paired_view_needed"
    side_tab, tab_pixels = side_target(obs, 0)
    origin = report.get("side_tab_origin")
    if side_tab is None or origin is None:
        return None, payload, "retainer_sideview", tab_pixels, "red_tab_unavailable"
    if payload is None:
        payload, payload_pixels = side_target(obs, 1)
        cube_origin = report.get("side_cube_origin")
    else:
        cube_origin = report["cube_origin"]
    if payload is None or cube_origin is None:
        return None, payload, "retainer_sideview", tab_pixels, "payload_unavailable"
    displacement = side_tab[0] - origin[0]
    if (abs(side_tab[1] - origin[1]) > .012
            or abs(displacement - (payload[0] - cube_origin[0])) > .012):
        return None, payload, "retainer_sideview", tab_pixels, "geometry_disagreement"
    return (displacement + payload[0] - cube_origin[0]) / 2, payload, "retainer_sideview", tab_pixels, None
'''


def _opening_feedback(policy):
    policy = policy.replace(
        '    opening = opening_estimate(report, tab, payload)\n    stamp = obs.cameras["agentview"].timestamp_s',
        '    opening, payload, view, tab_pixels, invalid = opening_view(report, obs, tab, payload)\n'
        '    stamp = obs.cameras[view].timestamp_s',
    ).replace(
        '"tab_m": tab, "payload_m": payload, "hand_m": hand_xyz(obs),',
        '"tab_m": tab, "payload_m": payload, "hand_m": hand_xyz(obs), '
        '"opening_camera": view, "side_tab_pixels": tab_pixels, "invalid_reason": invalid,',
    ).replace(
        '        obs = get_observation("agentview")\n        row = read_opening(report, obs, event_id)',
        '        obs = get_observation(("agentview", "retainer_sideview"))\n'
        '        row = read_opening(report, obs, event_id)',
    ).replace(
        'read_opening(report, get_observation("agentview"), reading_id)',
        'read_opening(report, get_observation(("agentview", "retainer_sideview")), reading_id)',
    ).replace(
        '    report["policy_diagnostics"]["directional_readouts"] = []',
        '    initial = get_observation(("agentview", "retainer_sideview"))\n'
        '    report["side_tab_origin"] = side_target(initial, 0)[0]\n'
        '    report["side_cube_origin"] = side_target(initial, 1)[0]\n'
        '    report["policy_diagnostics"]["directional_readouts"] = []',
    )
    return _OPENING_VIEW_SOURCE + policy


_TIMED_SOURCE = '''
def approach_waypoint(report, phase, target, *, max_steps=65):
    joints = pose_joints(*target)
    steps = 0
    after = None
    accepted = False
    reason = None
    tolerance = .008 if phase == "pickup_descend" else .011
    while steps < max_steps:
        motion = move_to_joints(joints, tolerance=.017, max_steps=min(5, max_steps - steps))
        after = motion.final_observation
        steps += motion.steps_executed
        reason = None if motion.ok else motion.error.details.get("reason")
        if after is None or motion.terminated or motion.truncated or reason not in (None, "joint_convergence_timeout"):
            break
        if math.dist(hand_xyz(after), target) <= tolerance:
            accepted = True
            break
        if motion.steps_executed == 0:
            break
    report["policy_diagnostics"]["waypoints"].append({
        "phase": phase, "target_m": target, "hand_m": None if after is None else hand_xyz(after),
        "end_s": None if after is None else after.timestamp_s, "steps": steps,
        "reason": None if accepted else reason or "joint_cartesian_target_unreached",
    })
    if not accepted:
        fail(report, phase, "joint_tracking_target_unreached")
        return None
    return after


def close_for_lift():
    result = set_grippers({"primary": 0.0})
    if not result.ok:
        return False
    joints = result.final_observation.robot_state.joint_positions["primary"]
    for index in range(10):
        result = move_to_joints(joints, max_steps=1)
        if not result.ok:
            return False
    return result.final_observation.robot_state.gripper_positions["primary"] <= .65
'''


def _timed_handoff(policy, *, keep_turn=False):
    policy = policy.replace(
        '    opening = opening_estimate(report, tab, payload)\n    if opening is not None:',
        '    opening = opening_estimate(report, tab, payload)\n'
        '    overhead_stamp = obs.cameras["agentview"].timestamp_s\n'
        '    overhead_current = overhead_stamp is not None and int(round(overhead_stamp * 20)) == control_step(obs)\n'
        '    if opening is not None and overhead_current:',
    ).replace(
        '    if payload is None:\n        payload, payload_pixels = side_target(obs, 1)',
        '    if payload is None or not overhead_current:\n        payload, payload_pixels = side_target(obs, 1)',
    ).replace(
        '    return (displacement + payload[0] - cube_origin[0]) / 2, payload, "retainer_sideview", tab_pixels, None',
        '    return min(displacement, payload[0] - cube_origin[0]), payload, "retainer_sideview", tab_pixels, None',
    ).replace(
        '    if candidate == "A":\n'
        f'        after = waypoint(report, prefix + "_unload_clear", (origin[0] + {TRACKED_EGRESS_OFFSET_X_M}, y, z + '
        f'{TRACKED_EGRESS_RISE_M}), max_steps={TRACKED_EGRESS_STEPS})\n'
        '    else:\n'
        '        if waypoint(report, prefix + "_unload", (origin[0] - .079, y, z - .039)) is None:\n'
        '            return None\n'
        '        after = waypoint(report, prefix + "_clear", (origin[0] - .079, y, z + .085))',
        f'    after = waypoint(report, prefix + "_unload_clear", (origin[0] + {TRACKED_EGRESS_OFFSET_X_M}, y, z + '
        f'{TRACKED_EGRESS_RISE_M}), max_steps={TRACKED_EGRESS_STEPS})',
    ).replace(
        '    if not open_gripper().ok:\n        return fail(report, "pickup_open", "gripper_open_failed")',
        '    if not set_grippers({"primary": 1.0}).ok:\n'
        '        return fail(report, "pickup_open", "gripper_open_failed")',
    ).replace(
        'top + .145), turned=True) is None:\n        return False\n    if waypoint(report, "pickup_outer",',
        'top + .122)) is None:\n        return False\n    if waypoint(report, "pickup_outer",',
    ).replace(
        '    if not close_gripper().ok:\n        return fail(report, "pickup_close", "gripper_close_failed")',
        '    read_opening(report, get_observation(("agentview", "retainer_sideview")), "pickup_before_grasp")\n'
        '    if not close_for_lift():\n        return fail(report, "pickup_close", "gripper_close_failed")',
    ).replace(
        '    first = program_name\n    if program_name == "C":\n        first = "A" if side is None or side > 0 else "B"',
        '    first = program_name\n    if program_name == "C":\n        first = "A" if side is None else "B"',
    ).replace(
        '    diagnostics["handoff_before_reopen"] = gate',
        '    if not close_gripper().ok:\n        return fail(report, "pickup_reopen", "gripper_close_failed")\n'
        '    diagnostics["handoff_before_reopen"] = gate',
    )
    for phase in ("pickup_outer_high", "pickup_outer", "pickup_ingress", "pickup_descend"):
        begin = f'waypoint(report, "{phase}", '
        start = policy.index(begin)
        end = policy.index("\n", start)
        line = policy[start:end].replace(begin, f'approach_waypoint(report, "{phase}", ')
        policy = policy[:start] + line.replace(", turned=True)", ")") + policy[end:]
    return _TIMED_SOURCE + (policy if keep_turn else policy.replace(', turned=True)', ')'))


_SUPPORTED_PAYLOAD = '''
def supported_payload(payload, origin):
    return (payload is not None and origin is not None and abs(payload[1] - origin[1]) <= .016
            and abs(payload[2] - origin[2]) <= .018)
'''


def _return_clearance(policy):
    return _SUPPORTED_PAYLOAD + policy.replace(
        'def opening_view(report, obs, tab, payload):\n    opening',
        'def opening_view(report, obs, tab, payload):\n'
        '    if not supported_payload(payload, report["cube_origin"]):\n        payload = None\n'
        '    opening',
    ).replace(
        '    if payload is None or cube_origin is None:\n        return None, payload, "retainer_sideview",',
        '    if not supported_payload(payload, cube_origin):\n'
        '        return None, None, "retainer_sideview",',
    ).replace(
        '"opening_camera": view, "side_tab_pixels": tab_pixels, "invalid_reason": invalid,',
        '"opening_camera": view, "side_tab_pixels": tab_pixels, "invalid_reason": invalid, '
        '"overhead_payload_m": target_on(obs, 1),',
    ).replace(
        'prefix + "_push_extend", (origin[0] + .068, y, z - .021)',
        'prefix + "_push_extend", (origin[0] + .078, y, z - .021)',
    ).replace(
        '"stroke_command_m": .078 if candidate == "A" else .092',
        '"stroke_command_m": .078 if candidate == "A" else .102',
    ).replace(
        'def approach_waypoint(report, phase, target, *, max_steps=65):\n    joints = pose_joints(*target)',
        'def approach_waypoint(report, phase, target, *, max_steps=65):\n    joints = pose_joints(*target)\n'
        '    joints = joints[:6] + (joints[6] + math.pi / 2,)',
    ).replace(
        '    tolerance = .008 if phase == "pickup_descend" else .011',
        '    tolerance = .011',
    ).replace(
        'after = waypoint(report, prefix + "_unload_clear", (origin[0] + -0.024, y, z + 0.131), max_steps=96)',
        'after = approach_waypoint(report, prefix + "_unload_clear", (origin[0] - .024, y, z + .131), max_steps=96)',
    )


_STAGED_GRASP = '''
def grasp_waypoint(report, phase, target, *, max_steps, tolerance, wrist_tolerance):
    joints = pose_joints(*target)
    joints = joints[:6] + (joints[6] + math.pi / 2,)
    steps = 0
    after = None
    reason = None
    accepted = False
    wrist_error = None
    while steps < max_steps:
        motion = move_to_joints(joints, tolerance=.017, max_steps=min(4, max_steps - steps))
        after = motion.final_observation
        steps += motion.steps_executed
        reason = None if motion.ok else motion.error.details.get("reason")
        if after is None or motion.terminated or motion.truncated or reason not in (None, "joint_convergence_timeout"):
            break
        wrist_error = abs(after.robot_state.joint_positions["primary"][6] - joints[6])
        offset = tuple(a - b for a, b in zip(hand_xyz(after), target, strict=True))
        if math.hypot(*offset[:2]) <= tolerance and abs(offset[2]) <= tolerance and wrist_error <= wrist_tolerance:
            accepted = True
            break
        if motion.steps_executed == 0:
            break
    report["policy_diagnostics"]["waypoints"].append({
        "phase": phase, "target_m": target, "hand_m": None if after is None else hand_xyz(after),
        "end_s": None if after is None else after.timestamp_s, "steps": steps,
        "wrist_error_rad": wrist_error, "wrist_tolerance_rad": wrist_tolerance,
        "reason": None if accepted else reason or "grasp_pose_unreached",
    })
    if not accepted:
        fail(report, phase, "joint_tracking_grasp_pose_unreached")
    return after, accepted, after is not None and not (motion.terminated or motion.truncated)


def grasp_retreat(report, after, high):
    x, y, z = hand_xyz(after)
    failure = report["failed_phase"], report["motion_error"]
    grasp_waypoint(report, "pickup_grasp_retreat", (x, y, max(z, high)), max_steps=24,
                   tolerance=.010, wrist_tolerance=.25)
    report["failed_phase"], report["motion_error"] = failure


def close_staged_for_lift(report, target):
    # Keep the descent pose active while the jaws travel. Holding the first
    # post-command measurement leaves the approach residual in the grasp.
    result = set_grippers({"primary": 0.0})
    if not result.ok:
        return False
    joints = pose_joints(*target)
    joints = joints[:6] + (joints[6] + math.pi / 2,)
    steps = 0
    after = result.final_observation
    reason = None
    while steps < 10:
        result = move_to_joints(joints, tolerance=.017, max_steps=min(5, 10 - steps))
        steps += result.steps_executed
        after = result.final_observation
        reason = None if result.ok else result.error.details.get("reason")
        if (after is None or result.terminated or result.truncated or not result.steps_executed
                or reason not in (None, "joint_convergence_timeout")):
            break
    report["policy_diagnostics"]["waypoints"].append({
        "phase": "pickup_close_hold", "target_m": target,
        "hand_m": None if after is None else hand_xyz(after),
        "end_s": None if after is None else after.timestamp_s, "steps": steps, "reason": reason,
    })
    return (steps == 10 and after is not None and not (result.terminated or result.truncated)
            and reason in (None, "joint_convergence_timeout")
            and after.robot_state.gripper_positions["primary"] <= .65)


def staged_descent(report, center):
    x, y, top = center
    current = read_opening(report, get_observation(("agentview", "retainer_sideview")), "pickup_pregrasp_remeasure")
    measured = current["payload_m"]
    fresh = current["sampled_step"] == current["step"]
    # A supported cube can move along the spring axis between ingress and descent.
    # Check the fresh binding against the previous one before using it below the corridor.
    if (not fresh or measured is None or abs(measured[0] - x) > .012
            or abs(measured[1] - y) > .007 or abs(measured[2] - top) > .007):
        fail(report, "pickup_pregrasp_remeasure", "fresh_supported_payload_unavailable")
        grasp_retreat(report, get_observation("agentview"), top + .061)
        return None
    x, y, top = measured
    for phase, height, limit, tolerance, wrist in (
        ("pickup_pregrasp", .055, 24, .007, .23),
        ("pickup_descend_upper", .022, 20, .007, .16),
        ("pickup_descend", -.009, 23, .007, .10),
    ):
        after, accepted, can_retreat = grasp_waypoint(
            report, phase, (x, y, top + height), max_steps=limit, tolerance=tolerance, wrist_tolerance=wrist)
        if not accepted:
            if can_retreat:
                read_opening(report, get_observation(("agentview", "retainer_sideview")), "pickup_before_grasp_retreat")
                grasp_retreat(report, after, top + .061)
            return None
    return measured
'''


def _staged_grasp(policy):
    return _STAGED_GRASP + policy.replace(
        '    if approach_waypoint(report, "pickup_descend", (x, y, top - .012)) is None:\n        return False',
        '    center = staged_descent(report, center)\n'
        '    if center is None:\n'
        '        return False\n'
        '    x, y, top = center',
    ).replace(
        '    if not close_for_lift():',
        '    if not close_staged_for_lift(report, (x, y, top - .009)):',
    )


_PAIRED_UNLOAD_SOURCE = '''
unload_views = ("agentview", "retainer_sideview")


def unload_camera_status(obs, name):
    camera = obs.cameras.get(name)
    if camera is None:
        return "camera_missing"
    state = obs.robot_state
    if (state.base_frame != "robot0_base" or camera.camera_pose.frame != state.base_frame
            or state.end_effector_poses["primary"].frame != state.base_frame
            or camera.frame != "camera/" + name):
        return "reference_frame_mismatch"
    stamps = (camera.timestamp_s, state.timestamp_s)
    if any(stamp is None or abs(stamp - obs.timestamp_s) > 1e-6 for stamp in stamps):
        return "asynchronous_frame"
    return None


def unload_camera_reading(report, obs, name):
    camera = obs.cameras.get(name)
    row = {"timestamp_s": None if camera is None else camera.timestamp_s,
           "tab_m": None, "payload_m": None, "tab_pixels": None, "opening_m": None,
           "invalid_reason": unload_camera_status(obs, name)}
    if row["invalid_reason"] is not None:
        return row
    if name == "agentview":
        tab, payload = target_on(obs, 0), target_on(obs, 1)
        tab_origin, cube_origin = report["tab_origin"], report["cube_origin"]
    else:
        tab, row["tab_pixels"] = side_target(obs, 0)
        payload = side_target(obs, 1)[0]
        tab_origin, cube_origin = report["side_tab_origin"], report["side_cube_origin"]
    row.update(tab_m=tab, payload_m=payload)
    if tab is None or tab_origin is None:
        row["invalid_reason"] = "red_tab_unavailable"
    elif payload is None or cube_origin is None:
        row["invalid_reason"] = "payload_unavailable"
    else:
        tab_dx = tab[0] - tab_origin[0]
        payload_dx = payload[0] - cube_origin[0]
        if (not supported_payload(payload, cube_origin) or abs(tab[1] - tab_origin[1]) > .012
                or abs(tab[2] - tab_origin[2]) > .012 or abs(tab_dx - payload_dx) > .012):
            row["invalid_reason"] = "geometry_disagreement"
        else:
            row["opening_m"] = (tab_dx + payload_dx) / 2 if name == "agentview" else min(tab_dx, payload_dx)
    return row


def read_unload_boundary(report, obs, candidate, stage):
    frames = {name: unload_camera_reading(report, obs, name) for name in unload_views}
    valid = [name for name, row in frames.items() if row["opening_m"] is not None]
    conflict = any(row["invalid_reason"] == "geometry_disagreement" for row in frames.values())
    if len(valid) == 2:
        conflict |= abs(frames[valid[0]]["opening_m"] - frames[valid[1]]["opening_m"]) > .012
    selected = valid[0] if valid and not conflict else None
    reading = frames[selected] if selected is not None else {}
    step = control_step(obs)
    event_id = "opening_unload_" + stage
    frame_id = event_id + "_" + candidate
    row = {"id": event_id, "frame_id": frame_id, "step": step,
           "timestamp_s": obs.timestamp_s, "sampled_step": None if selected is None else step,
           "opening_camera": selected, "opening_m": reading.get("opening_m"), "tab_m": reading.get("tab_m"),
           "payload_m": reading.get("payload_m"), "hand_m": hand_xyz(obs),
           "wrist_rad": float(obs.robot_state.joint_positions["primary"][6]), "camera_candidates": frames,
           "invalid_reason": "geometry_disagreement" if conflict else "paired_view_missing" if not valid else None}
    report[frame_id] = obs
    report["policy_diagnostics"]["directional_readouts"].append(row)
    return row


def bind_after_unload(report, candidate):
    phase = "opening_clear_" + candidate
    obs = get_observation(unload_views)
    first = read_unload_boundary(report, obs, candidate, "first")
    row = first
    attempts = report["policy_diagnostics"].setdefault("unload_boundaries", [])
    record = {"candidate": candidate, "first": first, "retest": None, "retest_steps": 0,
              "retest_seconds": 0., "opening_change_m": None, "consumed_readout": None}
    attempts.append(record)
    if first["invalid_reason"] == "paired_view_missing":
        x, y, z = first["hand_m"]
        if z < report["tab_origin"][2] + .115:
            fail(report, phase, "unload_retest_clearance_unverified")
            return None
        moved = approach_waypoint(report, "opening_unload_retest", (x - .044, y, z), max_steps=24)
        obs = get_observation(unload_views)
        row = read_unload_boundary(report, obs, candidate, "retest")
        record.update(retest=row, retest_steps=row["step"] - first["step"],
                      retest_seconds=obs.timestamp_s - first["timestamp_s"])
        if moved is None:
            return None
    if row["opening_m"] is None:
        reason = ("unload_public_geometry_conflict" if row["invalid_reason"] == "geometry_disagreement"
                  else "unload_opening_unobserved")
        fail(report, phase, reason)
        return None
    if not opening_ready(row):
        fail(report, phase, "unload_public_opening_out_of_range")
        return None
    tab = row["tab_m"]
    if not carrier_clear(tab, obs):
        x, y, z = hand_xyz(obs)
        if waypoint(report, phase, (x, y, tab[2] + .132)) is None:
            return None
        obs = get_observation(unload_views)
        row = read_unload_boundary(report, obs, candidate, "clear")
        if not opening_ready(row) or not carrier_clear(row["tab_m"], obs):
            fail(report, phase, "unload_clearance_unverified")
            return None
    record["consumed_readout"] = row["frame_id"]
    return obs
'''


def _paired_unload(policy):
    start = policy.index('    phase = "opening_clear_" + candidate')
    end = policy.index('    report["after_stroke"] = off', start)
    policy = policy[:start] + '''    off = bind_after_unload(report, candidate)
    if off is None:
        return False
''' + policy[end:]
    return _PAIRED_UNLOAD_SOURCE + policy.replace(
        '    report["side_tab_origin"] = side_target(initial, 0)[0]\n'
        '    report["side_cube_origin"] = side_target(initial, 1)[0]',
        '    side_bound = unload_camera_status(initial, "retainer_sideview") is None\n'
        '    if unload_camera_status(initial, "agentview") is not None:\n'
        '        return fail(report, "entry_binding", "unload_baseline_frame_unverified")\n'
        '    report["opening_unload_baseline"] = initial\n'
        '    report["side_tab_origin"] = side_target(initial, 0)[0] if side_bound else None\n'
        '    report["side_cube_origin"] = side_target(initial, 1)[0] if side_bound else None',
    )


_SAME_VIEW_PREGRASP_SOURCE = '''
def pregrasp_payloads(report, obs, phase):
    frames = {}
    for view in ("retainer_sideview", "agentview"):
        row = unload_camera_reading(report, obs, view)
        frames[view] = row
    report[phase] = obs
    return frames


def remeasure_pickup_payload(report):
    obs = get_observation(unload_views)
    frames = pregrasp_payloads(report, obs, "pickup_pregrasp_views")
    references = report["pickup_payload_references"]
    selected = None
    for view, row in frames.items():
        previous = references[view]
        payload, origin = row["payload_m"], previous["payload_m"]
        if row["invalid_reason"] is not None or previous["invalid_reason"] is not None:
            continue
        offset = tuple(new - old for new, old in zip(payload, origin, strict=True))
        row["delta_from_handoff_m"] = offset
        if selected is None and abs(offset[0]) <= .012 and abs(offset[1]) <= .007 and abs(offset[2]) <= .007:
            selected = view
    chosen = frames[selected] if selected is not None else {}
    step = control_step(obs)
    report["policy_diagnostics"]["directional_readouts"].append({
        "id": "pickup_pregrasp_remeasure", "step": step, "sampled_step": step if chosen else None,
        "opening_camera": selected, "opening_m": chosen.get("opening_m"), "tab_m": chosen.get("tab_m"),
        "payload_m": chosen.get("payload_m"), "hand_m": hand_xyz(obs), "camera_candidates": frames,
        "handoff_cameras": references, "invalid_reason": None if chosen else "same_view_payload_unverified",
    })
    return chosen.get("payload_m"), obs
'''


def _same_view_pregrasp(policy):
    start = policy.index('    current = read_opening(report, get_observation(("agentview", "retainer_sideview")), '
                         '"pickup_pregrasp_remeasure")')
    end = policy.index('    x, y, top = measured', start)
    policy = policy[:start] + '''    measured, obs = remeasure_pickup_payload(report)
    if measured is None:
        fail(report, "pickup_pregrasp_remeasure", "fresh_supported_payload_unavailable")
        grasp_retreat(report, obs, top + .061)
        return None
''' + policy[end:]
    return _SAME_VIEW_PREGRASP_SOURCE + policy.replace(
        '    report["u_started"] = True\n    x, y, top = center',
        '    report["u_started"] = True\n'
        '    binding = get_observation(unload_views)\n'
        '    report["pickup_payload_references"] = pregrasp_payloads(report, binding, "pickup_handoff_views")\n'
        '    x, y, top = center',
    )


_MEASURED_OPENING_SOURCE = '''
def open_until_clear(report, phase):
    # Keep the current joint target while opening, as in the original primitive.
    first = None
    for index in range(30):
        motion = set_grippers({"primary": 1.0})
        obs = motion.final_observation
        if obs is None or not motion.ok:
            return False
        step = control_step(obs)
        if first is None:
            first = step
        width = obs.robot_state.gripper_positions["primary"]
        if width >= .95:
            report["policy_diagnostics"].setdefault("gripper_openings", []).append({
                "phase": phase, "first_action_step": first, "end_step": step,
                "steps": index + 1, "gripper_position": width,
            })
            return True
    return False
'''


def _bounded_retained_release(policy):
    for phase in ("pickup_open", "place_release"):
        policy = policy.replace(
            f'    if not open_gripper().ok:\n        return fail(report, "{phase}",',
            f'    if not open_until_clear(report, "{phase}"):\n        return fail(report, "{phase}",',
        )
    return _MEASURED_OPENING_SOURCE + policy


def source_for(
    program: str, *, selector_source: str | None = None, c_profile: str | None = None,
    control_profile: str | None = None,
) -> str:
    """Compile a fixed candidate or the goal-aware closed-loop controller."""
    from geoevo.workorder_events import PUBLIC_HANDOFF_SOURCE

    if program not in PROGRAMS:
        raise ValueError(f"Unregistered retainer program: {program}")
    bindings = {
        "program_name": program, "candidate_strokes": CANDIDATES, "direction_signs": DIRECTIONS,
        "min_open": MIN_OPEN_M, "max_open": MAX_OPEN_M, "readout_margin": READOUT_MARGIN_M,
        "stable_steps": STABLE_STEPS, "handoff_ttl": HANDOFF_TTL_STEPS,
        "corridor_outer": CORRIDOR_OUTER_M, "corridor_x": CORRIDOR_X_M,
    }
    settings = "\n".join(f"{name} = {value!r}" for name, value in bindings.items())
    if c_profile is not None and c_profile != PUBLIC_FEEDBACK:
        raise ValueError(f"Unregistered feedback profile: {c_profile}")
    policy = _competitive_policy(_POLICY) if program == "C" and c_profile else _POLICY
    if control_profile is not None:
        if control_profile not in CONTROL_PROFILES:
            raise ValueError(f"Unregistered contact control profile: {control_profile}")
        paired_unload = control_profile in (PAIRED_UNLOAD, SAME_VIEW_PREGRASP)
        preoriented = control_profile == PREORIENTED_GRASP or paired_unload
        staged_grasp = control_profile == STAGED_GRASP or preoriented
        contact_profile = RETURN_CLEARANCE if staged_grasp else control_profile
        policy = _contact_policy(policy)
        if contact_profile in (TRACKED_CONTACT, LIFTED_CONTACT, EGRESS_CONTACT, TRACKED_EGRESS_CONTACT,
                               *SIDE_VIEW_PROFILES):
            policy = _tracked_contact_policy(policy)
        if contact_profile in (LIFTED_CONTACT, EGRESS_CONTACT, TRACKED_EGRESS_CONTACT, *SIDE_VIEW_PROFILES):
            policy = _lifted_contact_policy(policy)
        if contact_profile in (EGRESS_CONTACT, TRACKED_EGRESS_CONTACT, *SIDE_VIEW_PROFILES):
            policy = _egress_contact_policy(policy)
        if contact_profile in (TRACKED_EGRESS_CONTACT, *SIDE_VIEW_PROFILES):
            policy = policy.replace(
                'prefix + "_unload_clear", (origin[0] - .079, y, z + .138))',
                f'prefix + "_unload_clear", (origin[0] + {TRACKED_EGRESS_OFFSET_X_M}, y, z + '
                f'{TRACKED_EGRESS_RISE_M}), max_steps={TRACKED_EGRESS_STEPS})',
            )
        if contact_profile in SIDE_VIEW_PROFILES:
            policy = _payload_feedback(policy)
        if contact_profile in (OPENING_FEEDBACK, TIMED_HANDOFF, RETURN_CLEARANCE):
            policy = _opening_feedback(policy)
        if contact_profile in (TIMED_HANDOFF, RETURN_CLEARANCE):
            policy = _timed_handoff(policy, keep_turn=contact_profile == RETURN_CLEARANCE)
        if contact_profile == RETURN_CLEARANCE:
            policy = _return_clearance(policy)
        if staged_grasp:
            policy = _staged_grasp(policy)
        if preoriented:
            policy = policy.replace(
                'prefix + "_unload_clear", (origin[0] - .024, y, z + .131)',
                'prefix + "_unload_clear", (origin[0] + .020, y, z + .131)',
            )
        if paired_unload:
            policy = _paired_unload(policy)
        if control_profile == SAME_VIEW_PREGRASP:
            policy = _same_view_pregrasp(policy)
        bindings.update(control_profile=control_profile,
                        readout_margin=.003 if control_profile == SEGMENTED_CONTACT else .004)
        settings = "\n".join(f"{name} = {value!r}" for name, value in bindings.items())
    if selector_source is not None:
        if program != "C":
            raise ValueError("Frozen selection must use the directional C recovery path")
        policy = selector_source + "\n" + policy.replace(
            '    if not evaluate_open(report, first):',
            '    selection = select_retainer_opening(report, goal)\n'
            '    report["policy_diagnostics"]["frozen_selection"] = selection\n'
            '    if selection["action"] != "C":\n'
            '        first = selection["action"]\n'
            '    if not evaluate_open(report, first):',
        )
    if control_profile == BOUNDED_RETAINED_RELEASE:
        policy = _bounded_retained_release(policy)
    source = compile_free("\n".join((settings, PUBLIC_HANDOFF_SOURCE, policy)))
    if control_profile in (PREORIENTED_GRASP, PAIRED_UNLOAD, SAME_VIEW_PREGRASP):
        # Start the wrist during closed-hand loading. The egress switches to
        # the full grip pose; all public gates still consume their original limits.
        source = source.replace(
            '    if turned:\n        joints = joints[:6] + (joints[6] + math.pi / 2,)',
            '    if turned:\n        joints = joints[:6] + (joints[6] + math.pi / 2,)\n'
            '    elif phase.startswith("opening_"):\n        joints = joints[:6] + (joints[6] + .55,)',
        )
    return source
