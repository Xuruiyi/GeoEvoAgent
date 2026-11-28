"""Public Panda programs for the mirrored rocker and its fixed development paths."""

from geoevo.retainer_policy import public_helpers as retainer_helpers

# Reuse the calibrated Panda geometry, public joint residual handling and full
# pick/place sequence. The old sliding carrier's Q/U functions are task-specific.
_COMMON = retainer_helpers()
_HELPERS = (
    _COMMON[:_COMMON.index('def push_unload(')]
    + _COMMON[_COMMON.index('def pick_place('):_COMMON.index('def common_successor(')]
)

PUBLIC_PROGRAM = '''
def ear_top(observation, split_y, side):
    camera = observation.cameras["agentview"]
    rgb, depth = camera.rgb, camera.depth_m
    red = rgb[:, :, 0]
    rows, cols = ((depth > 0) & (red > 1.65 * rgb[:, :, 1])
                  & (red > 1.65 * rgb[:, :, 2])).nonzero()
    z = depth[rows, cols]
    k = camera.intrinsics
    x = (cols - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    t = camera.camera_pose.as_matrix()
    bx = t[0, 0] * x + t[0, 1] * y + t[0, 2] * z + t[0, 3]
    by = t[1, 0] * x + t[1, 1] * y + t[1, 2] * z + t[1, 3]
    bz = t[2, 0] * x + t[2, 1] * y + t[2, 2] * z + t[2, 3]
    choose = side * (by - split_y) > 0.022
    heights = sorted(bz[choose].tolist())
    if len(heights) < 8:
        return None
    top = heights[int(0.85 * (len(heights) - 1))]
    upper = choose & (bz >= top - 0.003)
    xs, ys = sorted(bx[upper].tolist()), sorted(by[upper].tolist())
    return (xs[len(xs) // 2], ys[len(ys) // 2], top)


def mark(report, name, observation):
    if observation is not None:
        report[name] = observation
        report["policy_diagnostics"]["phase_s"][name] = observation.timestamp_s
    return observation


def route_event(report, kind, side, after, reading, used, action):
    report["policy_diagnostics"]["choices"].append({
        "kind": kind, "side": side, "at_s": after.timestamp_s,
        "opposite_rise_m": reading, "used": used, "next_action": action,
    })


def approach(report, side, prefix):
    x, y, z = report["ear_origins"][side]
    high = waypoint(report, prefix + "_high", (x, y, z + 0.071))
    if high is None:
        return None
    return mark(report, prefix + "_approach",
                waypoint(report, prefix + "_approach", (x, y, z + 0.023)))


def press(report, side, prefix, depth, max_steps):
    x, y, z = report["ear_origins"][side]
    observation = waypoint(report, prefix, (x, y, z - depth), contact=True, max_steps=max_steps)
    mark(report, prefix, observation)
    if observation is None:
        return None, None
    other = ear_top(observation, report["split_y"], -side)
    rise = None if other is None else other[2] - report["ear_origins"][-side][2]
    report["policy_diagnostics"]["presses"].append({
        "phase": prefix, "side": side, "at_s": observation.timestamp_s,
        "target_depth_m": depth, "opposite_top_m": other, "opposite_rise_m": rise,
        "wrist_depth_m": z - hand_xyz(observation)[2],
    })
    return observation, rise


def withdraw(report, side, prefix):
    x, y, z = report["ear_origins"][side]
    release = waypoint(report, prefix + "_retract", (x, y, z + 0.045))
    return mark(report, prefix + "_retract", release)


def trial(report, side):
    if approach(report, side, "q") is None:
        return False
    observation, rise = press(report, side, "q_contact", 0.010, 34)
    if observation is None:
        return False
    report["response"] = rise
    return withdraw(report, side, "q") is not None


def attempt(report, side, prefix):
    if approach(report, side, prefix) is None:
        return None, False
    observation, rise = press(report, side, prefix + "_feel", 0.010, 34)
    if observation is None:
        return None, False
    wrist_depth = report["ear_origins"][side][2] - hand_xyz(observation)[2]
    moving = rise >= 0.0035 if rise is not None else wrist_depth >= 0.0065
    route_event(report, prefix + "_feedback", side, observation, rise,
                "opposite_rise_m" if rise is not None else "wrist_depth_m",
                "deepen" if moving else "retract_and_switch")
    if moving:
        observation, rise = press(report, side, prefix + "_commit", 0.025, 52)
        if observation is None:
            return None, False
        wrist_depth = report["ear_origins"][side][2] - hand_xyz(observation)[2]
        moving = rise >= 0.010 if rise is not None else wrist_depth >= 0.012
        route_event(report, prefix + "_deep_feedback", side, observation, rise,
                    "opposite_rise_m" if rise is not None else "wrist_depth_m",
                    "retract_and_pick" if moving else "retract_and_switch")
    return withdraw(report, side, prefix), moving


def successor(report, side):
    report["u_started"] = True
    report["selected_u"] = "U_L" if side == -1 else "U_R"
    after, qualified = attempt(report, side, "u")
    if after is None:
        return False
    if not qualified:
        after, qualified = attempt(report, -side, "recovery")
    if after is None:
        return False
    if not qualified:
        return fail(report, "release_both_sides", "no_public_qualifying_travel")
    mark(report, "after_stroke", after)
    # Rebind from the side before the transit waypoint covers the cube in RGB-D.
    mark(report, "pick_binding", after)
    center = target_on(after, 1)
    if center is None:
        return fail(report, "pick_binding", "green_cube_unobserved_after_release")
    x, y, z = center
    if waypoint(report, "pick_transit", (x, y, z + 0.120)) is None:
        return False
    return pick_place(report, center)
'''

_MAIN = '''
result = {
    "task_context": get_task_context(), "q_started": False, "u_started": False,
    "response": None, "policy_diagnostics": {"waypoints": [], "phase_s": {}, "choices": [], "presses": []},
}
if not close_gripper().ok:
    fail(result, "entry_close", "gripper_close_failed")
else:
    start = mark(result, "before_q", get_observation("agentview"))
    result["cube_origin"] = target_on(start, 1)
    result["pad_origin"] = target_on(start, 2)
    if result["cube_origin"] is None or result["pad_origin"] is None:
        fail(result, "entry_binding", "green_cube_or_blue_pad_unobserved")
    else:
        result["split_y"] = result["cube_origin"][1]
        result["ear_origins"] = {side: ear_top(start, result["split_y"], side) for side in (-1, 1)}
        result["policy_diagnostics"]["ear_origins_m"] = result["ear_origins"]
        if any(entry is None for entry in result["ear_origins"].values()):
            fail(result, "entry_ears", "red_ear_unobserved")
        elif not run_policy(result) and "failed_phase" not in result:
            fail(result, "policy", "policy_returned_failure")
    mark(result, "after_u", get_observation("agentview"))
'''

_FIXED = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = trial_name
    if trial_side and not trial(report, trial_side):
        return False
    after = mark(report, "after_q", get_observation("agentview"))
    route_event(report, "first_side", fixed_side, after, report["response"], None, "approach")
    return successor(report, fixed_side)
'''
_REFERENCE = '''
def run_policy(report):
    report["q_started"] = True
    report["selected_q"] = trial_name
    if not trial(report, trial_side):
        return False
    after = mark(report, "after_q", get_observation("agentview"))
    reading = report["response"] if expose_readout else None
    side = trial_side if reading is None or reading >= threshold else -trial_side
    route_event(report, "first_side", side, after, reading, "opposite_rise_m", "approach")
    return successor(report, side)
'''


def source_for(q, u, *, threshold=None, expose_readout=True):
    trial_side = {'Q0': 0, 'Q1': -1, 'Q2': 1}[q]
    values = f'trial_name = {q!r}\ntrial_side = {trial_side}\n'
    if u == 'reference':
        if not trial_side or threshold is None:
            raise ValueError('Reference requires a calibrated short trial')
        values += f'threshold = {threshold!r}\nexpose_readout = {expose_readout!r}\n'
        source = _REFERENCE
    else:
        fixed = {'U_L': -1, 'U_R': 1, 'strong': -1}[u]
        values += f'fixed_side = {fixed}\n'
        source = _FIXED
    return '\n'.join((_HELPERS, PUBLIC_PROGRAM, values, source, _MAIN))
