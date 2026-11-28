"""Continue from the actual unloaded latch using public staged button motion."""

from geoevo.m3_lock_policy_v2_1 import source_for as lock_prefix

_SUCCESSOR = """
def reach_waypoint(report, phase, target, contact=False, max_steps=45):
    motion = move_to_joints(
        pose_joints(*target),
        tolerance=0.010 if contact else 0.015,
        max_steps=max_steps,
    )
    after = motion.final_observation
    measured = None if after is None else hand_xyz(after)
    report["policy_diagnostics"]["reach_events"].append({
        "phase": phase,
        "target_m": target,
        "hand_m": measured,
        "end_s": None if after is None else after.timestamp_s,
        "steps": motion.steps_executed,
    })
    if not checked(report, phase, motion, contact=contact):
        return False
    if not contact and math.dist(measured, target) > 0.012:
        return fail(report, phase, "public_cartesian_residual")
    return True


def operate_successor(report, top):
    diagnostics = report["policy_diagnostics"]
    diagnostics["reach_events"] = []
    observation = get_observation(("agentview", "buttonview"))
    plate = rail_center(observation)
    if plate is None:
        return fail(report, "u_side_binding", "slider_position_unobserved")
    # Use the measured plate-to-cap vector to enter from the open side.
    x, y, z = top
    dx, dy = x - plate[0], y - plate[1]
    length = math.hypot(dx, dy)
    if length < 0.030:
        return fail(report, "u_side_binding", "insufficient_public_opening")
    sx, sy = x + 0.032 * dx / length, y + 0.032 * dy / length
    if not reach_waypoint(report, "u_away_high", (sx, sy, 0.144), max_steps=65):
        return False
    observation = get_observation(("agentview", "buttonview"))
    rebound = exposed_cap(observation)
    diagnostics["button_rebind_visible"] = rebound is not None
    if rebound is not None and math.dist(rebound, top) <= 0.012:
        x, y, z = rebound
    diagnostics["button_target_m"] = (x, y, z)

    # Bound joint target changes during low motion so joint-space tracking
    # cannot make the large forward arc of the single old descent command.
    for height in (0.105, 0.066, 0.027, z + 0.058, z + 0.032):
        if not reach_waypoint(report, "u_away_descent", (sx, sy, height)):
            return False
    if not reach_waypoint(report, "u_cap_approach", (x, y, z + 0.032)):
        return False
    if not reach_waypoint(report, "u_cap_prepress", (x, y, z + 0.010)):
        return False
    if not reach_waypoint(report, "u_button_press", (x, y, z - 0.032), contact=True, max_steps=55):
        return False
    if not reach_waypoint(report, "u_button_release", (x, y, z + 0.032), max_steps=65):
        return False
    for height in (0.010, 0.054, 0.098, 0.142):
        if not reach_waypoint(report, "u_button_clear", (sx, sy, height)):
            return False
    return True


"""


_ORIENTED_SUCCESSOR = _SUCCESSOR.replace(
    "pose_joints(*target)", "pose_joints(*target, pitch=0.28)"
).replace(
    '''    if plate is None:
        return fail(report, "u_side_binding", "slider_position_unobserved")
    # Use the measured plate-to-cap vector to enter from the open side.
    x, y, z = top
    dx, dy = x - plate[0], y - plate[1]
    length = math.hypot(dx, dy)
    if length < 0.030:
        return fail(report, "u_side_binding", "insufficient_public_opening")''',
    '''    # A wrist can hide the plate after unloading. In that case, retreat
    # toward the robot base, opposite the positive-X stroke direction.
    x, y, z = top
    diagnostics["side_from_visible_plate"] = plate is not None
    dx, dy = (-1.0, 0.0) if plate is None else (x - plate[0], y - plate[1])
    length = math.hypot(dx, dy)
    if length < 0.030:
        return fail(report, "u_side_binding", "insufficient_public_opening")''',
).replace(
    '''    if not reach_waypoint(report, "u_cap_approach", (x, y, z + 0.032)):
        return False
    if not reach_waypoint(report, "u_cap_prepress", (x, y, z + 0.010)):
        return False
    if not reach_waypoint(report, "u_button_press", (x, y, z - 0.032), contact=True, max_steps=55):
        return False''',
    '''    # Actuate on the exposed half of the cap and keep the palm behind
    # the contact site. Stage the closed-loop joint targets into small moves.
    x, y = x + 0.012 * dx / length, y + 0.012 * dy / length
    diagnostics["button_press_site_m"] = (x, y, z)
    if not reach_waypoint(report, "u_cap_approach", (x, y, z + 0.032)):
        return False
    if not reach_waypoint(report, "u_cap_prepress", (x, y, z + 0.012)):
        return False
    for depth in (0.002, 0.014, 0.026):
        if not reach_waypoint(report, "u_button_press", (x, y, z - depth), contact=True, max_steps=40):
            return False
        visible = exposed_cap(get_observation(("agentview", "buttonview")))
        if visible is not None and z - visible[2] >= 0.009:
            break''',
)


def source_for(variant: str, revision: int = 1) -> str:
    source = lock_prefix(variant)
    if revision == 2:
        source = source.replace("def pose_joints(x, y, z):", "def pose_joints(x, y, z, pitch=0.127):")
        source = source.replace("    pitch = 0.127\n", "")
    elif revision != 1:
        raise ValueError(f"Unknown passage revision {revision}")
    start = source.index("def operate_successor(report, top):")
    end = source.index("def run_policy(report):", start)
    return source[:start] + (_SUCCESSOR if revision == 1 else _ORIENTED_SUCCESSOR) + source[end:]
