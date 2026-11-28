"""Compose two fitted docking routes and an unrestricted public geometric control."""

from geoevo import eccentric_policy_v5

VERSION = "eccentric-docking-public-v1"
ROLES = {"A": -1, "B": 1, "C": None}
STAGING_WAYPOINT_M = .090

_ROUTE = """
def dock(report, lifted, tx, ty, high_z):
    pad = target_on(lifted, 2)
    if pad is None:
        pad = target_on(get_observation("agentview"), 2)
    bound_pad = report["pad"] if pad is None else pad
    marks = beam_marks(lifted)
    center = None if marks is None else beam_center(marks)
    target = report["task_context"].metadata["public_workorder"]["targets"][0]
    if fixed_side is None:
        side = target["side_x"]
        if side == 0:
            side = -1 if hand_xyz(lifted)[0] <= bound_pad[0] else 1
    else:
        side = fixed_side
    report["route_decision"] = lifted
    route = {"decision_step": int(round(lifted.timestamp_s * 20)), "pad_m": bound_pad,
             "pad_confirmed": pad is not None, "beam_m": center, "side_x": side}
    report["policy_diagnostics"]["route"] = route
    waypoint_x = tx + side * staging_waypoint_m
    stage = jaw_waypoint(report, "carry_docking_side", (waypoint_x, ty, high_z))
    if stage is None:
        return False
    report["docking_stage"] = stage
    staged = beam_marks(stage)
    stage_pad = target_on(stage, 2)
    offset = None if staged is None or stage_pad is None else beam_center(staged)[0] - stage_pad[0]
    route.update(stage_step=int(round(stage.timestamp_s * 20)), public_stage_offset_m=offset)
    if offset is not None and side * offset < target["stage_abs_x_min_m"]:
        extra = min(.025, target["stage_abs_x_min_m"] + .012 - side * offset)
        stage = jaw_waypoint(report, "carry_docking_rebind", (waypoint_x + side * extra, ty, high_z))
        if stage is None:
            return False
        report["docking_stage"] = stage
        staged = beam_marks(stage)
        stage_pad = target_on(stage, 2)
        offset = None if staged is None or stage_pad is None else beam_center(staged)[0] - stage_pad[0]
        route.update(stage_step=int(round(stage.timestamp_s * 20)), public_stage_offset_m=offset)
    return jaw_waypoint(report, "carry_above_pad", (tx, ty, high_z)) is not None

"""


def source_for(role):
    source = eccentric_policy_v5.source_for("empty", "strong")
    old = '    if jaw_waypoint(report, "carry_above_pad", (tx, ty, z + .118)) is None:'
    if source.count(old) != 1:
        raise ValueError("The archived carry controller no longer has the docking splice point")
    source = source.replace(old, "    if not dock(report, lifted, tx, ty, z + .118):")
    source = source.replace('phase in ("carry_lift", "carry_above_pad")',
                            'phase in ("carry_lift", "carry_above_pad", '
                            '"carry_docking_side", "carry_docking_rebind")')
    source = source.replace('phase == "carry_above_pad"', 'phase != "carry_lift"')
    source = source.replace('    report["selected_u"] = "strong"', f'    report["selected_u"] = {role!r}')
    marker = "def carry(report, adaptive):"
    return f"fixed_side = {ROLES[role]!r}\nstaging_waypoint_m = {STAGING_WAYPOINT_M!r}\n" + (
        source.replace(marker, _ROUTE + marker)
    )
