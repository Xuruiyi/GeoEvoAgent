"""Stage long loaded translations before turning into the receiver."""

from geoevo import eccentric_directional_policy as v1

VERSION = "eccentric-docking-public-v2"
ROLES = v1.ROLES

_TRANSIT = """
    hand = hand_xyz(lifted)
    long_translate = abs(waypoint_x - hand[0]) > .100
    if long_translate:
        high_z += .035
        if jaw_waypoint(report, "carry_docking_transit", (hand[0], hand[1], high_z)) is None:
            return False
        for fraction in (1 / 3, 2 / 3, 1):
            x = hand[0] + fraction * (waypoint_x - hand[0])
            if jaw_waypoint(report, "carry_docking_transit", (x, hand[1], high_z)) is None:
                return False
"""

_ADVANCE = """
    if long_translate:
        for fraction in (1 / 3, 2 / 3):
            x = waypoint_x + fraction * (tx - waypoint_x)
            if jaw_waypoint(report, "carry_docking_transit", (x, ty, high_z)) is None:
                return False
"""


def source_for(role):
    source = v1.source_for(role)
    stage = '    stage = jaw_waypoint(report, "carry_docking_side", (waypoint_x, ty, high_z))'
    advance = '    return jaw_waypoint(report, "carry_above_pad", (tx, ty, high_z)) is not None'
    return (source.replace(stage, _TRANSIT + stage)
            .replace(advance, _ADVANCE + advance)
            .replace('"carry_docking_side", "carry_docking_rebind")',
                     '"carry_docking_side", "carry_docking_rebind", "carry_docking_transit")'))
