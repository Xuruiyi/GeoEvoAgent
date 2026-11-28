"""Accept measured high clearance on the two loaded transport waypoints."""

from geoevo import eccentric_policy_v2 as v2

VERSION = "eccentric-public-v3"


def source_for(q, u):
    old = "    bounded_cartesian = hand is not None and math.dist(hand, target) <= 0.016"
    corrected = """    distance = math.dist(hand, target) if hand is not None else None
    loaded_high = phase in ("carry_lift", "carry_above_pad")
    usable_loaded_height = (distance is not None and distance <= .025
                            and hand[2] >= target[2] - .018)
    bounded_cartesian = ((distance is not None and distance <= .016)
                         or (loaded_high and usable_loaded_height))"""
    return v2.source_for(q, u).replace(old, corrected)
