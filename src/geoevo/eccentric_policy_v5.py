"""Use the measured clearance margin at the receiving-pad high waypoint."""

from geoevo import eccentric_policy_v4 as v4

VERSION = "eccentric-public-v5"


def source_for(q, u):
    return v4.source_for(q, u).replace(
        "and hand[2] >= target[2] - .018)",
        'and hand[2] >= target[2] - (.020 if phase == "carry_above_pad" else .018))',
    )
