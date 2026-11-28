"""Give ordinary feedback the same successful first shallow lift."""

from geoevo import eccentric_policy_v3 as v3

VERSION = "eccentric-public-v4"


def source_for(q, u):
    source = v3.source_for(q, u)
    source = source.replace("for rise in (() if adjusted else (.014, .030, .053)):",
                            "for rise in (() if adjusted else (trial_rise_m, .030, .053)):")
    return source.replace(
        'sample = jaw_waypoint(report, "normal_lift", (x, y, z + rise), max_steps=38)',
        'sample = jaw_waypoint(report, "normal_lift", (x, y, z + rise),\n'
        '                              max_steps=30 if rise == trial_rise_m else 38)',
    )
