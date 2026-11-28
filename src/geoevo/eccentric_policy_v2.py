"""Use the direct carry lift after a successful eccentric-payload regrasp."""

from __future__ import annotations

import math

from geoevo import eccentric_policy as v1

VERSION = "eccentric-public-v2"
INITIAL_QS = v1.INITIAL_QS
INITIAL_US = v1.INITIAL_US
SHARED_FREE_SOURCE = v1.SHARED_FREE_SOURCE


def public_helpers():
    source = v1.public_helpers()
    source = source.replace("for rise in (.014, .030, .053):", "for rise in (() if adjusted else (.014, .030, .053)):")
    return source.replace(
        '            adjusted = True\n        elif adaptive and center',
        '            adjusted = True\n            break\n        elif adaptive and center',
    )


def compile_free(source):
    return "\n".join((public_helpers(), source, v1._MAIN))


def compile_route(q_source, low_source, high_source=None, *, q_name, low_name, high_name=None, threshold=None):
    split = high_source is not None
    if split != (high_name is not None) or split != (threshold is not None):
        raise ValueError("A split requires a high control, name and threshold")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("The response threshold must be finite")
    settings = f"q_name = {q_name!r}\nlow_name = {low_name!r}\nhigh_name = {high_name!r}\nthreshold = {threshold!r}\n"
    controls = low_source + "\nlow_control = u\n"
    if high_source is not None:
        controls += high_source + "\nhigh_control = u\n"
    return compile_free("\n".join((settings, q_source, controls, v1._ROUTER)))


def source_for(q, u):
    if u == "strong" and q == "empty":
        return compile_free(SHARED_FREE_SOURCE)
    if u == "reference" and q == "trial":
        return compile_route(INITIAL_QS[q], INITIAL_US["feedback"], q_name=q, low_name=u)
    return compile_route(INITIAL_QS[q], INITIAL_US[u], q_name=q, low_name=u)
