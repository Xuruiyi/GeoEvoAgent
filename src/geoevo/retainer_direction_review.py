"""Review the directional requirements against observable source geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geoevo.m3_supplement import read
from geoevo.retainer_directional import FRAME, public_workorder
from geoevo.retainer_directional_policy import DIRECTIONS, MAX_OPEN_M, MIN_OPEN_M, READOUT_MARGIN_M

VERSION = "retainer-observable-direction-v1"
APPROACH_OUTER_M = .102
APPROACH_INNER_M = .018
RIGHT_X_BIAS_M = -.016
TAB_HALF_XY_M = (.017, .018)


def direction_requirements():
    """Bind the actual nominal pickup paths and the public work-order corridors."""
    out = {}
    for goal, side in DIRECTIONS.items():
        order = public_workorder(goal)
        successor = order["successor"]
        out[goal] = {
            "frame": FRAME, "from_vector": successor["direction"]["from_vector"],
            "corridor": successor["corridor"], "opening_required_through": "lift",
            "tab_half_xy_m": list(TAB_HALF_XY_M),
            "nominal_centerline_relative_x_m": 0. if side > 0 else RIGHT_X_BIAS_M,
            "nominal_centerline_signed_y_m": [APPROACH_INNER_M, APPROACH_OUTER_M],
            "geometry_required": "no carrier or payload contact on physical ingress",
        }
    return out


def lane_geometry(row, side):
    """Measure the nominal centerline's signed separation from the visible red tab."""
    if row.get("sampled_step") is None or row["sampled_step"] != row.get("step"):
        return None
    tab, payload = row.get("tab_m"), row.get("payload_m")
    if tab is None or payload is None:
        return None
    dx = tab[0] - payload[0]
    dy = side * (tab[1] - payload[1])
    x_gap = abs(dx - (0. if side > 0 else RIGHT_X_BIAS_M)) - TAB_HALF_XY_M[0]
    y_gap = max(APPROACH_INNER_M - (dy + TAB_HALF_XY_M[1]),
                dy - TAB_HALF_XY_M[1] - APPROACH_OUTER_M)
    return {
        "tab_relative_to_payload_m": [dx, dy],
        "signed_centerline_separation_m": max(x_gap, y_gap),
        "tab_overlaps_side_interval": y_gap <= 0.,
        "sampled_step": row["sampled_step"], "available_step": row["step"],
    }


def _opened(reads, guard):
    values = [row.get("opening_m") for row in reads]
    if (len(reads) != 2 or any(value is None for value in values)
            or any(row.get("sampled_step") is None or row["sampled_step"] != row.get("step") for row in reads)):
        return None
    return MIN_OPEN_M + guard <= min(values) and max(values) <= MAX_OPEN_M - guard


def source_direction(row):
    pair = read(Path(row["pair"]))
    diagnostics = pair["public_policy_diagnostics"]
    hold = diagnostics.get("opening_hold", {})
    candidate = row["planned_u"]
    expected = [f"opening_hold_{candidate}_before_hold", hold.get("observation", f"opening_hold_{candidate}")]
    reads = {item["id"]: item for item in diagnostics["directional_readouts"]}
    window = [reads[item] for item in expected if item in reads]
    opened = _opened(window, diagnostics.get("opening_guard_m", READOUT_MARGIN_M))
    geometry = {}
    for goal, side in DIRECTIONS.items():
        observations = [lane_geometry(item, side) for item in window]
        gaps = [item["signed_centerline_separation_m"] for item in observations if item is not None]
        nominal = None if len(gaps) != 2 else all(value > 0. for value in gaps)
        geometry[goal] = {"observations": observations, "nominal_centerline_clear": nominal,
                          "minimum_centerline_separation_m": min(gaps) if len(gaps) == 2 else None}
    return {"run_id": row["run_id"], "candidate": candidate, "opening_guard_met": opened,
            "hold_ready": hold.get("public_ready"), "directions": geometry}


def _compare(a, b):
    if a is None or b is None:
        return {"state": "unknown", "geometric_choices": {}, "combined_choices": {}}
    choices, combined = {}, {}
    for goal in DIRECTIONS:
        results = [row["directions"][goal]["nominal_centerline_clear"] for row in (a, b)]
        choices[goal] = None if None in results else [row["candidate"] for row, clear in zip((a, b), results) if clear]
        combined[goal] = (None if choices[goal] is None or any(row["hold_ready"] is None for row in (a, b)) else
                          [row["candidate"] for row, clear in zip((a, b), results) if clear and row["hold_ready"]])
    if any(value is None for value in combined.values()):
        state = "unknown"
    elif {tuple(value) for value in combined.values()} == {("A",), ("B",)}:
        state = "opposite_nominal_choices"
    elif len({tuple(value) for value in choices.values()}) > 1:
        state = "directional_geometry_without_crossover"
    elif a["opening_guard_met"] is not None and b["opening_guard_met"] is not None and (
        a["opening_guard_met"] != b["opening_guard_met"]
    ):
        state = "scalar_opening_only"
    else:
        state = "same_nominal_choices"
    return {"state": state, "geometric_choices": choices, "combined_choices": combined}


def source_direction_review(stage):
    """Select no rows by outcome and keep nominal geometry separate from physical success."""
    groups = {}
    for row in stage["rows"]:
        assignment = row["assignment"]
        key = assignment["seed"], assignment["condition"]
        groups.setdefault(key, {})[assignment["u"]] = source_direction(row) if row.get("verified") else None
    cells = []
    for (seed, condition), actions in groups.items():
        cells.append({"layout": seed, "condition": condition, "actions": actions,
                      **_compare(actions.get("A"), actions.get("B"))})
    return {"version": VERSION, "registration_id": stage["registration_id"],
            "requirements": direction_requirements(), "cells": cells,
            "matches_real_successor": False}


def _target_reads(endpoint):
    import numpy as np

    path = Path(endpoint["pair"])
    pair = read(path)
    diagnostics = pair.get("public_policy_diagnostics") or {}
    final = pair["host_evaluation"]["final"]
    waypoints = diagnostics.get("waypoints", ())
    result = {"handoff_reads": [row for row in diagnostics.get("directional_readouts", ())
                               if row["id"].startswith("pickup_handoff")],
              "last_waypoint": waypoints[-1] if waypoints else None,
              "native_payload_grasped_at_terminal": final["payload_grasped"]}
    if frames := pair.get("public_entry_frames"):
        with np.load(path.parent / frames) as archive:
            pixels = {}
            for stage in ("opening_window_end", "after_u"):
                prefix = stage + "_agentview_"
                if prefix + "rgb" in archive:
                    rgb = archive[prefix + "rgb"]
                    depth = archive[prefix + "depth_m"]
                    green = rgb[:, :, 1]
                    mask = (depth > 0) & (green > 1.65 * rgb[:, :, 0]) & (green > 1.65 * rgb[:, :, 2])
                    pixels[stage] = int(mask.sum())
            result["visible_green_pixels"] = pixels
    return result


def target_direction_review(stage):
    """Read the isolated target verdict on executed corridors and complete successors."""
    rows = []
    for endpoint in stage["rows"]:
        assignment = endpoint["assignment"]
        score = endpoint.get("native_score") if endpoint.get("verified") else None
        evidence = endpoint.get("workorder_execution") or {}
        actual_ingress = next((row for row in evidence.get("decisions", ())
                               if row["phase"] == "directional_ingress"), None)
        rows.append({
            "slot": assignment["slot"], "layout": assignment["seed"], "condition": assignment["condition"],
            "goal": assignment["goal"], "candidate": assignment["u"], "state": endpoint["state"],
            "run_id": endpoint.get("run_id"), "receipt": endpoint.get("receipt"),
            "actual_ingress_decision": actual_ingress,
            "native_score": score, "failure_reason": endpoint.get("failure_reason"),
            **({"host_visibility_readback": _target_reads(endpoint)} if score is not None else {}),
        })
    return {"version": VERSION, "registration_id": stage["registration_id"],
            "requirements": direction_requirements(), "rows": rows, "decision": stage.get("decision"),
            "may_supply_source_effects": False}


def main():
    from geoevo.retainer_qualification import DEVELOPMENT, SOURCE, TARGET, read_frozen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--stage", choices=(DEVELOPMENT, SOURCE, TARGET), default=DEVELOPMENT)
    args = parser.parse_args()
    stage = read_frozen(args.archive.resolve(), ["report", args.stage])
    report = target_direction_review(stage) if args.stage == TARGET else source_direction_review(stage)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
