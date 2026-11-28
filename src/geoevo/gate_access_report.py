"""Recompute gate access evidence from fixed slots and native receipts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations, product
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.decision_window_gate_report import _entry_pair, _host_and_choices
from geoevo.decision_window_gate_task import PROBE_FLOOR_M
from geoevo.gate_access_task import CONDITIONS, GOAL, VERSION, WORKER_MODULE
from geoevo.m3_supplement import planned_requests, raw, read

RED_PUSHES = ("q", "inline", "control_first", "control_redirect", "reference_first", "reference_redirect")


def _window(waypoint):
    """Use tool-reported control steps to separate push and withdrawal."""
    if waypoint is None or waypoint.get("end_s") is None:
        return None
    end = round(20 * waypoint["end_s"])
    return end - waypoint["steps"], end


def _in_window(record, window):
    return window is not None and window[0] < record["step"] <= window[1]


def _stamp(record):
    return record["step"], record["substep"]


def _first_contact(contacts, target, window):
    return next((item for item in contacts
                 if item["other_geom"] == target
                 and item["gripper_surface"] == "fingerpad"
                 and item["normal_force_n"] > 0
                 and _in_window(item, window)), None)


def _native_rows(host, key):
    columns = host[f"{key}_columns"]
    return [dict(zip(columns, row, strict=True)) for row in host[f"{key}s"]]


def _readout_travel(reading):
    pre, clear = reading.get("pre_handle_m"), reading.get("clear_handle_m")
    if pre is not None and clear is not None:
        return clear[0] - pre[0]
    return None


def _stroke(phase, waypoints, native, contacts, readings):
    target = "release_tab" if phase == "release" else "handle_tab"
    slide = "release_handle_m" if phase == "release" else "gate_handle_m"
    push = _window(waypoints.get(f"{phase}_push"))
    withdraw = [_window(waypoints.get(f"{phase}_{suffix}"))
                for suffix in ("unload", "lift", "withdraw", "clear", "rebind")]
    withdrawal_contacts = [
        contact for contact in contacts if contact["other_geom"] == target
        and contact["normal_force_n"] > 0 and any(_in_window(contact, window) for window in withdraw)
    ]
    reading = readings.get(phase, {})
    before = native.get(push[0]) if push is not None else None
    load = native.get(push[1]) if push is not None else None
    clear_at = reading.get("clear_s")
    clear = native.get(round(20 * clear_at)) if clear_at is not None else None
    commanded = {suffix: waypoints[f"{phase}_{suffix}"]
                 for suffix in ("stage", "wrist_turn", "engage", "push", "unload",
                                "lift", "withdraw", "clear", "rebind")
                 if f"{phase}_{suffix}" in waypoints}
    return {
        "phase": phase,
        "commanded_waypoints": commanded,
        "push_control_window": push,
        "withdrawal_control_windows": [window for window in withdraw if window is not None],
        "first_planned_fingerpad_contact": _first_contact(contacts, target, push),
        "first_withdrawal_target_contact": withdrawal_contacts[0] if withdrawal_contacts else None,
        "withdrawal_target_contact_samples": len(withdrawal_contacts),
        "slide_before_m": before.get(slide) if before else None,
        "slide_loaded_m": load.get(slide) if load else None,
        "slide_clear_m": clear.get(slide) if clear else None,
        "chute_before_rad": before.get("chute_rad") if before else None,
        "chute_loaded_rad": load.get("chute_rad") if load else None,
        "chute_clear_rad": clear.get("chute_rad") if clear else None,
        "public": reading,
        "public_clear_delta_m": _readout_travel(reading),
    }


def _recovery(waypoints, samples, contacts, events, final):
    lift = _window(waypoints.get("pick_lift"))
    depart = events.get("support_departure")
    contact = next((item for item in contacts if "workpiece" in item["other_geom"]
                    and item["normal_force_n"] > 0 and depart is not None
                    and _stamp(depart) < _stamp(item)
                    and _in_window(item, lift)), None)
    before = samples.get(lift[0]) if lift is not None else None
    after = samples.get(lift[1]) if lift is not None else None
    height_change = after["workpiece_z_m"] - before["workpiece_z_m"] if before and after else None
    lifted = bool(contact and after and after["robot_payload_contact"] and height_change >= .010)
    delivered = bool(lifted and not final["robot_payload_contact"] and final["target_contact"]
                     and final["stable_ticks"] >= 8 and final["hand_clear"])
    return {
        "lift_control_window": lift, "post_release_contact": contact, "lift_height_change_m": height_change,
        "executed": bool(lift and lift[1] > lift[0] and before and after),
        "physically_lifted": lifted, "delivered_stably_and_cleared": delivered,
    }


def episode_evidence(host, diagnostics):
    initial, final = host["initial"], host["final"]
    contacts = _native_rows(final, "contact_sample")
    samples = {
        row[0]: dict(zip(final["sample_columns"], row, strict=True))
        for row in final["native_samples"]
    }
    samples[0] = initial
    waypoints = {row["phase"]: row for row in diagnostics.get("waypoints", ())}
    readings = {row["phase"]: row for row in diagnostics.get("push_readouts", ())}
    strokes = {phase: _stroke(phase, waypoints, samples, contacts, readings)
               for phase in (*RED_PUSHES, "release")
               if any(name.startswith(f"{phase}_") for name in waypoints) or phase in readings}
    assigned = {
        (item["gripper_surface"], item["gripper_geom"], item["other_geom"])
        for item in contacts if item["normal_force_n"] > 0
    }
    contact_summary = []
    for surface, gripper, other in sorted(assigned):
        points = [item for item in contacts if item["gripper_geom"] == gripper
                  and item["other_geom"] == other and item["normal_force_n"] > 0]
        contact_summary.append({
            "gripper_surface": surface, "gripper_geom": gripper, "other_geom": other,
            "count": len(points), "first": points[0], "last": points[-1],
            "peak_normal_force_n": max(row["normal_force_n"] for row in points),
        })
    result = _host_and_choices(host, diagnostics)
    result.update(
        strokes=strokes,
        load_bearing_contact_summary=contact_summary,
        native_contact_substeps=final["contact_integrator_substeps"],
        native_contact_covers_request=(
            len(samples) == final["step"] + 1
            and final["contact_integrator_substeps"] ==
            final["step"] * final["expected_substeps_per_control"]
            and final["expected_substeps_per_control"] > 0
        ),
        recovery=_recovery(waypoints, samples, contacts, final["native_events"], final),
        final_native={
            key: final[key] for key in (
                "gate_handle_m", "chute_rad", "release_handle_m", "stopper_m",
                "workpiece_x_m", "workpiece_y_m", "workpiece_z_m", "hand_z_m",
                "target_contact", "other_contact", "stable_ticks", "hand_clear",
            )
        },
    )
    return result


def _signed_delta(stroke, direction, endpoint):
    before, after = stroke.get("slide_before_m"), stroke.get(endpoint)
    return direction * (after - before) if before is not None and after is not None else None


def _minimum(value, bound):
    return value is not None and value >= bound


def _entry(row, criteria):
    direction = {"forward_first": 1, "back_first": -1}[row["design"][1]]
    red = row["strokes"].get("inline", {})
    yellow = row["strokes"].get("release", {})
    public = red.get("public_clear_delta_m")
    public_chute = red.get("public", {}).get("clear_chute_y_delta_m")
    contact = red.get("first_planned_fingerpad_contact")
    release = yellow.get("first_planned_fingerpad_contact")
    stop = row["host_events"].get("stopper_cleared")
    depart = row["host_events"].get("support_departure")
    red_read_s = red.get("public", {}).get("clear_s")
    loaded = _signed_delta(red, direction, "slide_loaded_m")
    retained = _signed_delta(red, direction, "slide_clear_m")
    yellow_stroke = _signed_delta(yellow, 1, "slide_loaded_m")
    checks = {
        "planned_red_pad_contact": contact is not None,
        "directed_loaded_red_travel": _minimum(loaded, criteria["red_loaded_m"]),
        "directed_retained_red_travel": _minimum(retained, criteria["red_retained_m"]),
        "public_withdrawn_rebind": _minimum(None if public is None else public * direction,
                                            criteria["public_red_m"]),
        "public_chute_readout": _minimum(None if public_chute is None else abs(public_chute),
                                         criteria.get("public_chute_m", PROBE_FLOOR_M)),
        "planned_yellow_pad_contact": release is not None,
        "yellow_travel_and_ordered_stop_clearance": bool(
            release and stop and _stamp(release) <= _stamp(stop)
            and stop["stopper_m"] <= criteria["stopper_m"]
            and _minimum(yellow_stroke, criteria["release_m"])
        ),
        "ordered_support_departure": bool(stop and depart and _stamp(stop) <= _stamp(depart)),
        "zero_constraints": not row["constraints"],
        "request_within_limits": row["state"] != "limit",
        "public_control_completed": row["termination"] != "program_error",
        "red_rebind_before_yellow_contact": bool(
            red_read_s is not None and release and round(red_read_s * 20) < release["step"]
        ),
    }
    return {
        "direction": direction, "required": criteria, "checks": checks,
        "loaded_signed_delta_m": loaded, "retained_signed_delta_m": retained,
        "public_chute_delta_m": public_chute,
        "loaded_yellow_delta_m": yellow_stroke,
        "red_first_in_withdrawal": bool(red.get("first_withdrawal_target_contact") and not contact),
        "first_failed_check": next((key for key, passed in checks.items() if not passed), None),
        "entry_qualified": all(checks.values()),
    }


def _read_panel(panel):
    spec = read(panel / "registration.json")
    stage = spec["active_stage"]
    assignment = spec["stages"][stage]
    requests = planned_requests(spec, stage, goal=GOAL, version=VERSION)
    if spec["worker_module"] != WORKER_MODULE or read(panel / "schedule.json") != [
        asdict(slot) for slot in requests
    ]:
        raise ValueError("Gate schedule differs from registered worker or slots")
    paths = {item["id"]: item["args"] for item in assignment["paths"]}
    rows, entries = [], []
    for slot in requests:
        case = panel / slot.slot
        path = case / "receipt.json"
        row = {"slot": slot.slot, "seed": slot.seed, "condition": slot.condition,
               "design": paths[slot.u], "receipt": None, "verified": False,
               "state": "partial_without_receipt" if case.exists() else "not_started"}
        rows.append(row)
        if not path.is_file():
            continue
        row["receipt"] = str(path)
        try:
            native = raw(slot, panel)
            receipt = native["receipt"]
            row.update(
                run_id=receipt["run_id"], steps=receipt["steps_executed"],
                tool_calls=receipt["tool_calls"], simulator_s=receipt["simulator_duration_s"],
                wall_s=receipt["wall_s"], raw_status=receipt["status"],
                termination=receipt["termination_reason"], failure_reason=receipt["failure_reason"],
                failed_phase=receipt.get("failed_phase"), constraints=receipt["constraints"],
                actual_q=receipt["actual_q"], actual_u=receipt["actual_u"],
                response_m=receipt["response"],
            )
            if receipt["worker_module"] != WORKER_MODULE:
                raise ValueError("Native receipt names a different worker")
            if not native["verified"]:
                row["state"] = "limit" if receipt["status"] == "wall_timeout" else "unverified_receipt"
                continue
            row.update(episode_evidence(native["host"], native["public_diagnostics"] or {}))
            entered = receipt["q_started"], receipt["u_started"]
            if (row["actual_q"], row["actual_u"]) != tuple(
                name if started else None for name, started in zip(row["design"], entered, strict=True)
            ) or (receipt["task_success"] and not all(entered)):
                raise ValueError("Executed Q/U identity differs from registration")
            if not row["native_samples_cover_request"] or not row["native_contact_covers_request"]:
                raise ValueError("Incomplete native sample or contact coverage")
            if row["physical_violations"]:
                state = "physical_violation"
            elif receipt["constraints"]:
                state = "limit"
            elif receipt["task_success"]:
                state = "complete"
            elif receipt["termination_reason"] == "program_error":
                state = "program_or_control_failure"
            elif row["actual_branch"] is not None:
                state = "physical_failure"
            else:
                state = "undetermined_failure"
            row.update(state=state, verified=True)
            if stage == "development-entry":
                row["entry"] = _entry(row, spec["entry_criteria"])
            frames = panel / receipt["run_dir"] / "episode/public-entry.npz"
            if frames.is_file():
                entries.append({
                    **row, "frames": frames, "entry": native["public_samples"],
                    "initial": native["host"]["initial"],
                })
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(state="unverified_receipt", verified=False, evidence_error=str(error))
    pairs = [_entry_pair(a, b) for a, b in combinations(entries, 2) if a["seed"] == b["seed"]]
    known = [row["run_id"] for row in rows if row.get("run_id")]
    if len(known) != len(set(known)):
        raise ValueError("A native run ID appears in more than one slot")
    return spec, rows, pairs


def _solvability(rows):
    counts = {control: sum(row["state"] == "complete" and row["design"][1] == control
                           for row in rows) for control in ("reference", "strong")}
    if not _full_control_panel(rows):
        return "closed_incomplete_control_panel", counts
    if counts["reference"] != 4:
        return "closed_reference_not_complete", counts
    if counts["strong"] == 4:
        return "closed_common_feedback", counts
    if not any(_target_physical_miss(row) for row in rows if row["design"][1] == "strong"):
        return "closed_no_target_physical_contrast", counts
    return "activate_cross", counts


def _full_control_panel(rows):
    seeds = {row["seed"] for row in rows}
    expected = set(product(seeds, CONDITIONS, ("reference", "strong")))
    observed = {(row["seed"], row["condition"], row["design"][1]) for row in rows}
    return len(seeds) == 2 and len(rows) == 8 and observed == expected


def _target_physical_miss(row):
    events = row["host_events"]
    stroke = row["strokes"].get("release", {})
    departure = events.get("support_departure", {})
    return (
        row["state"] in ("physical_failure", "physical_violation")
        and row["actual_branch"] == "other"
        and stroke.get("first_planned_fingerpad_contact") is not None
        and departure.get("chute_rad", 0) < 0
        and all(event in events for event in ("stopper_cleared", "support_departure", "guided", "passed_fork"))
        and (row["recovery"]["physically_lifted"]
             or "payload_outside_fixture" in row["physical_violations"])
    )


def _reference_executed(row, direction):
    choice = row["actual_choice"]
    if choice is None or choice["direction"] != direction or row["actual_branch"] != "target":
        return False
    release = row["host_events"].get("release_contact")
    reading = _q1_reading(row)
    if release is None or reading is None or not row["readout_precedes_support_departure"]:
        return False
    if not reading["at_s"] <= choice["at_s"] < release["native_s"]:
        return False
    return any(
        action["next_action"] == "set_chute" and action["at_s"] == choice["at_s"]
        and action["actual_end_s"] < release["native_s"]
        and action["native_handle_m"] is not None and action["native_handle_m"] * direction > 0
        and action["native_handle_delta_m"] is not None and action["native_handle_delta_m"] * direction > 0
        and row["strokes"].get(action["actual_tool_phase"].removesuffix("_push"), {}).get(
            "first_planned_fingerpad_contact"
        ) is not None
        for action in row["choices_with_next_action"]
    )


def _q1_reading(row):
    if row["design"][0] != "probe_forward":
        return None
    stroke = row["strokes"].get("q", {})
    reading = row["first_public_read"]
    public = stroke.get("public", {})
    if (
        stroke.get("first_planned_fingerpad_contact") is not None
        and _minimum(_signed_delta(stroke, 1, "slide_loaded_m"), .010)
        and _minimum(_signed_delta(stroke, 1, "slide_clear_m"), .006)
        and reading is not None and reading["phase"] == "q_observed"
        and reading["at_s"] == public.get("clear_s")
        and reading["reading_m"] == public.get("clear_chute_y_delta_m") == row["response_m"]
    ):
        return reading
    return None


def _development_calibration(first, repeat, floor):
    q1 = [row for row in first + repeat if row["design"][0] == "probe_forward"]
    if len(first) != 12 or len(repeat) != 4 or len(q1) != 8 or any(_q1_reading(row) is None for row in q1):
        return "closed_insufficient_information", {}
    groups = {condition: [row["response_m"] for row in q1 if row["condition"] == condition]
              for condition in CONDITIONS}
    if any(len(values) != 4 for values in groups.values()):
        return "closed_insufficient_information", {}
    low, high = max(groups["reversed"]), min(groups["linked"])
    threshold = (low + high) / 2
    contrast = [
        {"with_q1": row["slot"], "without_q": empty["slot"]}
        for row in q1 if row in first and row["state"] == "complete"
        and _reference_executed(row, 1 if row["condition"] == "linked" else -1)
        for empty in first if empty["design"] == ["empty", row["design"][1]]
        and (empty["seed"], empty["condition"]) == (row["seed"], row["condition"])
        and _target_physical_miss(empty)
    ]
    details = {
        "q": "probe_forward", "coordinate": "withdrawn agentview magenta-tip Y displacement, Panda base",
        "threshold_m": threshold, "development_values_m": groups, "resolution_floor_m": floor,
        "directions": {"above": 1, "below": -1}, "physical_contrasts": contrast,
        "valid_domain": {
            "versions": [VERSION], "trials": ["probe_forward"], "layouts": sorted({row["seed"] for row in q1}),
            "release_state": "before release and after rebind",
        },
    }
    if min(high - threshold, threshold - low) < floor or not contrast:
        return "closed_insufficient_information", details
    return "activate_independent", details


def _independent(rows, threshold, floor):
    if not _full_control_panel(rows):
        return "closed_incomplete_control_panel", {}
    references = [row for row in rows if row["design"][1] == "reference"]
    strong = [row for row in rows if row["design"][1] == "strong"]
    if len(references) != 4 or any(row["state"] != "complete" for row in references):
        return "closed_reference_not_repeated", {}
    if len(strong) == 4 and all(row["state"] == "complete" for row in strong):
        return "closed_common_feedback", {}
    groups = {condition: [row["response_m"] for row in references if row["condition"] == condition]
              for condition in CONDITIONS}
    if any(len(values) != 2 or None in values for values in groups.values()):
        return "closed_insufficient_information", {}
    variation = max(max(values) - min(values) for values in groups.values())
    margins = {"linked": min(groups["linked"]) - threshold,
               "reversed": threshold - max(groups["reversed"])}
    required = max(floor, variation)
    metrics = {"response_m": groups, "same_condition_max_variation_m": variation,
               "threshold_m": threshold, "margins_m": margins, "required_margin_m": required}
    if min(margins.values()) < required or not all(
        _reference_executed(row, 1 if row["condition"] == "linked" else -1) for row in references
    ):
        return "closed_insufficient_information", metrics
    same_condition_gap = [
        condition for condition in CONDITIONS
        if len({row["seed"] for row in strong if row["condition"] == condition and _target_physical_miss(row)}) == 2
    ]
    metrics["same_condition_gap"] = same_condition_gap
    return ("qualified" if same_condition_gap else "closed_no_qualified_physical_gap"), metrics


def report(panel):
    spec, rows, pairs = _read_panel(panel)
    stage = spec["active_stage"]
    matched = bool(pairs) and len(pairs) == sum(a["seed"] == b["seed"] for a, b in combinations(rows, 2)) and all(
        pair["matched"] for pair in pairs
    )
    counts = {state: sum(row["state"] == state for row in rows) for state in sorted({row["state"] for row in rows})}
    verified = sum(row["verified"] for row in rows)
    details = {}
    if verified != len(rows):
        disposition = "unresolved_or_not_started"
    elif not matched:
        disposition = "closed_entry_match_unverified"
    elif stage == "development-entry":
        passes = [row for row in rows if row["entry"]["entry_qualified"]]
        covered = sorted({(row["seed"], row["condition"]) for row in passes})
        directions = sorted({row["entry"]["direction"] for row in passes})
        details.update(entry_passes=len(passes), covered_layout_linkages=covered, covered_directions=directions)
        seeds = {row["seed"] for row in rows}
        cells = {(row["seed"], row["condition"], tuple(row["design"])) for row in rows}
        controls = [("empty", "forward_first"), ("empty", "back_first")]
        disposition = "closed_entry_insufficient"
        if spec.get("diagnostic_wave") in (1, 2):
            control = controls[spec["diagnostic_wave"] - 1]
            if len(seeds) == 1 and len(passes) == len(rows) == 2 and cells == set(product(seeds, CONDITIONS, [control])):
                disposition = "timing_wave_qualified"
        elif (len(seeds) == 2 and len(rows) == 8 and cells == set(product(seeds, CONDITIONS, controls))
              and len(covered) == 4 and directions == [-1, 1]):
            disposition = "activate_solvability"
    elif stage == "development-solvability":
        disposition, details["complete_by_control"] = _solvability(rows)
    elif stage == "development-cross":
        disposition = "activate_cross_repetition"
    elif stage == "development-cross-repetition":
        first_report = report(panel.parent / "development-cross")
        if first_report["disposition"] != "activate_cross_repetition":
            disposition = "closed_insufficient_information"
        else:
            disposition, details = _development_calibration(
                first_report["slots"], rows, spec.get("response_resolution_floor_m", PROBE_FLOOR_M)
            )
    elif stage == "confirmation-independent":
        reference = next(path for path in spec["stages"][stage]["paths"] if path["args"][1] == "reference")
        disposition, details = _independent(rows, reference["kwargs"]["threshold"],
                                            spec.get("response_resolution_floor_m", PROBE_FLOOR_M))
    else:
        disposition = "development_evidence"
    return {
        "id": spec["id"], "version": VERSION, "stage": stage, "denominator": len(rows),
        "receipt_slots": sum(row["receipt"] is not None for row in rows),
        "verified": verified, "complete": counts.get("complete", 0), "states": counts,
        "all_registered_entries_matched": matched,
        "cost": {key: sum(row.get(key) or 0 for row in rows)
                 for key in ("steps", "tool_calls", "simulator_s", "wall_s")},
        "disposition": disposition, "passed_task_gate": disposition == "qualified",
        "slots": rows, "entry_pairs": pairs, **details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    result = report(args.panel)
    atomic_json(args.report_file or args.panel / "task-quality.json", result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("slots", "entry_pairs")}, indent=2))


if __name__ == "__main__":
    main()
