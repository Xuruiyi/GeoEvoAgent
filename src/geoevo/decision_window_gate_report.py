"""Settle the registered diversion-gate panels from original native receipts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo.decision_window_gate_task import CONDITIONS, GOAL, PROBE_FLOOR_M
from geoevo.m3_supplement import planned_requests, raw, read


def _public_match(paths, phase):
    with np.load(paths[0]) as first, np.load(paths[1]) as second:
        rgb = f"{phase}_rgb"
        depth = f"{phase}_depth_m"
        if any(key not in data for key in (rgb, depth) for data in (first, second)):
            return None
        different = int(np.count_nonzero(np.any(first[rgb] != second[rgb], axis=2)))
        max_depth = float(np.max(np.abs(first[depth] - second[depth])))
    return {"rgb_different_pixels": different, "max_depth_difference_m": max_depth,
            "identical": different == 0 and max_depth == 0.0}


def _entry_pair(first, second):
    public = {phase: _public_match((first["frames"], second["frames"]), phase)
              for phase in ("reset", "before_q")}
    observed = first["entry"].get("before_q")
    paired = second["entry"].get("before_q")
    robot_equal = (
        observed is not None and paired is not None
        and np.allclose(observed["joint_positions_rad"], paired["joint_positions_rad"], atol=1e-9, rtol=0)
        and np.allclose(observed["end_effector_m"], paired["end_effector_m"], atol=1e-9, rtol=0)
    )
    native_equal = all(
        first["initial"].get(key) is not None and first["initial"][key] == second["initial"].get(key)
        for key in ("fixture_offset_m", "workpiece_x_m", "workpiece_y_m", "workpiece_z_m",
                    "gate_handle_m", "chute_rad", "release_handle_m", "stopper_m")
    )
    return {
        "first": first["slot"], "second": second["slot"], "seed": first["seed"],
        "different_hidden_condition": first["condition"] != second["condition"],
        "public": public, "same_robot_entry": bool(robot_equal), "same_native_entry": native_equal,
        "matched": bool(
            robot_equal and native_equal and all(value and value["identical"] for value in public.values())
        ),
    }


def _host_and_choices(terminal, diagnostics):
    host = terminal["final"]
    events = host["native_events"]
    steps = host["native_samples"]
    columns = host["sample_columns"]
    decisions = diagnostics.get("decisions") or []
    waypoints = diagnostics.get("waypoints") or []
    phase_times = diagnostics.get("phase_s") or {}
    selection = [
        row for row in decisions if row["next_action"] in
        ("set_chute", "redirect_before_release", "release", "recover_workpiece")
    ]
    reads = [row for row in decisions if row.get("reading_m") is not None]
    action_phases = {
        "set_chute": ("control_first_push", "reference_first_push"),
        "redirect_before_release": ("control_redirect_push", "reference_redirect_push"),
        "release": ("release_push",),
        "recover_workpiece": ("pick_lift",),
    }
    def native_at(time):
        if time is None:
            return {}
        native_step = round(time * 20)
        if 0 < native_step <= len(steps):
            return dict(zip(columns, steps[native_step - 1], strict=True))
        return {}

    timeline = []
    for index, row in enumerate(selection):
        deadline = selection[index + 1]["at_s"] if index + 1 < len(selection) else float("inf")
        following = next((motion for motion in waypoints
                          if motion["phase"] in action_phases[row["next_action"]]
                          and motion.get("end_s") is not None
                          and row["at_s"] < motion["end_s"] <= deadline), None)
        if following is None:
            continue
        native = native_at(following["end_s"])
        initial = native_at(row["at_s"])
        start_handle, end_handle = initial.get("gate_handle_m"), native.get("gate_handle_m")
        handle_delta = end_handle - start_handle if None not in (start_handle, end_handle) else None
        timeline.append({
            **row, "actual_tool_phase": following["phase"], "wrist_target_m": following["target_m"],
            "actual_end_s": following["end_s"], "native_handle_m": native.get("gate_handle_m"),
            "native_chute_rad": native.get("chute_rad"),
            "native_handle_delta_m": handle_delta,
        })
    support_loss = events.get("support_departure", {}).get("native_s")
    cutoff = events.get("chute_exit", {}).get("native_s")
    route = events.get("passed_fork", {}).get("branch")
    first_read = min(reads, key=lambda item: item["at_s"]) if reads else None
    first_decision = next((row for row in selection if row["next_action"] == "set_chute"), None)
    push_readouts = []
    for reading in diagnostics.get("push_readouts") or []:
        load = native_at(reading["load_s"])
        clear = native_at(reading["clear_s"])
        slide = "release_handle_m" if reading["phase"] == "release" else "gate_handle_m"
        push_readouts.append({
            **reading, "actual_slide_at_load_m": load.get(slide),
            "actual_slide_after_withdrawal_m": clear.get(slide),
            "actual_chute_at_load_rad": load.get("chute_rad"),
            "actual_chute_after_withdrawal_rad": clear.get("chute_rad"),
        })
    return {
        "first_public_read": first_read, "actual_choice": first_decision,
        "host_events": events, "choices_with_next_action": timeline,
        "observed_pushes": push_readouts,
        "last_observed_supported_setting_s": phase_times.get("before_release"),
        "native_support_departure_s": support_loss,
        "native_gate_control_cutoff_s": cutoff,
        "last_compliant_redirect_s": None,
        "readout_precedes_support_departure": bool(
            first_read is not None and support_loss is not None and first_read["at_s"] < support_loss
        ),
        "actual_branch": route, "final_receiver_stable": host["stable_ticks"] >= 8,
        "final_hand_clear": host["hand_clear"],
        # pick_lift is reached only after a real descent and gripper close.
        "recovery_attempted": any(row["next_action"] == "recover_workpiece" for row in timeline),
        "recovery_contact": "recovery_contact" in events,
        "physical_violations": host["physical_violations"],
        "native_samples_cover_request": len(steps) == host["step"],
    }


def _read_panel(panel):
    spec = read(panel / "registration.json")
    stage = spec["active_stage"]
    schedule = read(panel / "schedule.json")
    worker = import_module(spec["worker_module"])
    requests = planned_requests(spec, stage, goal=GOAL, version=worker.VERSION)
    if schedule != [asdict(slot) for slot in requests]:
        raise ValueError("Gate schedule differs from registered slots")
    paths = {row["id"]: row["args"] for row in spec["stages"][stage]["paths"]}
    rows = []
    entries = []
    for slot in requests:
        case = panel / slot.slot
        receipt_path = case / "receipt.json"
        row = {
            "slot": slot.slot, "seed": slot.seed, "condition": slot.condition,
            "design": paths[slot.u], "receipt": None,
            "state": "partial_without_receipt" if case.exists() else "not_started",
        }
        rows.append(row)
        if not receipt_path.is_file():
            continue
        row["receipt"] = str(receipt_path)
        try:
            native = raw(slot, panel)
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(state="unverified_receipt", evidence_error=str(error))
            continue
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
        if not native["verified"]:
            row["state"] = "limit" if receipt["status"] == "wall_timeout" else "unverified_receipt"
            continue
        pair = _host_and_choices(native["host"], native["public_diagnostics"] or {})
        row.update(**pair, complete=receipt["task_success"])
        expected_q, expected_u = row["design"]
        entered = (receipt["q_started"], receipt["u_started"])
        expected_actual = (expected_q if entered[0] else None, expected_u if entered[1] else None)
        if (row["actual_q"], row["actual_u"]) != expected_actual or (
            receipt["task_success"] and not all(entered)
        ):
            row.update(state="unverified_receipt", evidence_error="The executed Q/U identity differs from registration")
            continue
        if not row["native_samples_cover_request"]:
            row.update(state="unverified_receipt", evidence_error="Incomplete native sample coverage")
            continue
        if row["physical_violations"]:
            state = "physical_violation"
        elif receipt["constraints"]:
            state = "limit"
        elif row["complete"]:
            state = "complete"
        elif receipt["termination_reason"] == "program_error":
            state = "program_or_control_failure"
        elif row["actual_branch"] is not None:
            state = "physical_failure"
        else:
            state = "undetermined_failure"
        row.update(state=state, verified=True)
        frames = panel / receipt["run_dir"] / "episode/public-entry.npz"
        if frames.is_file():
            entries.append({
                **row, "frames": frames, "entry": native["public_samples"],
                "initial": native["host"]["initial"],
            })
    paired_entries = [
        _entry_pair(left, right) for left, right in combinations(entries, 2)
        if left["seed"] == right["seed"]
    ]
    known_ids = [row.get("run_id") for row in rows if row.get("run_id")]
    if len(set(known_ids)) != len(known_ids):
        raise ValueError("Duplicate run ID in the physical panel")
    return spec, rows, paired_entries


def _screen_state(rows):
    covered = [
        candidate for candidate in ("forward_first", "back_first")
        if sum(row["state"] == "complete" for row in rows if row["design"][1] == candidate) == 4
    ]
    if covered:
        return "closed_common_feedback", covered
    has_contrast = any(
        left["state"] == "complete" and right["state"] in ("physical_failure", "physical_violation")
        and left["seed"] == right["seed"] and left["condition"] == right["condition"]
        and left["readout_precedes_support_departure"] and left["actual_branch"] == "target"
        for left in rows for right in rows
    )
    if has_contrast:
        return "activate_cross", []
    return "closed_no_qualified_physical_gap", []


def _cross_has_gap(rows):
    return any(
        fit["design"][0] == "probe_forward" and fit["state"] == "complete"
        and empty["design"] == ["empty", fit["design"][1]]
        and (fit["seed"], fit["condition"]) == (empty["seed"], empty["condition"])
        and empty["state"] in ("physical_violation", "physical_failure")
        and fit["readout_precedes_support_departure"]
        for fit in rows for empty in rows
    )


def _calibration(rows):
    q1 = [row for row in rows if row["design"][0] == "probe_forward"
          and row["state"] == "complete" and row.get("response_m") is not None
          and row["readout_precedes_support_departure"]]
    values = {group: [row["response_m"] for row in q1 if row["condition"] == group]
              for group in CONDITIONS}
    layouts = {group: {row["seed"] for row in q1 if row["condition"] == group} for group in CONDITIONS}
    if any(len(layouts[group]) != 2 for group in CONDITIONS):
        return None
    low, high = max(values["reversed"]), min(values["linked"])
    threshold = (low + high) / 2
    if high - threshold < PROBE_FLOOR_M or threshold - low < PROBE_FLOOR_M:
        return None
    return {"threshold_m": threshold, "development_values_m": values,
            "response_resolution_floor_m": PROBE_FLOOR_M}


def _confirm(rows, threshold):
    reference = [row for row in rows if row["design"][1] == "reference"]
    strong = [row for row in rows if row["design"][1] == "strong"]
    grouped = {group: [row.get("response_m") for row in reference if row["condition"] == group]
               for group in CONDITIONS}
    if len(reference) != 4 or any(row["state"] != "complete" for row in reference):
        return "closed_reference_not_repeated", {}
    if len(strong) == 4 and all(row["state"] == "complete" for row in strong):
        return "closed_common_feedback", {"covered_controls": ["strong"]}
    if any(len(values) != 2 or None in values for values in grouped.values()):
        return "closed_insufficient_information", {}
    resolution = max(PROBE_FLOOR_M, *(max(values) - min(values) for values in grouped.values()))
    margins = {"linked": min(grouped["linked"]) - threshold,
               "reversed": threshold - max(grouped["reversed"])}
    metrics = {"response_resolution_m": resolution, "response_margins_m": margins,
               "independent_response_m": grouped, "frozen_threshold_m": threshold}
    expected = {"linked": 1, "reversed": -1}
    if min(margins.values()) < resolution or any(
        not row["readout_precedes_support_departure"]
        or row["actual_choice"] is None
        or row["actual_choice"]["direction"] != expected[row["condition"]]
        or not any(action["next_action"] == "set_chute"
                   and action["at_s"] == row["actual_choice"]["at_s"]
                   and action["actual_end_s"] < row["native_support_departure_s"]
                   and action["native_handle_m"] is not None
                   and action["native_handle_m"] * expected[row["condition"]] > 0
                   and action["native_handle_delta_m"] is not None
                   and action["native_handle_delta_m"] * expected[row["condition"]] > 0
                   for action in row["choices_with_next_action"])
        for row in reference
    ):
        return "closed_insufficient_information", metrics
    same_group_gap = [
        group for group in CONDITIONS
        if len([row for row in strong if row["condition"] == group
                and row["state"] in ("physical_failure", "physical_violation")
                and row.get("actual_branch") == "other"
                and (row.get("recovery_attempted") or row.get("last_compliant_redirect_s") is not None)]) == 2
    ]
    metrics["same_condition_attributable_gap"] = same_group_gap
    return ("qualified" if same_group_gap else "closed_no_qualified_physical_gap"), metrics


def report(panel: Path) -> dict:
    spec, rows, pairs = _read_panel(panel)
    stage = spec["active_stage"]
    verified = sum(row.get("verified") is True for row in rows)
    complete = sum(row["state"] == "complete" for row in rows)
    observed = [row for row in rows if row["receipt"] is not None]
    expected_pairs = [(a, b) for a, b in combinations(rows, 2) if a["seed"] == b["seed"]]
    matched_entries = bool(pairs) and len(pairs) == len(expected_pairs) and all(p["matched"] for p in pairs)
    expected_cross = sum(a["condition"] != b["condition"] for a, b in expected_pairs)
    states = {state: sum(row["state"] == state for row in rows)
              for state in sorted({row["state"] for row in rows})}
    details = {}
    if verified != len(rows):
        disposition = "unresolved_or_not_started"
    elif not matched_entries:
        disposition = "closed_entry_match_unverified"
    elif stage == "development-screen":
        disposition, covered = _screen_state(rows)
        details["covered_controls"] = covered
    elif stage == "development-cross":
        disposition = (
            "activate_cross_repetition" if _cross_has_gap(rows) else "closed_no_qualified_physical_gap"
        )
    elif stage == "development-cross-repetition":
        _, first, _ = _read_panel(panel.parent / "development-cross")
        calibrated = _calibration(first + rows) if _cross_has_gap(first) else None
        disposition = "activate_independent" if calibrated else "closed_insufficient_information"
        if calibrated:
            details.update(calibrated)
    elif stage == "confirmation-independent":
        registration = spec["stages"][stage]
        threshold = next(path["kwargs"]["threshold"] for path in registration["paths"]
                         if path["id"] == "reference")
        disposition, details = _confirm(rows, threshold)
    elif stage == "development-diagnostic":
        disposition = "closed_common_feedback" if complete == len(rows) else "closed_diagnostic_insufficient"
        if disposition == "closed_common_feedback":
            details["covered_controls"] = ["forward_first"]
    else:
        disposition = "diagnostic_report"
    return {
        "id": spec["id"], "version": import_module(spec["worker_module"]).VERSION, "stage": stage,
        "registration": str(panel / "registration.json"), "schedule": str(panel / "schedule.json"),
        "denominator": len(rows), "receipt_slots": len(observed),
        "verified": verified, "complete": complete, "states": states,
        "inflight_or_unknown": [row["slot"] for row in rows
                                if row["state"] in ("partial_without_receipt", "unverified_receipt")],
        "source_summary_matches": verified == len(rows),
        "initial_condition_images_identical": expected_cross > 0 and sum(
            p["different_hidden_condition"] and p["matched"] for p in pairs
        ) == expected_cross,
        "cost": {
            key: sum(row.get(field) or 0 for row in rows)
            for key, field in (("steps", "steps"), ("tool_calls", "tool_calls"),
                               ("simulator_s", "simulator_s"), ("wall_s", "wall_s"))
        },
        "disposition": disposition, "passed_task_gate": disposition == "qualified",
        **details, "entry_pairs": pairs, "slots": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report-file", type=Path, help="Write the recomputation to a separate file")
    args = parser.parse_args()
    result = report(args.panel)
    atomic_json(args.report_file or args.panel / "task-quality.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("slots", "entry_pairs")}, indent=2))


if __name__ == "__main__":
    main()
