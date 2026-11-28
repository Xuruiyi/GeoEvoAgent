"""Recompute retainer development evidence from the registered native receipts."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo.m3_lock_reach_report import _steps
from geoevo.m3_supplement import read
from geoevo.m3_supplement_report import _stage_evidence
from geoevo.retainer_task import (
    CLEAR_HAND_Z,
    CONSTRAINTS,
    MAX_TRAVEL,
    OPEN_TRAVEL,
    PAYLOAD_LIFT_Z,
    SAMPLE_COLUMNS,
    VERSION,
)

REPORT_VERSION = "retainer-task-quality-v2"
MIN_READOUT_RESOLUTION_M = 0.006


def _matched_entry(directory, first, second):
    if not first or not second or not first["verified"] or not second["verified"]:
        return False
    keys = ("reset_rgb", "reset_depth_m", "before_q_rgb", "before_q_depth_m")
    with (
        np.load(directory / first["raw_run"] / "episode/public-entry.npz") as left,
        np.load(directory / second["raw_run"] / "episode/public-entry.npz") as right,
    ):
        return all(key in left and key in right and np.array_equal(left[key], right[key]) for key in keys)


def _case(directory, item, fixture):
    row = item["receipt"]
    case = {
        "slot": row["slot"], "seed": row["seed"], "condition": row["condition"], "q": row["q"],
        "u": row["u"], "status": row["status"], "verified": False, "clean": False,
        "physical_constraints": [name for name in row["constraints"] if name in CONSTRAINTS],
        "other_constraints": [name for name in row["constraints"] if name not in CONSTRAINTS],
        "failure": row["failure_reason"], "raw_receipt": f"{row['slot']}/receipt.json",
        "raw_run": row.get("run_dir"), "steps": row.get("steps_executed"),
        "calls": row.get("tool_calls"), "simulator_s": row.get("simulator_duration_s"),
    }
    if not item["verified"]:
        return {**case, "failure_class": "facility_or_unresolved"}
    run = directory / row["run_dir"]
    score = item["host"]["final"]
    native = _steps(run)
    samples = score["contact_samples"]
    indexes = list(range(1, row["steps_executed"] + 1))
    opened = next((s[0] for s in samples if s[3] and s[1] >= OPEN_TRAVEL), None)
    tick_count = 0
    unloaded = None
    for sample in samples:
        if opened is not None and sample[0] > opened:
            tick_count = 0 if sample[4] else tick_count + 1
            if tick_count >= 3:
                unloaded = sample[0]
                break
    lifted = next(
        (s[0] for s in samples if unloaded is not None and s[0] >= unloaded and s[9] and s[7] >= PAYLOAD_LIFT_Z),
        None,
    )
    verified = (
        list(score["contact_sample_columns"]) == list(SAMPLE_COLUMNS)
        and sorted(native) == [sample[0] for sample in samples] == indexes
        and item["host"]["initial"]["carrier_travel_m"] == 0.0
        and score["carrier_condition"] == row["condition"]
        and (not fixture or score.get("native_carrier_passive") == fixture[row["condition"]])
        and (opened, unloaded, lifted) == (score["open_step"], score["unload_step"], score["lift_step"])
        and (score["carrier_peak_travel_m"] > MAX_TRAVEL) == ("carrier_overtravel" in case["physical_constraints"])
        and set(score["physical_violations"]) == set(case["physical_constraints"])
        and (score["placed_ticks"] >= 4 and score["hand_clear"] and not case["physical_constraints"])
        == item["host"]["endpoint_success"]
    )
    diagnostics = item["public_diagnostics"] or {}
    push = next((p for p in diagnostics.get("pushes", []) if p["phase"] == "q"), None)
    opening = next((p for p in diagnostics.get("pushes", []) if p["phase"] == "u_open"), None)
    waypoints = {event["phase"]: event for event in diagnostics.get("waypoints", [])}
    probe = None
    if push is not None and row["q_response_valid"]:
        begin_s = item["public_samples"]["before_q"]["timestamp_s"]
        after_s = item["public_samples"]["after_q"]["timestamp_s"]
        begin, loaded, after = (round(stamp * 20) for stamp in (begin_s, push["load_s"], after_s))
        visible = push["offload_tab_m"]
        origin = item["public_samples"]["before_q"]["slider_visible_median_m"]
        public_after = item["public_samples"]["after_q"]["slider_visible_median_m"]
        if (
            begin < loaded < after <= len(samples)
            and push["offload_s"] == after_s
            and waypoints["q_push"]["end_s"] == push["load_s"]
            and waypoints["q_clear"]["end_s"] == after_s
            and any(s[3] for s in samples[begin:loaded])
            and not any(s[4] for s in samples[after - 3:after])
            and visible is not None and origin is not None and public_after is not None
            and type(row["response"]) in (int, float) and math.isfinite(row["response"])
            and abs((public_after[0] - origin[0]) - row["response"]) <= 0.006
        ):
            state = samples[after - 1]
            probe = {
                "stroke_command_m": push["stroke_command_m"], "steps": [begin + 1, loaded, after],
                "public_response_m": row["response"], "public_tab_m": visible,
                "public_cube_m": push["offload_cube_m"], "actual_carrier_under_load_m": samples[loaded - 1][1],
                "actual_carrier_after_unload_m": state[1], "actual_cube_after_unload_m": state[5:8],
                "actual_cube_on_support": state[8],
                "action_trace": f"{row['run_dir']}/episode/steps.jsonl",
            }
    pick = waypoints.get("pick_descend")
    miss_x = None
    if pick and pick["end_s"] is not None:
        step = round(pick["end_s"] * 20)
        if 1 <= step <= len(samples):
            actual_hand = native[step]["robot_state"]["end_effector_poses"]["primary"]["position"]["$array_inline"]
            # Robosuite's Panda table base is -0.16 minus half the 0.8 m table width.
            miss_x = abs(actual_hand[0] - 0.56 - samples[step - 1][5])
    clean = verified and row["task_success"] and not row["constraints"]
    attributable = verified and bool(
        case["physical_constraints"] or (
            opened and unloaded and not lifted and miss_x is not None and miss_x >= 0.030
            and row["program_ok"]
        )
    )
    if clean:
        failure_class = None
    elif not verified:
        failure_class = "facility_or_unresolved"
    elif attributable:
        failure_class = "physical"
    elif not row["program_ok"]:
        failure_class = "program"
    else:
        failure_class = "physical_cause_unresolved"
    return {
        **case, "verified": bool(verified), "clean": bool(clean), "failure_class": failure_class,
        "actual_q": row.get("actual_q"), "actual_u": row.get("actual_u"),
        "attributable_physical_failure": attributable, "trial": probe,
        "carrier_peak_m": score["carrier_peak_travel_m"], "carrier_final_m": score["carrier_travel_m"],
        "payload_final_world_m": score["payload_world_m"], "open_step": opened, "unload_step": unloaded,
        "lift_step": lifted, "place_step": score["place_step"], "hand_clear": score["hand_clear"],
        "place_pad_error_m": score["payload_pad_error_m"], "pickup_miss_x_m": miss_x,
        "final_clearance_m": score["hand_world_z_m"] - CLEAR_HAND_Z,
        "public_pickup_target_m": diagnostics.get("pickup_target_m"),
        "full_open_offload": {
            "timestamp_s": opening["offload_s"], "public_tab_m": opening["offload_tab_m"],
            "public_cube_m": opening["offload_cube_m"],
        } if opening else None,
        "raw_endpoint": f"{row['run_dir']}/pair.json",
    }


def _frozen_threshold(directory: Path, criteria: dict) -> tuple[float | None, str | None]:
    registered = None
    if "public_threshold_m" in criteria:
        registered = criteria["public_threshold_m"]
        if type(registered) not in (int, float) or not math.isfinite(registered):
            raise ValueError("The registered public threshold must be a finite number in meters")

    path = directory / "frozen-source/reference.py"
    cutoff = _archived_indexed_cutoff(path)
    if registered is not None:
        if cutoff is not None and registered != cutoff:
            raise ValueError("Registered threshold differs from the frozen indexed control")
        return registered, "registration.json#criteria.public_threshold_m"
    if cutoff is not None:
        return cutoff, "frozen-source/reference.py#indexed_successor"
    return None, None


def _archived_indexed_cutoff(path: Path) -> float | None:
    # Legacy v4 archived the indexed cutoff in the shared compiled helpers.
    if not path.is_file():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name != "indexed_successor":
            continue
        comparisons = (
            node for node in ast.walk(function)
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
            and node.left.id == "response" and len(node.ops) == 1 and isinstance(node.ops[0], ast.GtE)
        )
        for comparison in comparisons:
            cutoff = comparison.comparators[0]
            if isinstance(cutoff, ast.Constant) and type(cutoff.value) in (int, float):
                if math.isfinite(cutoff.value):
                    return cutoff.value
    return None


def _threshold_evidence(independent: list[dict], threshold: float | None, source: str | None) -> dict:
    resolution = ranges = margins = None
    if len({entry["seed"] for entry in independent}) >= 2:
        retained = [entry["retained_public_m"] for entry in independent]
        returning = [entry["returning_public_m"] for entry in independent]
        ranges = {
            "retained": max(retained) - min(retained),
            "returning": max(returning) - min(returning),
        }
        resolution = max(MIN_READOUT_RESOLUTION_M, *ranges.values())
        if threshold is not None:
            margins = {"retained": min(retained) - threshold, "returning": threshold - max(returning)}
    return {
        "response_resolution_m": resolution,
        "response_within_condition_range_m": ranges,
        "public_threshold_m": threshold,
        "public_threshold_source": source,
        "public_threshold_margin_m": margins,
        "public_threshold_margin_passed": margins is not None and min(margins.values()) >= resolution,
    }


def report(directory: Path) -> dict:
    directory = directory.resolve()
    config = read(directory / "registration.json")
    stage = config["active_stage"]
    panel = config["stages"][stage]
    slots, source_matches = _stage_evidence(directory, config)
    cases = [_case(directory, item, config.get("native_passive_settings")) for item in slots]
    groups = defaultdict(dict)
    for case in cases:
        groups[case["seed"], case["u"]][case["condition"]] = case
    contrasts = []
    for (seed, policy), members in groups.items():
        if set(members) != set(config["conditions"]):
            continue
        retained, returned = members["retained"], members["returning"]
        same_entry = _matched_entry(directory, retained, returned)
        one, two = retained.get("trial"), returned.get("trial")
        if not (same_entry and one and two and one["stroke_command_m"] == two["stroke_command_m"]):
            continue
        carrier = one["actual_carrier_after_unload_m"] - two["actual_carrier_after_unload_m"]
        cube = one["actual_cube_after_unload_m"][0] - two["actual_cube_after_unload_m"][0]
        pickup = retained.get("public_pickup_target_m"), returned.get("public_pickup_target_m")
        pickup_delta = None if None in pickup else pickup[0][0] - pickup[1][0]
        contrasts.append({
            "seed": seed, "policy": policy, "slots": [retained["slot"], returned["slot"]],
            "carrier_delta_m": carrier, "cube_delta_m": cube, "pickup_delta_m": pickup_delta,
            "retained_public_m": one["public_response_m"], "returning_public_m": two["public_response_m"],
            "successor_contrast": (min(carrier, cube) >= 0.012 and one["actual_cube_on_support"]
                                   and two["actual_cube_on_support"]
                                   and ((pickup_delta is not None and abs(pickup_delta) >= 0.012)
                                        or retained["clean"] != returned["clean"])),
        })
    independent = [entry for entry in contrasts if entry["policy"] == "reference"]
    threshold = _frozen_threshold(directory, config["criteria"]) if panel.get("admission_panel") else (None, None)
    readout = _threshold_evidence(independent, *threshold)
    matches = []
    by_entry = defaultdict(dict)
    for case in cases:
        by_entry[case["seed"], case["condition"]][case["u"]] = case
    for (seed, condition), programs in by_entry.items():
        reference, strong = programs.get("reference"), programs.get("strong")
        if reference and strong:
            matches.append({
                "seed": seed, "condition": condition, "matched_entry": _matched_entry(directory, reference, strong),
                "reference": reference["slot"], "strong": strong["slot"], "reference_clean": reference["clean"],
                "strong_clean": strong["clean"], "strong_physical_failure": strong.get("attributable_physical_failure", False),
            })
    reference_clean = len(matches) == 4 and all(m["matched_entry"] and m["reference_clean"] for m in matches)
    gap = reference_clean and any(m["strong_physical_failure"] for m in matches)
    physical = len({row["seed"] for row in independent if row["successor_contrast"]}) >= 2
    verified = sum(case["verified"] for case in cases)
    successes = sum(case["clean"] for case in cases)
    return {
        "id": config["id"], "stage": stage, "task_version": VERSION, "report_version": REPORT_VERSION,
        "registration": str(directory / "registration.json"), "schedule": str(directory / "schedule.json"),
        "source_summary_matches": source_matches, "denominator": len(cases), "verified": verified,
        "successes": successes, "failures": verified - successes, "unresolved": len(cases) - verified,
        "violations": sum(bool(case["physical_constraints"]) for case in cases),
        "failure_classes": dict(Counter(c["failure_class"] for c in cases if c["failure_class"])),
        "cost": {key: sum(case[key] or 0 for case in cases) for key in ("steps", "calls", "simulator_s")},
        "contrasts": contrasts, "matched_independent_paths": matches,
        "reference_clean": reference_clean, "physical_contrast_repeated": physical, "starting_room": gap,
        **readout,
        "passed_task_gate": bool(panel.get("admission_panel") and source_matches and verified == len(cases)
                                 and reference_clean and gap and physical and readout["public_threshold_margin_passed"]),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = report(args.directory)
    path = args.output or args.directory / "task-quality.json"
    atomic_json(path, result)
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
