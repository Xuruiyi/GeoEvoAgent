"""Read M3 physical-screen outcomes, match resets, and measure the admission gap."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo.m3_supplement import planned_requests, raw, read


def _clean(slot: dict) -> bool:
    row = slot["receipt"]
    return slot["verified"] and row["task_success"] and not row["constraints"]


def _stage_evidence(directory: Path, config: dict) -> tuple[list[dict], bool | None]:
    schedule = read(directory / "schedule.json")
    if not schedule:
        raise ValueError("The frozen schedule is empty")
    requests = planned_requests(
        config, config["active_stage"], goal=schedule[0]["goal"], version=schedule[0]["version"]
    )
    if [asdict(slot) for slot in requests] != schedule:
        raise ValueError("The frozen schedule differs from its stage registration")

    slots = []
    run_ids = set()
    for request in requests:
        try:
            item = raw(request, directory)
        except (OSError, ValueError, KeyError, TypeError):
            item = {
                "receipt": {
                    **asdict(request), "status": "unverified_evidence", "task_success": False,
                    "constraints": [], "steps_executed": None, "run_id": None,
                    "failure_reason": "missing_or_inconsistent_native_receipt",
                },
                "verified": False,
            }
        run_id = item["receipt"].get("run_id")
        if run_id is not None:
            if run_id in run_ids:
                raise ValueError(f"Multiple registered slots refer to native run {run_id}")
            run_ids.add(run_id)
        slots.append(item)

    path = directory / "summary.json"
    if not path.is_file():
        return slots, None
    totals = read(path)
    matches = (
        totals.get("id") == config["id"]
        and totals.get("denominator") == len(requests)
        and totals.get("verified_slots") == sum(item["verified"] for item in slots)
        and totals.get("slots") == slots
    )
    return slots, matches


def _matches(directory: Path, slots: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for slot in slots:
        row = slot["receipt"]
        groups[row["seed"], row["condition"]].append(slot)
    results = []
    for (seed, condition), matched_slots in groups.items():
        reference = matched_slots[0]
        same = False
        if all(slot["verified"] for slot in matched_slots):
            entries = [directory / slot["receipt"]["run_dir"] / "episode/public-entry.npz"
                       for slot in matched_slots]
            with np.load(entries[0]) as first:
                same = all(key in first for key in ("reset_rgb", "reset_depth_m"))
                for entry, slot in zip(entries[1:], matched_slots[1:], strict=True):
                    with np.load(entry) as candidate:
                        same &= set(first.files) == set(candidate.files) and all(
                            np.array_equal(first[key], candidate[key]) for key in first
                        )
                    same &= reference["public_samples"]["reset"] == slot["public_samples"]["reset"]
        results.append({"seed": seed, "condition": condition, "matched_public_entry": bool(same)})
    return results


def _button_data(directory: Path, slot: dict) -> dict:
    row = slot["receipt"]
    if not slot["verified"]:
        return {"trace_verified": False}
    run = directory / row["run_dir"]
    score = slot["host"]["final"]
    with (run / "evaluation/button-steps.jsonl").open(encoding="utf-8") as handle:
        steps = [json.loads(line) for line in handle]
    limit = score["button_travel_limit_m"]
    peak = max((step["action_button_peak_after_open_m"] or 0.0 for step in steps), default=0.0)
    contact_peak = max(
        (step["action_button_contact_peak_after_open_m"] or 0.0 for step in steps), default=0.0
    )
    first_over = next((item["step_index"] for item in steps
                       if (item["action_button_peak_after_open_m"] or 0.0) > limit), None)
    diagnostics = slot["public_diagnostics"] or {}
    residual = diagnostics.get("shallow_hand_height_residual_m")
    shallow_end = diagnostics.get("shallow_end_s")
    public_span = None
    if residual is not None and shallow_end is not None:
        z = diagnostics["shallow_target_z_m"]
        for path in sorted((run / "trace/calls").glob("call-*-move-to-joints/output.json")):
            motion = read(path)
            observation = motion.get("final_observation")
            if not observation or not math.isclose(observation["timestamp_s"], shallow_end, abs_tol=1e-9):
                continue
            measured_z = observation["robot_state"]["end_effector_poses"]["primary"]["position"][
                "$array_inline"
            ][2]
            if math.isclose(measured_z - z, residual, abs_tol=1e-10):
                public_span = str(path.relative_to(directory))
                break
    return {
        "trace_verified": (
            len(steps) == row["steps_executed"]
            and [step["step_index"] for step in steps] == list(range(1, len(steps) + 1))
            and math.isclose(peak, score["button_peak_travel_after_open_m"], abs_tol=1e-10)
            and math.isclose(contact_peak, score["button_peak_contact_travel_after_open_m"], abs_tol=1e-10)
            and first_over == score["first_button_overtravel_step"]
            and (peak > limit) == ("button_overtravel" in row["constraints"])
        ),
        "first_open_step": score["first_open_step"],
        "first_contact_step": score["first_button_contact_step"],
        "first_press_step": score["first_press_after_open_step"],
        "first_overtravel_step": first_over,
        "peak_travel_m": peak,
        "contact_peak_m": contact_peak,
        "released": score["button_released"],
        "hand_clear": score["hand_clear"],
        "public_height_residual_m": residual if public_span else None,
        "public_height_raw_span": public_span,
        "press_decision": diagnostics.get("press_decision"),
        "contact_peak_through_shallow_m": max(
            (step["action_button_contact_peak_after_open_m"] or 0.0 for step in steps
             if shallow_end is not None and step["simulator_time_s"] <= shallow_end + 1e-9),
            default=None,
        ),
    }


def _fit_button(directory: Path, slots: list[dict], criteria: dict) -> dict:
    repeats = defaultdict(list)
    ranged = defaultdict(list)
    tradeoff_cells = defaultdict(dict)
    case_rows = []
    for slot in slots:
        row = slot["receipt"]
        evidence = _button_data(directory, slot)
        cell = (row["seed"], row["condition"])
        case_rows.append({"slot": row["slot"], "clean": _clean(slot), **evidence})
        if not evidence["trace_verified"]:
            continue
        reading = evidence["public_height_residual_m"]
        if row["u"] == "shallow-release" and reading is not None and math.isfinite(reading):
            repeats[cell].append(reading)
            ranged[row["condition"]].append(reading)
        if row["repeat"] == 1:
            tradeoff_cells[cell][row["u"]] = {"clean": _clean(slot), **evidence}
    fit = {"threshold_m": None, "margin_passed": False}
    if len(repeats) == 4 and all(len(values) == 2 for values in repeats.values()):
        spread = max(max(values) - min(values) for values in repeats.values())
        lower = max(ranged["button-low"])
        upper = min(ranged["button-high"])
        margin_min = max(criteria["minimum_response_margin_each_side_m"], 2 * spread)
        fit = {
            "threshold_m": (lower + upper) / 2 if upper > lower else None,
            "within_seed_repeat_span_m": spread,
            "separation_m": upper - lower,
            "margin_each_side_m": (upper - lower) / 2,
            "minimum_margin_each_side_m": margin_min,
            "margin_passed": (upper - lower) / 2 >= margin_min,
            "ranges_m": {key: [min(values), max(values)] for key, values in ranged.items()},
        }
    tradeoff = []
    for (seed, condition), paths in tradeoff_cells.items():
        if {"shallow-release", "shallow-deep"} <= paths.keys():
            shallow, deep = paths["shallow-release"], paths["shallow-deep"]
            if condition == "button-low":
                shown = shallow["clean"] and deep["first_overtravel_step"] is not None
            else:
                shown = deep["clean"] and shallow["first_contact_step"] is not None and (
                    shallow["contact_peak_m"] < criteria["required_stroke_m"]
                )
            tradeoff.append({"seed": seed, "condition": condition, "shown": shown})
    return {"readout": fit, "physical_tradeoff": tradeoff, "cases": case_rows}


def _button_confirmation(directory: Path, slots: list[dict], config: dict) -> dict:
    stage = config["stages"][config["active_stage"]]
    threshold = stage["locked_readout_m"]
    minimum_margin = config["criteria"]["minimum_response_margin_each_side_m"]
    rows = []
    for slot in slots:
        row = slot["receipt"]
        evidence = _button_data(directory, slot)
        reading = evidence.get("public_height_residual_m")
        signed_margin = None if reading is None else (
            threshold - reading if row["condition"] == "button-low" else reading - threshold
        )
        rows.append({"slot": row["slot"], "clean": _clean(slot), "signed_margin_m": signed_margin,
                     **evidence})
    return {
        "locked_readout_m": threshold,
        "raw_readout_clear_on_all_slots": all(
            row["trace_verified"] and row["signed_margin_m"] is not None
            and row["signed_margin_m"] >= minimum_margin for row in rows
        ),
        "cases": rows,
    }


def _lock_data(slot: dict) -> dict:
    row = slot["receipt"]
    if not slot["verified"]:
        return {"slot": row["slot"], "trace_verified": False}
    score = slot["host"]["final"]
    columns = score["contact_sample_columns"]
    samples = [dict(zip(columns, values, strict=True)) for values in score["contact_samples"]]
    position_min = max(0.075, score["pawl_face_u_m"] + 0.004 - 0.003)
    first_locked = first_press = None
    streak = lost = 0
    peak_press = 0.0
    for sample in samples:
        bearing = (
            sample["slider_u_m"] >= position_min and sample["pawl_down_m"] <= 0.002
            and sample["pawl_normal_force_n"] >= 0.35 and not sample["slider_contact"]
        )
        streak = streak + 1 if bearing else 0
        locked = streak >= 3
        step = sample["step"]
        if locked and first_locked is None:
            first_locked = step
        if first_press is not None and not locked:
            lost += 1
        if locked and step > first_locked and sample["button_contact"]:
            peak_press = max(peak_press, sample["button_travel_m"])
            if first_press is None and sample["button_travel_m"] >= 0.009:
                first_press = step
    sample_steps = [sample["step"] for sample in samples]
    trace_verified = (
        (not samples or sample_steps == list(range(sample_steps[0], row["steps_executed"] + 1)))
        and first_locked == score["first_latched_open_step"]
        and first_press == score["first_press_step"]
        and lost == score["lock_loss_after_press_steps"]
        and math.isclose(peak_press, score["peak_press_while_locked_m"], abs_tol=1e-10)
    )
    diagnostics = slot["public_diagnostics"] or {}
    by_step = {sample["step"]: sample for sample in samples}
    unload = []
    for check in diagnostics.get("unload_checks", []):
        step = round(check["timestamp_s"] * 20)
        if step in by_step:
            sample = by_step[step]
            unload.append({
                "step": step,
                "public_retained_m": check["retained_m"],
                "host_peak_open_so_far_m": max(
                    entry["slider_u_m"] for entry in samples if entry["step"] <= step
                ),
                "host_retained_m": sample["slider_u_m"],
                "host_pawl_force_n": sample["pawl_normal_force_n"],
                "host_slider_contact": sample["slider_contact"],
            })
    return {
        "slot": row["slot"],
        "clean": _clean(slot),
        "trace_verified": trace_verified,
        "first_native_open_step": score["first_native_open_step"],
        "first_latched_open_step": first_locked,
        "first_press_step": first_press,
        "peak_open_m": score["slider_peak_open_m"],
        "final_open_m": score["slider_u_m"],
        "pawl_force_n": score["pawl_normal_force_n"],
        "latched_final": score["latched_open"],
        "peak_press_while_locked_m": peak_press,
        "lock_loss_after_press_steps": lost,
        "button_released": score["button_released"],
        "hand_clear": score["hand_clear"],
        "short_open_without_latch": (
            row["u"] == "short" and score["first_native_open_step"] is not None
            and first_locked is None
        ),
        "public_lateral_probe_m": diagnostics.get("probe_lateral_m"),
        "unload_evidence": unload,
        "failure": row["failure_reason"],
    }


def _confirm(
    directory: Path, slots: list[dict], matches: list[dict], config: dict, *, evidence_complete: bool
) -> dict:
    groups = defaultdict(dict)
    for slot in slots:
        row = slot["receipt"]
        paths = groups[row["seed"], row["condition"]]
        if row["u"] in paths:
            raise ValueError("Confirmation needs a single assigned slot per path and initial state")
        paths[row["u"]] = slot
    required = config["stages"][config["active_stage"]]["compare_paths"]
    pairs = []
    for match in matches:
        paths = groups[match["seed"], match["condition"]]
        strong = paths[required["strong"]]
        reference = paths[required["reference"]]
        adapted = paths[required["adapted"]]
        clean = {role: _clean(slot) for role, slot in zip(
            ("strong", "reference", "adapted"), (strong, reference, adapted), strict=True
        )}
        same_actions = None
        if strong["verified"] and adapted["verified"]:
            actions = []
            for slot in (strong, adapted):
                trace = directory / slot["receipt"]["run_dir"] / "episode/steps.jsonl"
                with trace.open(encoding="utf-8") as handle:
                    actions.append([json.loads(line)["action"] for line in handle])
            same_actions = actions[0] == actions[1]
        pairs.append({
            **match,
            "verified": all(slot["verified"] for slot in paths.values()),
            "clean": clean,
            "strong_adapted_same_actions": same_actions,
            "cost_steps": {path: slot["receipt"]["steps_executed"] for path, slot in paths.items()},
            "constraints": {path: slot["receipt"]["constraints"] for path, slot in paths.items()},
            "strong_failure_reason": strong["receipt"]["failure_reason"],
        })
    gaps = defaultdict(int)
    independent_seeds = defaultdict(set)
    for pair in pairs:
        independent_seeds[pair["condition"]].add(pair["seed"])
    valid = (
        evidence_complete and bool(pairs) and all(len(seeds) >= 2 for seeds in independent_seeds.values())
        and all(pair["verified"] and pair["matched_public_entry"] for pair in pairs)
    )
    reference_feasible = valid and all(pair["clean"]["reference"] and pair["clean"]["adapted"] for pair in pairs)
    for pair in pairs:
        if pair["verified"] and pair["matched_public_entry"] and pair["clean"]["adapted"] and not pair["clean"]["strong"]:
            gaps[pair["condition"]] += 1
    return {
        "valid_panel": valid,
        "reference_feasible": reference_feasible,
        "strong_covered_panel": valid and all(pair["clean"]["strong"] for pair in pairs),
        "same_condition_failure_counts": dict(gaps),
        "supports_open_comparison_subject_to_physical_attribution": (
            reference_feasible and any(count >= 2 for count in gaps.values())
        ),
        "pairs": pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_dir", type=Path)
    parser.add_argument("--report-file", type=Path, help="Write a new review without replacing the archived report")
    args = parser.parse_args()
    directory = args.stage_dir
    config = read(directory / "registration.json")
    slots, summary_matches = _stage_evidence(directory, config)
    matches = _matches(directory, slots)
    report = {
        "id": config["id"], "denominator": len(slots), "matches": matches,
        "verified_native_slots": sum(slot["verified"] for slot in slots),
        "summary_matches_native": summary_matches,
    }
    confirming = config["active_stage"].startswith("confirmation")
    if config["round"] == 1 and confirming:
        report["button"] = _button_confirmation(directory, slots, config)
    elif config["round"] == 1:
        report["button"] = _fit_button(directory, slots, config["criteria"])
    elif config["round"] == 2:
        report["lock"] = [_lock_data(slot) for slot in slots]
    if confirming:
        task_cases = report["button"]["cases"] if config["round"] == 1 else report["lock"]
        report["comparison"] = _confirm(
            directory, slots, matches, config,
            evidence_complete=summary_matches is True and all(case["trace_verified"] for case in task_cases),
        )
    atomic_json(args.report_file or directory / "quality-review.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
