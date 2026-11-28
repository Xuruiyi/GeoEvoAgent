"""Audit bounded successor development against raw native and public receipts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.m3_lock_reach_report import _passage, _steps
from geoevo.m3_supplement import read
from geoevo.m3_supplement_report import _matches, _stage_evidence
from geoevo.open_task_policy import (
    POLICY_REVISION,
    SCREEN_REVISION,
    SHARED_FREE_SOURCE,
    compile_free,
)


def _case(directory, slot, fixture):
    row = slot["receipt"]
    base = {
        "slot": row["slot"],
        "condition": row["condition"],
        "seed": row["seed"],
        "policy": row["u"],
        "status": row["status"],
        "steps": row["steps_executed"],
        "failure": row["failure_reason"],
        "physical_constraints": [
            constraint for constraint in row["constraints"]
            if constraint in {"slider_recontact_after_latch", "bearing_lost_after_latch", "button_overtravel"}
        ],
        "other_constraints": [
            constraint for constraint in row["constraints"]
            if constraint not in {"slider_recontact_after_latch", "bearing_lost_after_latch", "button_overtravel"}
        ],
        "raw_receipt": f"{row['slot']}/receipt.json",
        "verified": False,
        "clean": False,
    }
    if not slot["verified"]:
        return base
    score = slot["host"]["final"]
    run = directory / row["run_dir"]
    native_steps = _steps(run)
    count = row["steps_executed"]
    samples = score["button_integrator_samples"]
    travel_limit = fixture["common_button_travel_limit_m"]
    rail = fixture["rail_by_seed_parity"]["odd" if row["seed"] % 2 else "even"]
    expected_first_substep = 1
    integrator_trace = True
    for index, (step, first, last, peak) in enumerate(samples, start=1):
        integrator_trace &= (
            step == index and first == expected_first_substep and last >= first
            and math.isfinite(peak) and peak >= 0.0
        )
        expected_first_substep = last + 1
    first_overtravel = next((sample for sample in samples if sample[3] > travel_limit), None)
    reported_overtravel = score["first_button_overtravel"]
    integrator_trace &= (
        len(native_steps) == len(samples) == count
        and sorted(native_steps) == list(range(1, count + 1))
        and (first_overtravel is None) == (reported_overtravel is None)
        and (first_overtravel is None) == ("button_overtravel" not in base["physical_constraints"])
        and score["button_stiffness_n_per_m"] == fixture["button_stiffness_n_per_m"][row["condition"]]
        and score["button_travel_limit_m"] == travel_limit
        and score["rail_orientation"] == rail
    )
    if first_overtravel is not None and reported_overtravel is not None:
        step, substep = reported_overtravel
        integrator_trace &= (
            step == first_overtravel[0] and first_overtravel[1] <= substep <= first_overtravel[2]
        )
    passage = _passage(directory, slot)
    verified = passage["passage_verified"] and integrator_trace
    diagnostics = slot["public_diagnostics"] or {}
    observations = slot["public_samples"]
    before_q = observations.get("before_q")
    shallow_end = diagnostics.get("shallow_probe_end_s")
    shallow_step = None if shallow_end is None else round(shallow_end * 20)
    shallow_start = None if before_q is None else round(before_q["timestamp_s"] * 20)
    shallow_native = [
        sample for sample in score["contact_samples"]
        if shallow_start is not None and shallow_step is not None
        and shallow_start < sample[0] <= shallow_step and sample[7]
        and score["first_latched_open_step"] is not None
        and score["first_latched_open_step"] <= shallow_start
    ]
    public_presses = diagnostics.get("button_public_press", [])
    residual = diagnostics.get("shallow_hand_height_residual_m")
    shallow_action = next(
        (event for event in passage["phase_passage"]
         if event["phase"] == "u_button_press" and event["last_step"] == shallow_step),
        None,
    )
    # Public timestamps, target depth and matching raw action windows bind the
    # reported shallow statistic to the actual registered command.
    valid_probe = (
        shallow_action is not None and shallow_native
        and shallow_action["first_step"] == shallow_start + 1
        and public_presses and public_presses[0][1] == 0.008
        and public_presses[0][0] == shallow_end
        and public_presses[0][3] == residual
        and type(residual) in (float, int) and math.isfinite(residual)
    )
    physical_gap = ("button_overtravel" in base["physical_constraints"]
                    or 0.0 < score["peak_press_while_locked_m"] < 0.009)
    return {
        **base,
        "verified": verified,
        "program_ok": row["program_ok"],
        "host_endpoint_success": slot["host"]["endpoint_success"],
        "clean": verified and row["task_success"] and not row["constraints"],
        "physical_starting_gap": (
            verified and row["program_ok"] and not row["task_success"] and bool(physical_gap)
        ),
        "run_id": row["run_id"],
        "raw_run": row["run_dir"],
        "raw_actions": f"{row['run_dir']}/episode/steps.jsonl",
        "raw_endpoint": f"{row['run_dir']}/pair.json",
        "rail_orientation": score["rail_orientation"],
        "bearing_at_step": score["first_latched_open_step"],
        "stroke_while_bearing_m": score["peak_press_while_locked_m"],
        "peak_travel_m": max((sample[3] for sample in samples), default=0.0),
        "first_overtravel": reported_overtravel,
        "first_button_contact_at_step": score["first_button_contact_step"],
        "final_hand_world_z_m": score["hand_world_z_m"],
        "final_latched": score["latched_open"],
        "button_released": score["button_released"],
        "shallow": None if not valid_probe else {
            "window": [shallow_start + 1, shallow_step],
            "target": shallow_action["target_m"],
            "public_residual_m": residual,
            "contacted_stroke_m": max(sample[5] for sample in shallow_native),
        },
    }


def _action_prefix(directory, case):
    end = case["shallow"]["window"][1]
    return [step["action"] for index, step in _steps(directory / case["raw_run"]).items() if index <= end]


def report(directory: Path) -> dict:
    config = read(directory / "registration.json")
    slots, summary_matches = _stage_evidence(directory, config)
    cases = [_case(directory, slot, config["fixture"]) for slot in slots]
    eligible = config["stages"][config["active_stage"]].get("admission_panel", False)
    revision = config["starting_program"].get("policy_revision", SCREEN_REVISION)
    shared_start_matches = (
        (directory / "frozen-source/strong.py").read_text(encoding="utf-8")
        == compile_free(SHARED_FREE_SOURCE, revision=revision)
    )
    current_start_matches = shared_start_matches and revision == POLICY_REVISION
    grouped = defaultdict(dict)
    for case in cases:
        grouped[case["seed"], case["condition"]][case["policy"]] = case

    matched = _matches(directory, slots)
    by_seed = defaultdict(dict)
    rails_by_condition = defaultdict(Counter)
    for entry in matched:
        seed, condition = entry["seed"], entry["condition"]
        pair = grouped[seed, condition]
        reference, strong = pair["reference"], pair["strong"]
        measured = all(case.get("shallow") is not None and case["verified"] for case in pair.values())
        matched_actions = measured and _action_prefix(directory, reference) == _action_prefix(directory, strong)
        matching_shallow_read = matched_actions and reference["shallow"] == strong["shallow"]
        entry.update(
            matched_shallow_actions=matched_actions,
            matched_shallow_read=matching_shallow_read,
            reference_clean=reference["clean"],
            strong_clean=strong["clean"],
            native_starting_gap=strong.get("physical_starting_gap", False),
            reference_slot=reference["slot"],
            strong_slot=strong["slot"],
        )
        if entry["matched_public_entry"] and matching_shallow_read:
            by_seed[seed][condition] = strong["shallow"]
            if reference["rail_orientation"] == strong["rail_orientation"]:
                rails_by_condition[condition][strong["rail_orientation"]] += 1

    contrasts = []
    residuals = defaultdict(list)
    stiffness = config["fixture"]["button_stiffness_n_per_m"]
    compliant_condition, stiff_condition = sorted(config["conditions"], key=stiffness.__getitem__)
    for seed, measurements in sorted(by_seed.items()):
        if set(measurements) != set(config["conditions"]):
            continue
        compliant = measurements[compliant_condition]
        stiff = measurements[stiff_condition]
        delta = compliant["contacted_stroke_m"] - stiff["contacted_stroke_m"]
        contrasts.append({
            "seed": seed,
            "compliant_minus_stiff_contacted_stroke_m": delta,
            "stiff_minus_compliant_public_residual_m": stiff["public_residual_m"] - compliant["public_residual_m"],
            "native_successor_contrast": delta >= 0.001,
        })
        for condition, measurement in measurements.items():
            residuals[condition].append(measurement["public_residual_m"])
    if all(len(residuals[key]) >= 2 for key in config["conditions"]):
        noise = max(0.0005, *(max(values) - min(values) for values in residuals.values()))
    else:
        noise = None

    clean_reference = (
        len(matched) >= 4
        and all(entry["reference_clean"] and entry["matched_public_entry"] for entry in matched)
    )
    native_gap = any(
        entry["native_starting_gap"] and entry["reference_clean"] and entry["matched_public_entry"]
        for entry in matched
    )
    physical_contrast = sum(item["native_successor_contrast"] for item in contrasts) >= 2
    rail_balance = all(
        rails_by_condition[condition]["negative"] == rails_by_condition[condition]["positive"] > 0
        for condition in config["conditions"]
    )
    return {
        "id": config["id"],
        "stage": config["active_stage"],
        "policy_revision": revision,
        "schedule": str(directory / "schedule.json"),
        "registration": str(directory / "registration.json"),
        "denominator": len(slots),
        "source_summary_matches": summary_matches,
        "verified": sum(case["verified"] for case in cases),
        "status": dict(Counter(case["status"] for case in cases)),
        "by_policy": {
            policy: {
                "denominator": sum(case["policy"] == policy for case in cases),
                "complete_success": sum(case["policy"] == policy and case["clean"] for case in cases),
                "verified_failure": sum(
                    case["policy"] == policy and case["verified"] and not case["clean"] for case in cases
                ),
                "unresolved": sum(case["policy"] == policy and not case["verified"] for case in cases),
                "constraint_slots": sum(
                    case["policy"] == policy and bool(case["physical_constraints"] or case["other_constraints"])
                    for case in cases
                ),
            }
            for policy in ("reference", "strong")
        },
        "gates": {
            "independent_admission_panel": eligible,
            "repeated_clean_reference": clean_reference,
            "starting_program_native_gap": native_gap,
            "starting_program_matches_registered_revision": shared_start_matches,
            "starting_program_matches_comparison_parent": current_start_matches,
            "repeated_physical_successor_contrast": physical_contrast,
            "rail_orientation_balanced_within_each_stiffness": rail_balance,
            "independent_response_resolution": eligible and noise is not None,
        },
        "development_observed_response_resolution_m": noise,
        "response_resolution_m": noise if eligible else None,
        "passed_task_gate": (
            eligible and summary_matches and current_start_matches and all(case["verified"] for case in cases)
            and clean_reference and native_gap and physical_contrast and rail_balance and noise is not None
        ),
        "matched_pairs": matched,
        "shallow_contrasts": contrasts,
        "calibration_residuals_by_condition_m": dict(residuals),
        "verified_balanced_rails_by_condition": dict(rails_by_condition),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report-file", type=Path, help="Write a new review outside the original archive")
    args = parser.parse_args()
    result = report(args.directory)
    path = args.report_file or args.directory / "task-quality.json"
    atomic_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
