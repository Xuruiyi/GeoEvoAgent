"""Verify the locking-rail passage and paired admission from native evidence."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.m3_supplement import read
from geoevo.m3_supplement_report import _confirm, _lock_data, _matches, _stage_evidence


def _pose(step):
    return step["robot_state"]["end_effector_poses"]["primary"]["position"]["$array_inline"]


def _joint_target(step):
    return step["action"]["arms"]["primary"]["target"]["$array_inline"]


def _steps(run):
    with (run / "episode/steps.jsonl").open(encoding="utf-8") as handle:
        steps = [json.loads(line) for line in handle]
    return {step["step_index"]: step for step in steps}


def historical(directory):
    """Locate the first recontact in the archived action, tool and contact traces."""
    config = read(directory / "registration.json")
    slots, summary_matches = _stage_evidence(directory, config)
    cases = []
    for slot in slots:
        receipt = slot["receipt"]
        latch = _lock_data(slot)
        if not latch["trace_verified"] or not latch["unload_evidence"]:
            raise ValueError(f"Missing archived native evidence for {receipt['slot']}")
        run = directory / receipt["run_dir"]
        score = slot["host"]["final"]
        samples = [dict(zip(score["contact_sample_columns"], row, strict=True))
                   for row in score["contact_samples"]]
        unload = latch["unload_evidence"][-1]
        contact = next(row for row in samples if row["step"] > unload["step"] and row["slider_contact"])
        timeline = _steps(run)
        hit = contact["step"]
        target = _joint_target(timeline[hit])
        first = hit
        while first - 1 in timeline and _joint_target(timeline[first - 1]) == target:
            first -= 1
        last = hit
        while last + 1 in timeline and _joint_target(timeline[last + 1]) == target:
            last += 1
        calls = read(run / "source/program-result.json")["calls"]
        press_binding = slot["public_diagnostics"]["button_target_m"]
        cases.append({
            "slot": receipt["slot"],
            "run_id": receipt["run_id"],
            "raw_trace": str(run / "episode/steps.jsonl"),
            "verified_controls": sorted(timeline) == list(range(1, receipt["steps_executed"] + 1)),
            "unload": unload,
            "first_recontact": contact,
            "pawl_force_next_n": samples[samples.index(contact) + 1]["pawl_normal_force_n"],
            "action_control_steps": [first, last],
            "action_joint_target_rad": target,
            "end_effector_before_action_m": _pose(timeline[first - 1]),
            "end_effector_at_recontact_m": _pose(timeline[hit]),
            "forward_excursion_from_bound_cap_m": _pose(timeline[hit])[0] - press_binding[0],
            "public_cap_binding_m": press_binding,
            "button_touch_steps": score["button_contact_steps"],
            "failed_phase": receipt["failed_phase"],
            "last_joint_call": next(call for call in reversed(calls) if call["tool"] == "move_to_joints"),
        })
    return {"archive": str(directory), "summary_matches_native": summary_matches, "cases": cases}


def _phase_samples(events, samples):
    phase_rows = []
    start = samples[0]["step"] - 1 if samples else 0
    for event in events:
        end = round(event["end_s"] * 20) if event["end_s"] is not None else start
        interval = [sample for sample in samples if start < sample["step"] <= end]
        if interval:
            phase_rows.append({
                **event,
                "first_step": interval[0]["step"],
                "last_step": interval[-1]["step"],
                "minimum_gripper_clearance_m": min(row["gripper_slider_clearance_m"] for row in interval),
                "minimum_wrist_clearance_m": min(row["wrist_slider_clearance_m"] for row in interval),
                "minimum_pawl_force_n": min(row["pawl_force_n"] for row in interval),
                "peak_contact_stroke_m": max(row["button_contact_peak_m"] for row in interval),
            })
        start = end
    return phase_rows


def _passage(directory, slot):
    latch = _lock_data(slot)
    receipt = slot["receipt"]
    if not slot["verified"]:
        return {**latch, "clean": False, "passage_verified": False, "run_id": receipt["run_id"]}
    score = slot["host"]["final"]
    initial = slot["host"]["initial"]
    samples = [dict(zip(score["reach_sample_columns"], row, strict=True)) for row in score["reach_samples"]]
    native = {row[0]: row for row in score["contact_samples"]}
    expected_steps = (
        [] if latch["first_latched_open_step"] is None else
        list(range(latch["first_latched_open_step"], receipt["steps_executed"] + 1))
    )
    loss = next((sample["step"] for sample in samples if not sample["bearing"]), None)
    contact = score["first_arm_recontact"]
    diagnostics = slot["public_diagnostics"] or {}
    events = diagnostics.get("reach_events", [])
    bound = diagnostics.get("button_target_m")
    timeline = _steps(directory / receipt["run_dir"])
    release = score["button_released"] and not score["button_contact"] and score["button_travel_m"] <= 0.003
    if contact is not None:
        contact = {**contact, "end_effector_m": _pose(timeline[contact["step"]])}
    consistent = (
        latch["trace_verified"]
        and not initial["slider_open"]
        and math.isclose(initial["slider_u_m"], 0.0, abs_tol=0.001)
        and [sample["step"] for sample in samples] == expected_steps
        and all(
            math.isclose(native[sample["step"]][4], sample["pawl_force_n"], abs_tol=1e-10)
            for sample in samples
        )
        and loss == score["first_bearing_loss_step"]
        and (loss is None) == ("bearing_lost_after_latch" not in receipt["constraints"])
        and (contact is None) == ("slider_recontact_after_latch" not in receipt["constraints"])
    )
    return {
        **latch,
        "run_id": receipt["run_id"],
        "passage_verified": consistent,
        "failed_phase": receipt["failed_phase"],
        "first_arm_recontact": contact,
        "first_bearing_loss_step": loss,
        "first_button_contact_step": score["first_button_contact_step"],
        "final_button_travel_m": score["button_travel_m"],
        "final_hand_world_z_m": score["hand_world_z_m"],
        "release_verified": release,
        "rebind_visible": diagnostics.get("button_rebind_visible"),
        "side_from_visible_plate": diagnostics.get("side_from_visible_plate"),
        "bound_cap_m": bound,
        "press_site_m": diagnostics.get("button_press_site_m"),
        "phase_passage": _phase_samples(events, samples),
        "minimum_gripper_slider_clearance_m": min(
            (row["gripper_slider_clearance_m"] for row in samples), default=None,
        ),
        "minimum_wrist_slider_clearance_m": min(
            (row["wrist_slider_clearance_m"] for row in samples), default=None,
        ),
        "minimum_pawl_force_n": min((row["pawl_force_n"] for row in samples), default=None),
        "integrator_peak_contact_stroke_m": max((row["button_contact_peak_m"] for row in samples), default=0.0),
        "constraints": receipt["constraints"],
    }


def _qualification(comparison, config, slots, cases):
    compare_paths = config["stages"][config["active_stage"]]["compare_paths"]
    thresholds = config["criteria"]["physical_margin"]
    evidence = {}
    for slot, case in zip(slots, cases, strict=True):
        receipt = slot["receipt"]
        evidence[receipt["seed"], receipt["condition"], receipt["u"]] = case
    qualified_gaps = defaultdict(int)
    all_reference_and_adapted_margins = True
    for pair in comparison["pairs"]:
        key = (pair["seed"], pair["condition"])
        role_cases = {role: evidence[(*key, path)] for role, path in compare_paths.items()}
        margin = {}
        for role, case in role_cases.items():
            margin[role] = (
                case["clean"] and case["passage_verified"]
                and case["minimum_gripper_slider_clearance_m"] >= thresholds["gripper_slider_clearance_m"]
                and case["minimum_wrist_slider_clearance_m"] >= thresholds["wrist_slider_clearance_m"]
                and case["peak_press_while_locked_m"] >= thresholds["stroke_m"]
            )
        pair["registered_margin_pass"] = margin
        all_reference_and_adapted_margins &= margin["reference"] and margin["adapted"]
        strong = role_cases["strong"]
        physical_failure = None
        if strong["passage_verified"] and not strong["clean"]:
            if strong["first_arm_recontact"] is not None:
                physical_failure = "native_robot_slider_recontact_after_bearing"
            elif strong["first_bearing_loss_step"] is not None:
                physical_failure = "native_loss_of_latch_bearing"
            elif (
                strong["first_button_contact_step"] is not None and strong["latched_final"]
                and strong["peak_press_while_locked_m"] < 0.009
                and strong["failed_phase"] is None and not strong["constraints"]
            ):
                physical_failure = "native_button_stroke_short_while_locked"
        pair["strong_physical_failure"] = physical_failure
        if pair["verified"] and pair["matched_public_entry"] and margin["adapted"] and physical_failure:
            qualified_gaps[pair["condition"]] += 1
    comparison["reference_and_adapted_margin_pass"] = all_reference_and_adapted_margins
    comparison["same_condition_physically_attributed_failures"] = dict(qualified_gaps)
    comparison["passed_physical_gate"] = (
        comparison["reference_feasible"] and all_reference_and_adapted_margins
        and any(count >= 2 for count in qualified_gaps.values())
    )
    if comparison["passed_physical_gate"]:
        decision = "advance_to_open_comparison"
    elif comparison["strong_covered_panel"]:
        decision = "close_strong_feedback_coverage"
    elif not comparison["valid_panel"]:
        decision = "unresolved_evidence_or_facility"
    elif not comparison["reference_feasible"] or not all_reference_and_adapted_margins:
        decision = "close_reference_or_margin_unconfirmed"
    else:
        decision = "close_no_repeated_physical_gap"
    comparison["decision"] = decision
    return comparison


def review(directory):
    config = read(directory / "registration.json")
    slots, summary_matches = _stage_evidence(directory, config)
    matches = _matches(directory, slots)
    cases = [_passage(directory, slot) for slot in slots]
    totals = Counter(
        (slot["receipt"]["u"], "clean" if case["clean"] else "other")
        for slot, case in zip(slots, cases, strict=True) if slot["verified"]
    )
    complete = summary_matches is True and all(case["passage_verified"] for case in cases)
    report = {
        "id": config["id"],
        "denominator": len(slots),
        "summary_matches_native": summary_matches,
        "verified_passage_slots": sum(case["passage_verified"] for case in cases),
        "by_path": {
            role: {outcome: totals[role, outcome] for outcome in ("clean", "other")}
            for role in dict.fromkeys(slot["receipt"]["u"] for slot in slots)
        },
        "matches": matches,
        "cases": cases,
    }
    if config["active_stage"].startswith("confirmation"):
        comparison = _confirm(directory, slots, matches, config, evidence_complete=complete)
        report["comparison"] = _qualification(comparison, config, slots, cases)
    return report


def window_budget(directory, window):
    """Reconcile registered assignments, worker receipts, and actual native starts."""
    parent = read(Path(window["parent_cost"]))
    formal = read(Path("configs/geoevo/m3-admission.json"))["formal_evaluation_holdout"]
    formal_seeds = {
        seed for group in formal["seeds_by_condition_and_button_center_y_sign"].values()
        for seeds in group.values() for seed in seeds
    }
    costs = ("physical_launches", "resets", "steps", "tool_calls", "simulator_s", "worker_wall_s")
    totals = dict.fromkeys(costs, 0)
    reserved = Counter()
    native_ids = set()
    panels = {}
    allocations = defaultdict(set)
    for schedule_path in sorted(directory.glob("*/schedule.json")):
        stage = schedule_path.parent
        config = read(stage / "registration.json")
        partition = config.get("budget_partition", stage.name.split("-", 1)[0])
        panel = {
            "partition": partition, **dict.fromkeys(costs, 0),
            "settled_slots": [], "unstarted_slots": [], "unresolved_slots": [],
        }
        for assigned in read(schedule_path):
            slot, seed = assigned["slot"], assigned["seed"]
            if seed in formal_seeds:
                raise ValueError(f"Formal archive assignment appears inside {stage.name}")
            if partition != "recovery":
                low, high = window["seed_ranges"][partition]
                if not low <= seed <= high:
                    raise ValueError(f"{stage.name} contains an out-of-partition seed")
            allocations[partition].add(seed)
            reserved[partition] += 1
            case = stage / slot
            if not case.exists():
                panel["unstarted_slots"].append(slot)
                continue
            receipt_path = case / "receipt.json"
            if not receipt_path.is_file():
                native = list(case.glob(f"{seed:04d}/run-*"))
                panel["unresolved_slots"].append({
                    "slot": slot, "native_run_dirs": [str(path.relative_to(directory)) for path in native],
                    "native_outcome_written": any((path / "outcome.json").is_file() for path in native),
                })
                continue
            receipt = read(receipt_path)
            panel["settled_slots"].append(slot)
            panel["physical_launches"] += 1
            for metric, field in (
                ("steps", "steps_executed"), ("simulator_s", "simulator_duration_s"),
                ("tool_calls", "tool_calls"), ("worker_wall_s", "wall_s"),
            ):
                panel[metric] += receipt[field] or 0
            if receipt["run_id"] is None:
                continue
            if receipt["run_id"] in native_ids:
                raise ValueError(f"Duplicate native run {receipt['run_id']}")
            native_ids.add(receipt["run_id"])
            run = stage / receipt["run_dir"]
            panel["resets"] += (run / "episode/reset.json").is_file()
            turns = run / "trace/model/turns.jsonl"
            if turns.is_file() and turns.read_text(encoding="utf-8").strip():
                raise ValueError(f"Unexpected model event during the zero-actor window: {turns}")
        panels[stage.name] = panel
        for field in costs:
            totals[field] += panel[field]

    for partition, count in reserved.items():
        if count > window["allocation"][partition]:
            raise ValueError(f"{partition} exceeds its registered window allocation")
    regular_seeds = [seeds for name, seeds in allocations.items() if name != "recovery"]
    if sum(map(len, regular_seeds)) != len(set().union(*regular_seeds)):
        raise ValueError("Independent partitions must not share seeds")
    actual_launches = totals["physical_launches"]
    unresolved = sum(len(panel["unresolved_slots"]) for panel in panels.values())
    unstarted = sum(len(panel["unstarted_slots"]) for panel in panels.values())
    upper = actual_launches + unresolved + unstarted
    if upper > window["physical_launch_limit"]:
        raise ValueError("Scheduled exposure exceeds the launch ceiling")
    return {
        "id": window["id"], "panels": panels, "actual": totals,
        "unstarted_slots": unstarted, "unresolved_slots": unresolved,
        "launch_exposure_upper_bound": upper,
        "window_remaining_uncommitted": window["physical_launch_limit"] - upper,
        "model_usage": {"experiment_actor_entries": 0, "input": 0, "output": 0},
        "project_remaining_uncommitted": {
            "physical_launches": parent["remaining"]["physical_launches"] - upper,
            "experiment_actor_entries": parent["remaining"]["experiment_actor_calls"],
            **parent["model_usage"]["remaining"],
        },
        "formal_v6_slots": len(formal_seeds), "formal_overlap": 0,
        "allocations": {key: {"limit": limit, "scheduled": reserved[key]}
                        for key, limit in window["allocation"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("historical", "panel", "budget"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report-file", type=Path)
    parser.add_argument("--window", type=Path, default=Path("configs/geoevo/m3-lock-reach-window.json"))
    args = parser.parse_args()
    if args.mode == "budget":
        result = window_budget(args.directory, read(args.window))
        destination = args.report_file or args.directory / "budget.json"
    elif args.mode == "historical":
        if args.report_file is None:
            parser.error("Write the historical report outside the original archive using --report-file")
        result, destination = historical(args.directory), args.report_file
    else:
        result = review(args.directory)
        destination = args.report_file or args.directory / "passage-quality.json"
    atomic_json(destination, result)
    print(f"Wrote {args.mode} report to {destination}")


if __name__ == "__main__":
    main()
