"""Recompute the H3 paired result from frozen requests, receipts and native traces."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from cap_harness.artifacts import atomic_json
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import raw, read
from geoevo.retainer_report import _case, _matched_entry

U_NAMES = ("indexed", "feedback")
CONDITIONS = ("retained", "returning")


def timing(run, item, case):
    score = item["host"]["final"]
    diagnostics = item["public_diagnostics"] or {}
    public = item["public_samples"]
    samples = score["contact_samples"]
    events = [
        json.loads(line)
        for line in (run / "trace/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    def at_step(timestamp):
        return None if timestamp is None else round(timestamp * 20)

    pushes = []
    for push in diagnostics.get("pushes", []):
        under_load, offload = (at_step(push[field]) for field in ("load_s", "offload_s"))
        loaded_sample, offload_sample = samples[under_load - 1], samples[offload - 1]
        pushes.append({
            **push, "load_step": under_load, "offload_step": offload,
            "native_loaded_carrier_m": loaded_sample[1],
            "native_unloaded_carrier_m": offload_sample[1],
            "native_unloaded_cube_world_m": offload_sample[5:8],
            "native_unloaded_cube_supported": offload_sample[8],
        })
    finish = next((push for push in pushes if push["phase"] == "u_open"), None)
    pick = diagnostics.get("pickup_target_m")
    observed = finish and finish["offload_cube_m"]
    actual_u = item["receipt"]["actual_u"]
    rebound = bool(pick is not None and observed is not None and pick == observed
                   and actual_u == "feedback")
    waypoints = {
        point["phase"]: at_step(point["end_s"]) for point in diagnostics.get("waypoints", [])
    }
    gripper_events = [
        {"name": event["name"], "step": at_step(event["simulator_time_s"]), "ok": event["ok"]}
        for event in events
        if event["event"] == "span_end" and event["name"] in ("open_gripper", "close_gripper")
    ]
    return {
        "q_before_step": at_step(public.get("before_q", {}).get("timestamp_s")),
        "q_after_step": at_step(public.get("after_q", {}).get("timestamp_s")),
        "q_response_m": item["receipt"]["response"],
        "pushes": pushes,
        "waypoint_end_steps": waypoints,
        "gripper_events": gripper_events,
        "successor_full_open_step": case["open_step"],
        "successor_unload_step": case["unload_step"],
        "pickup_readout_step": None if finish is None or pick is None else finish["offload_step"],
        "pickup_target_m": pick,
        "feedback_rebind_matches_unloaded_cube": rebound,
        "pickup_target_minus_unloaded_cube_x_m": (
            pick[0] - observed[0] if pick is not None and observed is not None else None
        ),
        "actual_pick_miss_x_m": case["pickup_miss_x_m"],
        "native_first_bilateral_grasp_after_unload_step": next(
            (sample[0] for sample in samples
             if case["unload_step"] is not None and sample[0] >= case["unload_step"] and sample[9]),
            None,
        ),
        "native_lift_step": case["lift_step"],
        "native_stable_place_step": case["place_step"],
        "native_final_clear": case["hand_clear"],
        "native_physical_violations": score["physical_violations"],
    }


def selected_case(root, request, indexed, group, u, fixture):
    attempts = indexed["attempts"]
    base = {
        "slot": request.slot, "state": indexed["status"], "attempts": attempts,
        "selected_attempt": indexed["selected_attempt"], "group": group,
        "planned_q": request.q, "planned_u": request.u,
        "actual_q": None, "actual_u": None, "verified": False, "clean": False,
        "physical_constraints": [], "limit_hits": [], "steps": None,
    }
    selected = indexed["selected_attempt"]
    if selected is None:
        if attempts:
            attempt = attempts[-1]
            base["steps"] = attempt["cost"].get("steps_executed")
            base["limit_hits"] = attempt["limit_hits"]
        return base
    folder = (root / selected).parent
    item = raw(request, folder)
    row = item["receipt"]
    case = _case(folder, item, fixture)
    limits = set(row["constraints"]).intersection(("step_limit", "wall_timeout", "environment_truncated"))
    if row["steps_executed"] is not None and row["steps_executed"] >= request.max_steps:
        limits.add("step_limit")
    identity_agrees = (
        row["actual_q"] == (request.q if row["q_started"] else None)
        and row["actual_u"] == (u if row["u_started"] else None)
    )
    verified = case["verified"] and identity_agrees
    executed_both = row["q_started"] is True and row["u_started"] is True
    case.update(base, verified=verified, clean=verified and executed_both and case["clean"] and not limits,
                limit_hits=sorted(limits), steps=row["steps_executed"],
                actual_q=row["actual_q"], actual_u=row["actual_u"],
                physical_constraints=case["physical_constraints"],
                native_run_id=row["run_id"], termination_reason=row["termination_reason"],
                program_ok=row["program_ok"], failed_phase=row["failed_phase"])
    if case["raw_run"] is not None:
        case["batch_relative_run"] = str((folder / case["raw_run"]).relative_to(root))
    if verified:
        case["timing"] = timing(folder / case["raw_run"], item, case)
        case["entry_public_state"] = {
            phase: item["public_samples"].get(phase) for phase in ("reset", "before_q")
        }
        case["entry_native_state"] = {
            key: value for key, value in item["host"]["initial"].items()
            if key not in ("carrier_condition", "native_carrier_passive", "contact_samples")
        }
    return case


def matching_images(root, a, b):
    if not a["verified"] or not b["verified"]:
        return False
    a = {**a, "raw_run": a["batch_relative_run"]}
    b = {**b, "raw_run": b["batch_relative_run"]}
    return _matched_entry(root, a, b)


def matching_entry(root, a, b):
    return (
        a["verified"] and b["verified"]
        and a["entry_public_state"] == b["entry_public_state"]
        and a["entry_native_state"] == b["entry_native_state"]
        and matching_images(root, a, b)
    )


def cross_condition_entry(root, seed, retained, returning):
    row = {"seed": seed, "verified": retained["verified"] and returning["verified"]}
    if not row["verified"]:
        return row
    first, second = (case["entry_public_state"] for case in (retained, returning))
    row.update({
        "reset_public_state_exact": first["reset"] == second["reset"],
        "reset_native_geometry_exact": retained["entry_native_state"] == returning["entry_native_state"],
        "reset_and_before_q_rgbd_exact": matching_images(root, retained, returning),
        "before_q_public_state_exact": first["before_q"] == second["before_q"],
    })
    for key in ("end_effector_m", "joint_positions_rad"):
        row[f"before_q_max_abs_delta_{key}"] = max(
            abs(a - b) for a, b in zip(first["before_q"][key], second["before_q"][key], strict=True)
        )
    return row


def pair_results(rows, min_steps):
    """Apply the frozen success, cost and old-control criteria to matched pairs."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(row)
    stats = {}
    for condition, subset in groups.items():
        deltas = [row["new_u_saved_steps"] for row in subset if row["new_u_saved_steps"] is not None]
        stats[condition] = {
            "registered_pairs": len(subset), "observed_deltas": len(deltas),
            "mean_saved_steps": mean(deltas) if deltas else None,
            "range_steps": [min(deltas), max(deltas)] if deltas else None,
        }
    layouts = []
    for seed in sorted({row["seed"] for row in rows}):
        subset = [row for row in rows if row["seed"] == seed]
        values = {row["condition"]: row["new_u_saved_steps"] for row in subset}
        paired_mean = (
            mean(values.values()) if set(values) == set(CONDITIONS) and None not in values.values()
            else None
        )
        layouts.append({"seed": seed, "saved_steps": values, "mean_saved_steps": paired_mean})
    layout_means = [
        layout["mean_saved_steps"] for layout in layouts if layout["mean_saved_steps"] is not None
    ]
    deltas = [row["new_u_saved_steps"] for row in rows if row["new_u_saved_steps"] is not None]
    avg = mean(layout_means) if len(layout_means) == 8 else None
    both_complete = len(rows) == 16 and len(layouts) == 8 and all(
        row["new_u_pair_matched"] and row["clean"]["feedback_carry"] and row["clean"]["feedback_reselect"]
        for row in rows
    )
    cost_passed = (
        both_complete and avg is not None and avg >= min_steps
        and all(stats[name]["mean_saved_steps"] >= 0 for name in CONDITIONS)
    )
    rescued = sorted({row["seed"] for row in rows if row["old_u_target_rescue"]})
    reversals = [f"{row['seed']}/{row['condition']}" for row in rows if row["old_u_reverse"]]
    old_complete = len(rows) == 16 and all(row["old_u_pair_verified"] for row in rows)
    # The change in trial value compares both controls at the same entry.
    old_passed = (
        old_complete and all(row["matched_entry"] for row in rows)
        and len(rescued) >= 2 and not reversals
    )
    if cost_passed:
        result = "reselection_valuable_on_retainer" if old_passed else "cost_only_for_fixed_feedback"
    else:
        result = "confirmation_gate_not_met"
    return {
        "disposition": result, "new_u_both_routes_complete": both_complete,
        "new_u_cost_passed": cost_passed, "old_u_panel_complete": old_complete,
        "old_u_control_change_passed": old_passed, "old_u_returning_rescue_seeds": rescued,
        "old_u_reverse_pairs": reversals, "mean_saved_steps": avg,
        "saved_steps_range": [min(deltas), max(deltas)] if deltas else None,
        "layout_mean_range_steps": [min(layout_means), max(layout_means)] if layout_means else None,
        "conditions": stats, "layouts": layouts,
    }


def report(root):
    from geoevo.h3_retainer import audit

    root = root.resolve()
    index = audit(root)
    slots = {row["slot"]: row for row in index["slots"]}
    schedule = [ExperimentRequest(**row) for row in read(root / "confirmation/schedule.json")]
    registration = read(root / "confirmation/registration.json")
    fixture = registration.get("native_passive_settings")
    selection = registration["choices"]
    paths = {path["id"]: path["args"] for path in
             registration["stages"][registration["active_stage"]]["paths"]}
    q_carry, q_reselected = (selection[name] for name in U_NAMES)
    groups = defaultdict(dict)
    for request in schedule:
        # The actual U is a frozen fixed dispatch, separate from the compiled path ID.
        q, u = paths[request.u]
        if q != request.q or q not in (q_carry, q_reselected):
            raise ValueError(f"Unregistered Q in {request.slot}")
        route = "carry" if request.q == q_carry else "reselect"
        group = f"{u}_{route}"
        groups[request.seed, request.condition][group] = selected_case(
            root, request, slots[request.slot], group, u, fixture
        )
    rows = []
    for (seed, condition), members in sorted(groups.items()):
        first = members["indexed_carry"]
        matched = all(matching_entry(root, first, candidate) for candidate in members.values())
        old_carry, old_reselect = members["indexed_carry"], members["indexed_reselect"]
        new_carry, new_reselect = members["feedback_carry"], members["feedback_reselect"]
        old_pair_verified = matching_entry(root, old_carry, old_reselect)
        new_pair_matched = matching_entry(root, new_carry, new_reselect)
        old_timing = old_reselect.get("timing", {})
        old_pushes = old_timing.get("pushes", [])
        miss = old_timing.get("actual_pick_miss_x_m")
        rebounded = any(
            push["phase"] == "u_open" and push["native_unloaded_carrier_m"] < 0.012
            and push["native_unloaded_cube_supported"] for push in old_pushes
        )
        rescue = (
            old_pair_verified and condition == "returning" and old_carry["clean"]
            and not old_reselect["clean"] and not old_reselect["limit_hits"]
            and old_reselect.get("attributable_physical_failure", False)
            and rebounded and miss is not None and miss >= 0.030
        )
        observed = new_carry["steps"] is not None and new_reselect["steps"] is not None
        rows.append({
            "seed": seed, "condition": condition, "matched_entry": matched,
            "new_u_pair_matched": new_pair_matched,
            "clean": {name: case["clean"] for name, case in members.items()},
            "old_u_pair_verified": old_pair_verified, "old_u_target_rescue": rescue,
            "old_u_reverse": old_pair_verified and old_reselect["clean"] and not old_carry["clean"],
            "new_u_saved_steps": new_carry["steps"] - new_reselect["steps"] if observed else None,
            "members": members,
        })
    endpoints = [case for row in rows for case in row["members"].values()]
    failures = [case["slot"] for case in endpoints if not case["clean"]]
    cross_condition = [
        cross_condition_entry(
            root, seed, groups[seed, "retained"]["feedback_reselect"],
            groups[seed, "returning"]["feedback_reselect"],
        )
        for seed in sorted({row["seed"] for row in rows})
    ]
    return {
        "registered_slots": len(schedule), "q_carry": q_carry, "q_reselected": q_reselected,
        "states": dict(Counter(case["state"] for case in endpoints)), "non_clean_slots": failures,
        "group_summary": {
            group: {
                "registered": len(cases), "verified": sum(case["verified"] for case in cases),
                "clean": sum(case["clean"] for case in cases),
                "physical_violation_slots": sum(bool(case["physical_constraints"]) for case in cases),
                "limit_hit_slots": sum(bool(case["limit_hits"]) for case in cases),
            }
            for group, cases in (
                (group, [row["members"][group] for row in rows])
                for group in ("indexed_carry", "indexed_reselect", "feedback_carry", "feedback_reselect")
            )
        },
        "decision": pair_results(rows, registration["criteria"]["minimum_mean_saved_steps"]),
        "pairs": rows, "cross_condition_entries": cross_condition,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = report(args.root)
    if args.output:
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
