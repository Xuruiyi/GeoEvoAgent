"""Score eccentric payload runs and compare the registered matched cells."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cap_harness.artifacts import atomic_json
from geoevo import eccentric_policy as policy
from geoevo import eccentric_task as task
from geoevo import open_budget
from geoevo.actor_batch import _write
from geoevo.comparison_evidence import action_comparison, compare_registered, endpoint, match_entry
from geoevo.decision_window_program import receipt_index
from geoevo.eccentric_pilot import PHASES, ROOT, phase_requests
from geoevo.m3_supplement import read
from geoevo.open_actor import batch_status as actor_status
from geoevo.open_actor_ledger import lock as actor_lock
from geoevo.open_pilot import _stage_lock


def _check_stable_ticks(host, steps):
    """Rebuild the final uninterrupted placement interval from native control samples."""
    samples = host["samples"]
    if len(samples) != steps:
        raise ValueError("Incomplete native placement samples")
    columns = host["sample_columns"]
    lift = host["lift_native"]
    ticks = 0
    for index, values in enumerate(samples, 1):
        row = dict(zip(columns, values, strict=True))
        if row["step"] != index:
            raise ValueError("Out-of-sequence native placement samples")
        centered = all(abs(row[axis] - target) <= limit for axis, target, limit in
                       zip(("x_m", "y_m"), host["pad_xy_m"], task.PLACEMENT_XY_M, strict=True))
        stable = (lift is not None and index >= lift[0] and row["on_pad"] and not row["hand_contact"]
                  and centered and row["tilt_rad"] <= task.PLACEMENT_PITCH_RAD
                  and row["speed_mps"] <= task.PLACEMENT_SPEED_MPS)
        ticks = ticks + 1 if stable else 0
    if ticks != host["stable_ticks"]:
        raise ValueError("Native placement duration differs from recorded terminal")


def _score(run, pair, receipt):
    host = pair["host_evaluation"]["final"]
    if host["condition"] != receipt["condition"] or host["mass_kg"] != task.MASS_KG:
        raise ValueError(f"Native task assignment differs from registration: {run}")
    sign = -1 if receipt["condition"] == task.CONDITIONS[0] else 1
    if not np.allclose(host["com_body_m"], (sign * task.COM_OFFSET_M, 0, 0), atol=1e-9, rtol=0):
        raise ValueError(f"Native center of mass differs from registration: {run}")
    endpoint_success = (
        host["lift_native"] is not None and host["stable_ticks"] >= task.PLACEMENT_TICKS
        and host["hand_clear"] and not host["physical_violations"]
    )
    if endpoint_success != pair["host_evaluation"]["endpoint_success"]:
        raise ValueError(f"Native terminal fails declared scoring rule: {run}")
    _check_stable_ticks(host, receipt["steps_executed"])
    if not set(host["physical_violations"]) <= set(pair["constraints"]):
        raise ValueError(f"Native integration constraints are missing from terminal: {run}")
    diag = pair.get("public_policy_diagnostics") or {}
    readouts = []
    margin = policy.DECISION_THRESHOLD_M + policy.READOUT_FLOOR_M
    for row in diag.get("readouts", []):
        time = row["timestamp_s"]
        event = next((e for e in reversed(host["contact_events"]) if e["simulator_s"] <= time + 1e-8), None)
        value = row["response_m"]
        readouts.append({
            **row, "native_contact_state": event,
            "reliable_at_registered_floor": row["valid"] and value is not None and abs(value) >= margin,
        })
    first = next((row for row in readouts if row["reliable_at_registered_floor"]), None)
    first_bilateral = next((row for row in host["contact_events"] if row["bilateral"]), None)
    released_support = next((row for row in host["contact_events"]
                             if not row["supported"] and row["bilateral"]), None)
    return {
        "scoring_version": task.VERSION, "public_readouts": readouts, "first_reliable_readout": first,
        "first_native_bilateral": first_bilateral, "first_native_supported_lift_end": released_support,
        "public_grasps": diag.get("grasps", []), "public_waypoints": diag.get("waypoints", []),
        "native_lift": host["lift_native"], "stable_ticks": host["stable_ticks"],
        "hand_clear": host["hand_clear"], "pad_contact": host["pad_contact"],
        "native_endpoint": host["beam_world_m"], "public_entry": str(run / pair["public_entry_frames"]),
        "control_period_s": host["control_period_s"], "integrator_period_s": host["integrator_period_s"],
        "native_physical_violations": host["physical_violations"], "native_contact_events": host["contact_events"],
    }


def _matched(key, _left, _right, left, right):
    if (left["seed"], left["condition"], left["repeat"]) != tuple(key) or (
        right["seed"], right["condition"], right["repeat"]
    ) != tuple(key):
        raise ValueError(f"Native identity disagrees with registered pairing: {key}")
    checks = match_entry(left, right, before_q=True)
    return {**checks, "actions": action_comparison(left, right) if checks["matched"] else None}


def _state(row):
    if not row["verified"]:
        return ("program_limit" if row["state"] == "terminal_failure" and row["constraint"]
                else "worker_failure")
    if row["native_physical_violations"]:
        return "physical_violation"
    if row["constraint"]:
        return "program_limit"
    if row["success"]:
        return "success"
    if row["failed_phase"]:
        return "control_failure"
    return "program_error" if row["termination"] == "program_error" else "physical_failure"


def panel(root, phase, state):
    directory, requests = phase_requests(root, phase)
    slots, roles = [], defaultdict(dict)
    keys = []
    for request in requests:
        case = directory / request.slot
        key = (request.seed, request.condition, request.repeat)
        if key not in keys:
            keys.append(key)
        roles.setdefault(request.u, {})
        rel = case.relative_to(root).as_posix()
        found = [(path, entry) for path, entry in state["cases"].items()
                 if path.startswith(f"eccentric/{phase}/") and Path(path).name == request.slot
                 and entry["state"] != "unsubmitted"]
        if len(found) > 1:
            raise ValueError(f"More than one physical version claims the same scheduled cell: {request.slot}")
        rel, marked = found[0] if found else (rel, {})
        case_dir = (root / rel).parent
        row = {"case": rel, **asdict(request), "state": marked.get("state", "not_started")}
        if marked.get("receipt"):
            row["policy_revision"] = case_dir.name if case_dir.name != phase else "public-v1"
            route = {"q": request.q, "low": request.u, "threshold": None}
            # Cross panel uses unique frozen filenames that encode Q and U.
            if phase == "cross":
                route["low"] = request.u.split("-", 1)[1]
            scored = endpoint(
                root / marked["receipt"], assignment=asdict(request), route=route,
                program=case_dir / "frozen-source" / f"{request.u}.py", score=_score,
            )
            roles[request.u][key] = scored
            row.update(native=scored, state=_state(scored))
        slots.append(row)
    return {
        "denominator": len(slots), "states": dict(Counter(row["state"] for row in slots)), "slots": slots,
        "paired_full_request": compare_registered(keys, roles, check_pair=_matched),
    }


def batch_report(root):
    state = open_budget.inspect(root)
    panels = {phase: panel(root, phase, state) for phase in PHASES}
    files = receipt_index(root, state)
    scored = {row["case"] for panel in panels.values() for row in panel["slots"] if "native" in row}
    physical_cases = {entry["case"] for entry in files if entry["allocation"] in PHASES and entry["receipt"]}
    if scored != physical_cases:
        raise ValueError("Eccentric terminal receipts do not match the registered panels")
    for entry in files:
        if entry["run"]:
            entry["native_records"].extend(
                str(Path(entry["run"]) / name) for name in ("run.json", "source/program.py", "source/program-result.json")
                if (root / entry["run"] / name).is_file()
            )
    return {"physical": state, "panels": panels, "receipt_index": files}


def _settlement(root, report, disposition):
    """Rebuild the zero-actor branch settlement after terminal reconciliation."""
    if root.resolve() / "disposition.json" != disposition.resolve():
        raise ValueError("Write the recorded branch decision next to the batch ledger")
    decisions = read(disposition)
    config = read(root / open_budget.CONFIG)
    physical = report["physical"]
    actor = actor_status(root / "actor-ledger-registration.json")
    seen = [row for row in report["receipt_index"] if row["state"] == "terminal"]
    if (
        physical["unresolved_attempts"] or len(seen) != physical["physical_launches"]
        or any(actor["total_upper"].values()) or actor["bound_violations"]
        or any(row.get("submitted", 0) for row in actor["allocations"].values())
        or decisions["closed"] is not True or decisions["activated_experimental_branches"]
    ):
        raise ValueError("Batch has unsettled exposure or active experimental conditions")
    if decisions["physical"]["decision"] == "close_on_shared_development_coverage":
        pairs = report["panels"]["diagnostics"]["paired_full_request"]["comparisons"]["reference_vs_strong"]["pairs"]
        observed = [row for row in pairs if row["candidate"] or row["control"]]
        layouts = defaultdict(set)
        for row in observed:
            seed, condition, repeat = row["assignment"]
            if (row["state"] != "paired" or row["whole_request_steps_saved"] != 0
                    or row["actions"]["equivalence"] != "whole_request"
                    or not row["actions"]["same_timing_and_step_status"]):
                raise ValueError("Diagnostic evidence does not support the declared shared coverage")
            layouts[seed, repeat].add(condition)
        if not layouts or any(conditions != set(task.CONDITIONS) for conditions in layouts.values()):
            raise ValueError("Shared coverage requires both conditions at a matched layout")
    project = dict(config["project_remaining_at_start"])
    project["physical_launches"] -= physical["physical_launches"]
    limits = config["limits"]
    panels = {name: {key: panel[key] for key in ("denominator", "states")}
              for name, panel in report["panels"].items()}
    result = {
        "id": config["id"], "status": "closed", "parent_budget": config["parent_budget"],
        "limits": limits, "physical_launches": physical["physical_launches"],
        "physical_native_resets": physical["resets_with_receipt"],
        "experiment_actor_entries": 0, "probes": 0, "experimental_tokens": {"input": 0, "output": 0},
        "inflight_attempts": 0, "unresolved_attempts": 0, "facility_recovery_pending": 0,
        "unresolved_upper": dict.fromkeys(limits, 0), "closed_unused_slots":
        limits["physical_launches"] - physical["physical_launches"],
        "released_batch_authority": {**limits, "physical_launches":
                                     limits["physical_launches"] - physical["physical_launches"]},
        "project_remaining_at_start": config["project_remaining_at_start"],
        "project_remaining": project, "project_remaining_uncommitted": project,
        "panels": panels, "allocations": physical["allocations"],
        "cost": {key: round(value, 6) for key, value in physical["observed_cost"].items()},
        "conditional_cost_panel": {"limit": config["exclusive_cost_allocation"], "started": 0, "state": "not_triggered"},
        "actor_allocations": actor["allocations"], "disposition": disposition.name,
        "receipt_index": "receipt-index.json", "checkpoint": "checkpoint.md",
    }
    return result


def settle(root, report, disposition):
    """Commit the zero-actor decision under the physical and model admission locks."""
    path = root / "budget.json"
    with _stage_lock(root), actor_lock(root / "actor-ledger-registration.json"), open_budget._lock(root):
        if report["physical"] != open_budget.inspect(root):
            raise ValueError("Physical dispatch changed since the supplied report")
        result = _settlement(root, report, disposition)
        if path.exists() and read(path).get("status") != "active":
            if read(path) != result:
                raise ValueError("Rebuilt settlement differs from the closed batch")
        else:
            _write(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--settlement-decision", type=Path)
    parser.add_argument("--report-file", type=Path, help="Write a separate review of a closed batch")
    args = parser.parse_args()
    if args.report_file and (args.settlement_decision or args.report_file.resolve().is_relative_to(args.root.resolve())):
        parser.error("Write the separate review outside the batch and omit --settlement-decision")
    budget = args.root / "budget.json"
    result = batch_report(args.root)
    with _stage_lock(args.root):
        if budget.is_file() and read(budget).get("status") == "closed":
            rebuilt = _settlement(args.root, result, args.root / "disposition.json")
            if rebuilt != read(budget) or result["receipt_index"] != read(args.root / "receipt-index.json"):
                raise ValueError("Rebuilt settlement or receipt index differs from the closed batch")
            if args.report_file:
                atomic_json(args.report_file, result)
        elif args.report_file:
            parser.error("--report-file requires a closed batch")
        else:
            atomic_json(args.root / "eccentric-quality.json", result)
            atomic_json(args.root / "receipt-index.json", result["receipt_index"])
    if args.settlement_decision is not None:
        settle(args.root, result, args.settlement_decision)
    print({phase: report["states"] for phase, report in result["panels"].items()})


if __name__ == "__main__":
    main()
