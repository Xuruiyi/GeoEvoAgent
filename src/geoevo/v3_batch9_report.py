"""Reconcile the ninth-batch native development face with its closed parent."""

import argparse
from collections import Counter
import json
from pathlib import Path

from geoevo import eccentric_directional_study, native_successor, open_budget
from geoevo.m3_supplement import read

BATCH = Path("outputs/v3-batch9")


def report(batch):
    batch = batch.resolve()
    parent = read(batch / "parent-readback.json")
    delegation = read(batch / "operator-delegation.json")
    opening = parent["project_balance_after_actual"]
    original_budget = Path(parent["latest_closed_settlement"])
    if (len(parent["registrations"]) != 7 or len(parent["unique_run_ids"]) != 30
            or parent["original_denominator"] != 34 or parent["active_reservations"]
            or open_budget.closed_project_balance(read(original_budget)) != opening
            or Path(delegation["parent_settlement"]) != original_budget
            or delegation["project_remaining_at_start"] != opening):
        raise ValueError("The delegation must inherit the seven reconciled eighth-batch registrations")
    caps = delegation["batch_limits"]
    usage = Counter(dict.fromkeys(caps, 0))
    released = Counter(dict.fromkeys(caps, 0))
    states = Counter(dict.fromkeys(eccentric_directional_study.STATES, 0))
    runs, layouts, registrations = {}, set(), []
    latest, balance = original_budget, opening
    for face in (1, 2):
        archive = batch / f"docking-development-{face}"
        if not (archive / open_budget.CONFIG).is_file():
            continue
        result = eccentric_directional_study.report(archive)
        budget = read(archive / "budget.json")
        registration = read(archive / "registration.json")
        approval = read(archive / "authorization.json")
        if (budget != native_successor._closure(archive, registration, result)
                or approval["approval_ref"] != delegation["approval_ref"]
                or Path(registration["parent_settlement"]) != latest
                or registration["project_remaining_at_start"] != balance):
            raise ValueError("New native settlement differs from its approval, parent or original rows")
        current_runs = {row["run_id"]: row["receipt"] for row in result["rows"] if row.get("run_id")}
        current_layouts = {row["assignment"]["seed"] for row in result["rows"] if row.get("run_id")}
        if (len(current_runs) != budget["native_runs"]
                or current_runs.keys() & (runs.keys() | parent["unique_run_ids"].keys())
                or current_layouts & layouts):
            raise ValueError("A ninth-batch run or development layout was reused")
        runs.update(current_runs)
        layouts.update(current_layouts)
        states.update(result["states"])
        usage.update(budget["real_usage"])
        released.update(budget["released_allocation"])
        latest, balance = archive / "budget.json", budget["project_remaining"]
        registrations.append(budget)
    if not registrations:
        raise ValueError("Missing a closed native development face")
    usage["worker_seconds"] = round(usage["worker_seconds"], 6)
    released["worker_seconds"] = round(released["worker_seconds"], 6)
    partitions = read(batch / "layout-exclusions.json")
    if (layouts != set(partitions["batch9_seen_seeds"])
            or layouts.intersection(partitions["excluded_seeds"])
            or not layouts.issubset(partitions["future_batches_exclude"])):
        raise ValueError("The ninth-batch layout index differs from its actual exposure")
    if any(usage[key] > amount for key, amount in caps.items()):
        raise ValueError("The ninth batch exceeds a delegated cap")
    denominator = sum(states.values())
    return {
        "opening_balance": opening, "latest_closed_settlement": str(latest),
        "project_remaining": balance, "original_denominator": denominator,
        "states": dict(states), "native_run_receipts": runs, "batch9_seen_seeds": sorted(layouts),
        "decision": registrations[-1]["decision"], "approval_ref": delegation["approval_ref"],
        "registrations": registrations,
        "batch_usage": dict(usage), "released_reservation": dict(released),
        "batch_remaining": {key: limit - usage[key] for key, limit in caps.items()},
        "never_reserved_physical_slots": caps["physical_launches"] - denominator,
        "inflight": sum(row["inflight"] for row in registrations),
        "unresolved": sum(row["unresolved"] for row in registrations),
        "outstanding_reservation": sum(row["outstanding_reservation"] for row in registrations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    print(json.dumps(report(parser.parse_args().batch), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
