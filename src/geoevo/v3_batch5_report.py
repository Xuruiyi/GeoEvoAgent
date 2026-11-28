"""Reconcile fifth-batch registrations and costs from the existing execution journals."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from geoevo import (
    button_qualification,
    d0_study,
    first_program_worker,
    native_successor,
    open_budget,
)
from geoevo.d0_preflight import _ints
from geoevo.m3_supplement import read
from geoevo.open_actor_ledger import PROJECT_FIELDS
from geoevo.retainer_qualification_report import _violation, disposition
from geoevo.v3_batch4_report import _button, _p1, _retainer

BATCH = Path("outputs/v3-batch5")
STATES = ("compliant", "failed", "violation", "not_started", "inflight", "unresolved")
BRANCHES = {"retainer-development-1": 8, "retainer-development-2": 8, "retainer-qualification": 40,
            "button": 28, "reference": 6, "promotion": 14, "p1": 258, "d1": 8, "d0": 1308}
PHYSICAL_COST = {"control_steps": "steps_executed", "worker_seconds": "wall_s"}
BASE_LIMITS = {"physical_launches": 1678, "control_steps": 1_829_000, "worker_seconds": 350_700,
               "experiment_actor_entries": 104, "input": 5_200_000, "output": 1_040_000}


def _states(branch, root, registered):
    if branch in ("reference", "promotion", "retainer-development", "retainer-short"):
        result = native_successor.read_frozen(root)
        decisions = {"successor": result["decision"]}
        states = result["states"]
    elif branch == "d1":
        result = first_program_worker.report(root)
        first = [row["first"] for row in result["requests"].values()]
        states = Counter("violation" if _violation(row["execution"] or {}) else {
            "success": "compliant", "generation_pending": "unresolved", "execution_pending": "unresolved",
            "not_started": "not_started",
        }.get(row["state"], "failed") for row in first)
        decisions = {"first_states": result["first_states"]}
    elif branch == "d0":
        result = d0_study.report(root)
        dispositions = Counter(
            "violation" if _violation(row) else disposition(row)
            for stage in result["stages"].values() for row in stage["rows"] if disposition(row) != "not_started"
        )
        dispositions["not_started"] = registered - sum(dispositions.values())
        states = dispositions
        decisions = {stage: data["primary_effect"] for stage, data in result["stages"].items()}
    else:
        event = {"button": _button, "button-development": _button, "p1": _p1}.get(branch, _retainer)
        result, states, _, decisions = event(root)
    counts = {state: states.get(state, 0) for state in STATES}
    counts["failed"] += states.get("valid_failure", 0) + states.get("limit", 0)
    if sum(counts.values()) > registered:
        # Some staged reports count currently running attempts among unresolved.
        counts["unresolved"] -= sum(counts.values()) - registered
    if branch != "button" and button_qualification._dispatch_in_progress(root):
        counts["inflight"] += counts["unresolved"]
        counts["unresolved"] = 0
    if sum(counts.values()) != registered or min(counts.values()) < 0:
        raise ValueError(f"Slot states do not reconcile with the original denominator: {root}")
    return result, decisions, counts


def reconcile(archives, *, batch=BATCH, branches=BRANCHES, base_limits=BASE_LIMITS, state_branches=None):
    """Read once per registration and count repeated references by original run identity."""
    authorization = read(batch / "operator-delegation.json")
    parts = read(batch / "layout-exclusions.json")
    parent_report = read(batch / "parent-readback.json")
    parent = Path(authorization["parent_settlement"]).resolve()
    initial = open_budget.closed_project_balance(read(parent))
    parent_balance = parent_report.get("latest_balance", parent_report.get("project_balance_after_actual"))
    parent_reserved = parent_report.get("outstanding_reservation", sum(parent_report.get("active_reservations", {}).values()))
    if (initial != authorization["project_remaining_at_start"] or initial != parent_balance or parent_reserved):
        raise ValueError("The parent settlement and native readback do not reconcile")
    previous_runs = set(parent_report["unique_run_ids"])
    balance = initial.copy()
    entries, run_ids = [], {}
    limits_used, totals, held = Counter(), Counter(dict.fromkeys(base_limits, 0)), Counter()
    supervisor_overhead = 0.
    seen = set()
    for branch, archive in archives:
        state_branch = (state_branches or {}).get(branch, branch)
        root = archive.resolve()
        if root in seen:
            continue
        seen.add(root)
        config = read(root / "registration.json")
        approval = read(root / "authorization.json")
        journal = read(root / open_budget.CONFIG)
        if (journal["evidence_class"] != "native" or authorization["approval_ref"] not in approval["approval_ref"]
                or journal["project_remaining_at_start"] != balance or any(held.values())):
            raise ValueError(f"A new reservation requires the operator delegation and latest closed balance: {root}")
        parent_path = config.get("parent_settlement")
        if branch == "p1" and parent_path is None:
            parent_path = Path(config["admission_host"]["qualification_archive"]) / "budget.json"
        if Path(parent_path).resolve() != parent:
            raise ValueError(f"Registration does not inherit the previous closed path: {root}")
        lower, upper = parts["batch_partition_intervals"][branch]
        planned = config.get("layouts", config.get("requests", config.get("blocks", config.get("plan", {}))))
        in_scope = {seed for seed in _ints(planned) if lower <= seed <= upper}
        if not in_scope or in_scope.intersection(parts["excluded_seeds"]):
            raise ValueError(f"No independent layout belongs to the assigned partition: {root}")
        registered = sum(journal["physical_allocation"].values())
        limits_used[branch] += registered
        if limits_used[branch] > branches[branch]:
            raise ValueError(f"Registered denominator exceeds the branch ceiling: {branch}")
        result, decisions, counts = _states(state_branch, root, registered)
        physical = open_budget.inspect(root)
        actual = {"physical_launches": physical["physical_launches"],
                  **{field: physical["observed_cost"][key] for field, key in PHYSICAL_COST.items()}}
        closing = root / "budget.json"
        close = read(closing) if closing.is_file() else None
        closed = close is not None and close["status"] == "closed"
        worker_time = None
        if (state_branch in ("reference", "promotion", "retainer-development", "retainer-short")
                and (not closed or "worker_time" in close)):
            timing = native_successor.worker_time(root, result)
            if timing["supervisor_overhead_s"]:
                worker_time = timing
                actual["worker_seconds"] = timing["worker_seconds"]
                supervisor_overhead += timing["supervisor_overhead_s"]
        for case, row in physical["cases"].items():
            if row["run"] is None:
                continue
            assignment = read(root / case / "request.json")
            if not lower <= assignment["seed"] <= upper:
                raise ValueError(f"Launched layout is outside the registered scope: {root / case}")
            identity = Path(row["run"]).name
            path = str(root / row["run"])
            if identity in previous_runs or run_ids.setdefault(identity, path) != path:
                raise ValueError(f"Original run admitted as a new independent launch: {identity}")
        actor = result.get("provider") or {}
        actual.update({key: actor.get("measured", {}).get(channel, 0) for channel, key in PROJECT_FIELDS.items()})
        recorded_usage = (close or {}).get("real_usage", {})
        actual.update({key: recorded_usage.get(key, 0) for key in base_limits if key not in actual})
        balance = {key: value - actual.get(key, 0) for key, value in balance.items()}
        totals.update(actual)
        registered_limits = {**journal["limits"], **config.get("limits", {}), **config.get("proposed_limits", {})}
        limit = {key: registered_limits.get(key, 0) for key in base_limits}
        configured_actor = config.get("actor")
        if configured_actor:
            limit.update(experiment_actor_entries=configured_actor["max_calls"], input=configured_actor["max_model_input"],
                         output=configured_actor["max_model_output"])
        if any(actual[key] > limit[key] for key in limit):
            raise ValueError(f"A registration exceeds its original limit: {root}")
        unspent = {key: limit[key] - actual[key] for key in base_limits}
        if closed:
            if (open_budget.closed_project_balance(close) != balance or physical["unresolved_attempts"]
                    or close.get("worker_time") != worker_time or counts["inflight"] or counts["unresolved"]
                    or any(not isclose(
                        close.get("real_usage", actual).get(key, 0), actual[key]) for key in base_limits)):
                raise ValueError(f"Native receipts disagree with the closed balance: {root}")
            parent = closing
        else:
            held.update(unspent)
        entries.append({"branch": branch, "registration": str(root / "registration.json"), "archive": str(root),
                        "approval_ref": approval["approval_ref"], "parent_settlement": str(Path(parent_path).resolve()),
                        "denominator": registered, "states": counts, "decisions": decisions,
                        "status": "closed" if closed else "active", "limits": limit, "usage": actual,
                        **({"worker_time": worker_time} if worker_time else {}),
                        "released": unspent if closed else dict.fromkeys(base_limits, 0),
                        "reserved": dict.fromkeys(base_limits, 0) if closed else unspent,
                        "pending_cases": {key: row for key, row in physical["cases"].items() if row["state"] not in (
                            "terminal", "unsubmitted")}, "project_balance_after_actual": balance})
    headroom = {key: limit - totals[key] - held[key] for key, limit in base_limits.items()}
    if any(value < 0 for value in headroom.values()) or any(held[key] > balance[key] for key in balance):
        raise ValueError("Observed usage and active reservations exceed the batch or project ceiling")
    totals["worker_seconds"] = round(totals["worker_seconds"], 6)
    return {"starting_balance": initial, "prior_native_runs_reused_without_new_charge": len(previous_runs),
            "registrations": entries, "batch_usage": dict(totals), "batch_available_unreserved": headroom,
            **({"supervisor_overhead_s": round(supervisor_overhead, 6)} if supervisor_overhead else {}),
            "latest_closed_settlement": str(parent), "project_balance_after_actual": balance,
            "active_reservations": dict(held), "unique_run_ids": run_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--registration", nargs=2, action="append", default=[], metavar=("BRANCH", "ARCHIVE"))
    args = parser.parse_args()
    archives = [(branch, Path(path)) for branch, path in args.registration]
    print(json.dumps(reconcile(archives, batch=args.batch), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
