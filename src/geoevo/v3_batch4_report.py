"""Read the original batch-four stage results and reconcile the project balance."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from geoevo import button_qualification, open_budget, retainer_p1, retainer_qualification
from geoevo.m3_supplement import read
from geoevo.retainer_qualification_report import _violation

REPO = Path(__file__).resolve().parents[2]
START = REPO / "outputs/v3-batch3/physical-settlement.json"
BATCH_LIMITS = {"physical_launches": 350, "control_steps": 368_200, "worker_seconds": 71_820}
BRANCH_ALLOCATION = {"development": 24, "qualification": 40, "button": 28, "p1": 258}


def _parent(path):
    return (REPO / path).resolve()


def _retainer(root):
    result = retainer_qualification.read_frozen(root, ["report"])
    rows = [row for stage in result["stages"].values() for row in stage["rows"]]
    states = Counter()
    for stage in result["stages"].values():
        states.update(stage["states"])
    states["violation"] = sum(map(_violation, rows))
    states["failed"] = states.pop("valid_failure", 0) - states["violation"]
    states["inflight"] = open_budget.inspect(root)["states"].get("launched_no_terminal", 0)
    decisions = {key: value["status"] for key, value in result["decisions"].items()}
    return result, states, rows, decisions


def _button(root):
    result = button_qualification.report(root)
    rows = [row for stage in result["stages"].values() for row in stage["rows"]]
    decisions = {key: value["status"] for key, value in result["decisions"].items()}
    return result, result["states"], rows, decisions


def _p1(root):
    result = retainer_p1.report(root)
    states = {**result["states"], "violation": result["violation_slots"], "inflight": result["inflight"]}
    states["failed"] = states.pop("valid_failure", 0) - states["violation"]
    return result, states, result["rows"], {"d0_admitted": result["d0_admitted"]}


def build(archives, *, start=START):
    cursor = start.resolve()
    initial = balance = open_budget.closed_project_balance(read(cursor))
    totals, assigned, identities, entries = Counter(), Counter(), {}, []
    pending = dict.fromkeys((kind, root.resolve()) for kind, root in archives)
    while pending:
        eligible = []
        for kind, root in pending:
            config = read(root / "registration.json")
            parent = config.get("parent_settlement")
            if kind == "p1":
                host_admission = config["admission_host"]
                parent = host_admission["qualification_archive"] + "/budget.json"
            if _parent(parent) == cursor:
                eligible.append((kind, root, config))
        if len(eligible) != 1:
            raise ValueError("Supply one continuous sequence of project reservations from the verified parent")
        kind, root, config = eligible[0]
        pending.pop((kind, root))
        if config["project_remaining_at_start"] != balance:
            raise ValueError(f"Opening balance differs from the previous closure: {root}")
        result, states, rows, decisions = {"retainer": _retainer, "button": _button, "p1": _p1}[kind](root)
        usage = result["real_usage"]
        totals.update({key: usage[key] for key in BATCH_LIMITS})
        for row in rows:
            if (identity := row.get("run_id")) is not None:
                receipt = root / row["receipt"]
                binding = {"receipt": str(receipt.resolve()), "registration_id": result["registration_id"]}
                if identities.setdefault(identity, binding) != binding:
                    raise ValueError(f"Original run has conflicting charge or receipt: {identity}")
        closed_path = root / "budget.json"
        closing = read(closed_path) if closed_path.is_file() else None
        expected = {**balance, "physical_launches": balance["physical_launches"] - usage["physical_launches"]}
        if closing is not None:
            balance, cursor = open_budget.closed_project_balance(closing), closed_path
            if (
                balance != expected or closing["registered"] != result["registered"]
                or closing["registration_id"] != result["registration_id"]
                or any(not math.isclose(closing["real_usage"][key], usage[key]) for key in BATCH_LIMITS)
                or states.get("unresolved") or states.get("inflight")
            ):
                raise ValueError(f"Closed budget differs from the original stage receipts: {root}")
        else:
            if pending:
                raise ValueError("A successor cannot reserve capacity before the preceding registration closes")
            balance = expected
        limits = config.get("proposed_limits", config.get("limits"))
        branch = "development" if config.get("development_only") else "qualification" if kind == "retainer" else kind
        assigned[branch] += limits["physical_launches"]
        if assigned[branch] > BRANCH_ALLOCATION[branch]:
            raise ValueError(f"Registered slot allocation exceeds the batch-four branch limit: {branch}")
        unspent = limits["physical_launches"] - usage["physical_launches"]
        entries.append({
            "archive": str(root), "registration": str(root / "registration.json"),
            "registration_id": result["registration_id"], "branch": branch,
            "status": "active" if closing is None else "closed",
            "registration_denominator": result["registered"], "states": dict(states), "decisions": decisions,
            "candidate_sources": [str(path) for path in sorted((root / "programs").glob("*.py"))],
            "task_version": config.get("task_version", config.get("goal")),
            "control_profile": config.get("control_profile"), "scoring_version": config.get("scoring_version"),
            "limits": limits, "real_usage": usage, "released": unspent if closing is not None else 0,
            "outstanding_reservation": unspent if closing is None else 0, "project_remaining": balance,
            "result": result,
        })
    totals["worker_seconds"] = round(totals["worker_seconds"], 6)
    if any(totals[key] > limit for key, limit in BATCH_LIMITS.items()):
        raise ValueError("Observed physical usage exceeds the batch-four limits")
    return {
        "starting_settlement": str(start.resolve()), "starting_balance": initial,
        "registrations": entries, "unique_run_ids": identities,
        "batch_limits": BATCH_LIMITS, "batch_real_usage": dict(totals), "latest_balance": balance,
        "registered_allocation_by_branch": dict(assigned),
        "outstanding_reservation": sum(entry["outstanding_reservation"] for entry in entries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("retainer", "button", "p1"):
        parser.add_argument(f"--{kind}", action="append", type=Path, default=[])
    args = parser.parse_args()
    archives = [(kind, root) for kind in ("retainer", "button", "p1") for root in getattr(args, kind)]
    print(json.dumps(build(archives), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
