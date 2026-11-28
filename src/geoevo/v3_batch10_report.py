"""Read V3 batch 10's registered denominators and approval dependencies."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from geoevo import open_budget
from geoevo.m3_supplement import read
from geoevo.v3_batch10_study import (
    BATCH,
    OPENING_DELEGATION,
    ancestry,
    delegation,
    frozen_report,
    latest_delegation,
    report,
)

ROUTE_EVIDENCE = "outputs/v3-batch9/route/result.md"
HISTORICAL_D1 = "outputs/v3-batch9/source-final/next-authorization-terms.json"


def summarize(batch=BATCH, *, frozen=False):
    """Reconcile actual resources, reservations, originals, and contingent admissions."""
    batch = batch.resolve()
    parent, usage, allocations, seen, active = ancestry(batch)
    opening = delegation(batch, OPENING_DELEGATION)
    authority = delegation(batch, latest_delegation(batch))
    branches = {branch: {"limit": limit, "registered": 0, "actual": 0, "unregistered": limit}
                for branch, limit in (opening["branch_limits"] | authority["branch_limits"]).items()}
    registrations, runs, observed = [], set(), set()
    total_states = Counter(dict.fromkeys(("compliant", "failed", "violation", "not_started",
                                          "inflight", "unresolved"), 0))
    released = Counter(dict.fromkeys(opening["batch_limits"], 0))
    for registration in sorted(batch.glob("*/registration.json"), key=lambda path: read(path)["sequence"]):
        root = registration.parent
        config = read(registration)
        branch = config["branch"]
        budget = root / "budget.json"
        if not budget.is_file():
            continue
        closed = read(budget)
        evidence = frozen_report(root) if frozen else read(root / "report.json")
        if (closed["states"] != evidence["states"] or closed["registered"] != len(evidence["rows"])
                or sum(closed["states"].values()) != closed["registered"]):
            raise ValueError(f"Original denominator mismatch in {root}")
        started = {row["run_id"] for row in evidence["rows"] if row.get("run_id")}
        if runs.intersection(started) or len(started) != closed["native_runs"]:
            raise ValueError("A native launch appears in more than one physical slot")
        runs.update(started)
        observed.update(row["assignment"]["seed"] for row in evidence["rows"]
                        if row.get("run") and (Path(row["run"]) / "episode/reset.json").is_file())
        released.update(closed["released_allocation"])
        total_states.update(closed["states"])
        registrations.append({"archive": str(root), "approval_ref": read(root / "authorization.json")["approval_ref"],
                              **closed})
        branches[branch]["registered"] += closed["registered"]
        branches[branch]["actual"] += closed["real_usage"]["physical_launches"]
        branches[branch]["unregistered"] -= closed["registered"]
        branches[branch]["decision"] = closed["decision"]
    active_state = report(active) if active else None
    remaining = {key: limit - usage[key] for key, limit in opening["batch_limits"].items()}
    local_audit = batch / "supplement-route" / "local-route-audit.json"
    return {
        "parent_balance_at_open": opening["project_remaining_at_start"],
        "latest_closed_settlement": str(parent),
        "project_remaining": open_budget.closed_project_balance(read(parent)),
        "registrations": registrations, "states": dict(total_states), "physical_run_ids": sorted(runs),
        "control_cost": dict(usage), "released": dict(released), "batch_remaining": remaining,
        "branch_authority": branches, "registered_layouts": sorted(seen),
        "observed_layouts": sorted(observed), "committed_slots": dict(allocations),
        "active": (None if active_state is None else
                   {"archive": str(active), "states": active_state["states"], "limits": read(active / "registration.json")["limits"],
                    "physical": active_state["physical"]}),
        "route_dependency": {"eligible": False,
                             "last_review": str(local_audit) if local_audit.is_file() else ROUTE_EVIDENCE,
                             "new_model_entries": 0},
    }


def research_gates(batch, totals):
    """Resolve independent research gates while retaining the historical approvals by identity."""
    from geoevo.v3_batch10_sampling import formal_decision

    pilot = []
    for block in (1, 2):
        target = batch / f"pilot-target-{block}"
        if not (target / "budget.json").is_file():
            continue
        result = read(target / "report.json")
        replacement = batch / f"pilot-replacement-{block}" / "budget.json"
        pilot.append({"id": block, "decision": result["decision"], "arms": result["evaluation"]["arms"],
                      "replacement_candidates": len(read(target / "replacement-actions.json")["selected"]),
                      "replacement": read(replacement)["decision"] if replacement.is_file() else "not_started"})
    sampling = []
    for block in (1, 2, 3):
        root = batch / f"sampling-{block}-target"
        if not (root / "budget.json").is_file():
            continue
        result = read(root / "report.json")
        confirmation = read(batch / f"sampling-{block}-confirmation" / "budget.json")
        replacement = batch / f"sampling-{block}-replacement" / "report.json"
        sampling.append({"id": block, **result["evaluation"]["formal_input"],
                         "confirmed": confirmation["decision"] == "sampling_confirmation_passed",
                         "attributed": (replacement.is_file() and read(replacement)["evaluation"]["attributed"])})
    d0 = formal_decision(sampling)
    reference = next((row for row in reversed(totals["registrations"])
                      if row["partition"] in ("target-reference", "target-reference-supplement",
                                              "target-reference-arbitration")), {})
    current = next((row for row in reversed(totals["registrations"])
                    if row["partition"] in ("current-d1-reference", "current-d1-reference-supplement")), {})
    available = [row["archive"] for row in totals["registrations"]
                 if row["decision"] == "source_confirmation_passed"]
    return {
        "new_d0": {"research_gate": d0, "sampling_blocks": sampling, "start": "separate_approval_and_bounded_aspire",
                   "pilot_reference": reference.get("decision", "not_started"),
                   "pilot_reference_archive": reference.get("archive"),
                   "pilot_blocks": pilot,
                   "first_command": ".venv-robosuite/bin/python -m geoevo.v3_batch10_report --gates"},
        "original_retainer_d0": {"research_gate": "original_qualification_and_native_p1_pending",
                                  "original_terms": HISTORICAL_D1},
        "current_d1": {"host_work_order_gap": "confirmed_in_current_frozen_library",
                       "host_reference": current.get("decision", "not_started"),
                       "host_reference_archive": current.get("archive"),
                       "independent_confirmed_source_candidates": available,
                       "eligible_for_complete_new_task": False, "bounded_route": False,
                       "first_command": ".venv-robosuite/bin/python -m geoevo.v3_batch10_d1 --preflight"},
        "historical_d1": {"host_reference": "66501_and_66502_complete",
                          "reserved_targets": [66611, 66612], "original_terms": HISTORICAL_D1},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--gates", action="store_true")
    options = parser.parse_args()
    result = summarize(options.batch, frozen=options.frozen)
    if options.gates:
        result["research_gates"] = research_gates(options.batch.resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
