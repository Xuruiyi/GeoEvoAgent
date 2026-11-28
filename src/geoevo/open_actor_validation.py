"""Verify a licensed local provider with two fixed public model submissions."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import open_actor, open_budget
from geoevo import open_actor_ledger as ledger
from geoevo import open_actor_provider as provider
from geoevo.alignment_study import freeze_json
from geoevo.m3_supplement import read
from geoevo.open_pilot import _stage_lock
from geoevo.v3_batch5_downstream import route_review

SCOPE = ledger.ROUTE_VALIDATION
PROMPTS = {
    "normal": "Return a Python function called answer with no arguments that returns 2 + 3. "
              "Return only the source in the source field.",
    "disconnect": "Return a Python function called answer with no arguments that returns 5 + 7. "
                  "Return only the source in the source field.",
}


def prepare(root, route, parent, registration_id):
    """Bind the exact local runtime and public prompts without submitting or reserving."""
    review = route_review(route)
    if review["state"] != "bound" or review["cost_scope"] != "local":
        raise ValueError("Route validation requires a bound local zero-additional-charge provider")
    record = read(route)
    runtime = record.get("runtime")
    if not isinstance(runtime, str) or not runtime.strip():
        raise ValueError("Identify the installed provider runtime and version")
    actor = {**read(open_actor.DEFAULT_CONFIG), **record["actor"], "backend": provider.BOUNDED,
             "batch_ledger": str(root.resolve() / "actor-ledger.json"), "batch_allocation": SCOPE,
             **{field: provider.VALIDATION_LIMITS[key] for key, field in ledger.LIMIT_FIELDS.items()}}
    open_actor.validate_config(actor, slots=len(PROMPTS))
    parent = parent.resolve()
    balance = open_budget.closed_project_balance(read(parent))
    config = {"kind": SCOPE, "id": registration_id, "runtime": runtime, "route": review, "actor": actor,
              "parent_settlement": str(parent), "prompts": PROMPTS, "data_scope": "fixed_public_prompts"}
    with _stage_lock(root):
        freeze_json(root / "registration.json", config)
    return {"registration": config, "parent_balance": balance, "reserved": 0}


def _approval(config, approval):
    if (approval.get("registration") != config or config["prompts"] != PROMPTS
            or any(not isinstance(approval.get(key), str) or not approval[key].strip()
                   for key in ("approved_by", "approval_ref"))):
        raise ValueError("Route validation requires approval of the frozen local provider and public prompts")


def authorize(root, approval_path):
    with _stage_lock(root):
        open_budget.require_open(root)
        config = read(root / "registration.json")
        approval = read(approval_path)
        _approval(config, approval)
        parent = Path(config["parent_settlement"])
        balance = open_budget.closed_project_balance(read(parent))
        limits = provider.VALIDATION_LIMITS
        remaining = {key: balance[field] for key, field in ledger.PROJECT_FIELDS.items()}
        if any(remaining[key] < limits[key] for key in provider.CHANNELS):
            raise ValueError("The latest project balance cannot cover the route-validation allocation")
        freeze_json(root / "actor-ledger.json", {
            "schema": 1, "scope": SCOPE, "allocations": {SCOPE: limits}, "limits": limits,
            "journals": {SCOPE: "."}, "parent_budget": str(parent), "project_remaining_at_start": remaining,
        })
        check = open_actor.capabilities(root)
        if not check["admitted"]:
            return {"state": "provider_blocked", "capabilities": check, "reserved": 0}
        for slot, prompt in PROMPTS.items():
            open_actor.register(root, slot, prompt, block=slot, arm="public", kind=SCOPE)
        freeze_json(root / "authorization.json", approval)
        freeze_json(root / "provider-capabilities.json", check)
        freeze_json(root / "budget.json", {"status": "active", "limits": limits})
        return {"state": "authorized", "approval_ref": approval["approval_ref"], "reserved": limits}


def advance(root, slot):
    with _stage_lock(root):
        config = read(root / "registration.json")
        _approval(config, read(root / "authorization.json"))
        path = open_actor.register(root, slot, PROMPTS[slot], block=slot, arm="public", kind=SCOPE)
        if (path / "dispatch.json").is_file():
            return open_actor.reconcile(root, slot)
        return open_actor.dispatch_ready(root, workers=1, blocks=[slot])


def settle(root, *, reason=None):
    with _stage_lock(root), ledger.lock(root / "actor-ledger.json"):
        current = read(root / "budget.json")
        if current["status"] == "closed":
            return current
        config = read(root / "registration.json")
        approval = read(root / "authorization.json")
        _approval(config, approval)
        report = open_actor.status(root)
        if report["real_unresolved_slots"] or report["real_terminal_unmetered_slots"]:
            raise ValueError("Read the original submissions and full aggregate usage before closing the route validation")
        if report["unsubmitted_slots"] and not reason:
            raise ValueError("Record why a registered validation submission remained unstarted")
        states = Counter(dict.fromkeys(("compliant", "failed", "violation", "not_started"), 0))
        dispositions = {"ready": "not_started", "failed": "failed", "bound_violation": "violation"}
        for row in report["slots"]:
            receipt = row.get("receipt")
            if row["state"] == "completed":
                source = open_actor.source(root / "actors" / row["slot"])
                qualified = source is not None and receipt["entered_calls"] == 1 and all(
                    receipt["usage"][key] > 0 for key in ("input", "output")
                )
                states["compliant" if qualified else "failed"] += 1
            else:
                states[dispositions[row["state"]]] += 1
        measured = report["provider_accounting"]["measured"]
        balance = open_budget.closed_project_balance(read(Path(config["parent_settlement"]))).copy()
        actual = dict.fromkeys(("physical_launches", "control_steps", "worker_seconds", "probes",
                               "facility_recovery", "real_robot_runs", "new_paid_services"), 0)
        for key, field in ledger.PROJECT_FIELDS.items():
            actual[field] = measured[key]
            balance[field] -= measured[key]
        settled = {
            "status": "closed", "registration_id": config["id"], "evidence_class": "native",
            "approval_ref": approval["approval_ref"], "parent_settlement": config["parent_settlement"],
            "registered": len(PROMPTS), "states": dict(states),
            "decision": "passed" if states["compliant"] == len(PROMPTS) else "failed",
            "real_usage": actual, "project_remaining": balance,
            "released_allocation": {
                field: max(0, provider.VALIDATION_LIMITS[key] - measured[key])
                for key, field in ledger.PROJECT_FIELDS.items()
            },
            "inflight": 0, "unresolved": 0, "outstanding_reservation": 0, "close_reason": reason,
            "submissions": {row["slot"]: row.get("dispatch", {}).get("submission") for row in report["slots"]},
        }
        atomic_json(root / "budget.json", settled)
        return settled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    registration = actions.add_parser("prepare")
    registration.add_argument("--route", type=Path, required=True)
    registration.add_argument("--parent", type=Path, required=True)
    registration.add_argument("--id", required=True)
    actions.add_parser("approval-template")
    approval = actions.add_parser("authorize")
    approval.add_argument("--approval", type=Path, required=True)
    slot = actions.add_parser("advance")
    slot.add_argument("slot", choices=PROMPTS)
    actions.add_parser("report")
    closing = actions.add_parser("settle")
    closing.add_argument("--reason")
    args = parser.parse_args()
    root = args.archive.resolve()
    if args.action == "prepare":
        result = prepare(root, args.route, args.parent, args.id)
    elif args.action == "approval-template":
        result = {"registration": read(root / "registration.json"), "approved_by": "", "approval_ref": ""}
    elif args.action == "authorize":
        result = authorize(root, args.approval)
    elif args.action == "advance":
        result = advance(root, args.slot)
    elif args.action == "report":
        result = open_actor.status(root)
    else:
        result = settle(root, reason=args.reason)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
