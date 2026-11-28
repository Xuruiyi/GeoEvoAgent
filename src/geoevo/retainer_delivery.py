"""Reconcile the registered retainer requests, native costs and parent balance."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import frozen_capability, open_budget
from geoevo.m3_supplement import read
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock

ROOT = Path("outputs/retainer-capability-delivery")
REGISTRATION = "host-requests.json"
NATIVE_REPORT = "native-report.json"
SETTLEMENT_BLOCKERS = "closure-blockers.json"
PANEL = "retainer_frozen_consumer"
BUDGET = "budget.json"


def _reference(root: Path, path: Path | str | None) -> str | None:
    if path is None:
        return None
    leaf = Path(path).resolve()
    return str(leaf.relative_to(root) if leaf.is_relative_to(root) else leaf)


def _state(result: dict) -> str:
    if result["state"] == "completed":
        if not result.get("native_run") or not result.get("host_score"):
            raise ValueError(f"Completed request lacks the original host evaluation: {result['request_id']}")
        receipt = result["receipt"]
        return "success" if receipt["task_success"] and not receipt["constraints"] else "valid_failure"
    if result["state"] == "wall_timeout" and (result.get("receipt") or {}).get("run_id"):
        return "valid_failure"
    if result["attempts"][-1]["state"] == "reserved_without_proof":
        return "unresolved"
    if result["state"] in {"not_started", "facility_recovery_pending", "facility_failure"}:
        return result["state"]
    return "unresolved"


def _blockers(root: Path, slots: dict) -> dict:
    path = root / SETTLEMENT_BLOCKERS
    records = read(path) if path.is_file() else {}
    for request_id, record in records.items():
        if request_id not in slots or slots[request_id]["state"] in {"success", "valid_failure"}:
            raise ValueError(f"Closure blocker does not identify an unfinished request: {request_id}")
        evidence = (root / record["evidence"]).resolve()
        if not record["reason"] or not evidence.is_relative_to(root) or not evidence.is_file():
            raise ValueError(f"Closure blocker requires archived evidence and a reason: {request_id}")
    return records


def status(root: Path) -> dict:
    """Trace each original request and every attempt through the consumer and parent journal."""
    root = root.resolve()
    registered = read(root / REGISTRATION)
    requests = registered["requests"]
    physical = open_budget.inspect(root)
    if not len(requests) == registered["denominator"] == physical["allocations"]["registered"]["limit"]:
        raise ValueError("Retainer request registration must retain the planned denominator")

    slots, loaded_versions, observed_attempts = {}, {}, set()
    recognized_pending = unverified_terminal = 0
    for request_id, row in requests.items():
        public = row["capability"]
        capability = frozen_capability.lookup(
            public["task"], public["goal"], public["api"], version=public["version"],
            successor=public["successor"], scoring=row["scoring"],
        )
        identity = (capability.task, capability.version)
        if identity not in loaded_versions:
            loaded_versions[identity] = frozen_capability.load(capability)
        loaded = loaded_versions[identity]
        result = frozen_capability.read_result(loaded, root, request_id=request_id)
        if (
            result["request_id"] != request_id or result["capability_version"] != capability.version
            or result["scoring_version"] != row["scoring"]
        ):
            raise ValueError(f"Consumer returned a different registration: {request_id}")
        for attempt in result["attempts"]:
            case = attempt["case"]
            journal = physical["cases"].get(case)
            if journal is None:
                continue
            if case in observed_attempts or any(attempt.get(key) != journal[key] for key in ("run", "receipt")):
                raise ValueError(f"Parent journal differs from the registered attempt: {case}")
            if attempt.get("facility") and journal["state"] in {
                "launched_no_terminal", "native_terminal_without_receipt",
            }:
                recognized_pending += 1
            observed_attempts.add(case)

        receipt = result.get("receipt") or {}
        state = _state(result)
        if state == "unresolved" and result["attempts"][-1]["state"] == "terminal":
            unverified_terminal += 1
        native = result.get("retainer_evidence") or {}
        slots[request_id] = {
            "state": state, "consumer_state": result["state"], "request_id": request_id,
            "seed": row["assignment"]["seed"], "condition": row["assignment"]["condition"],
            "capability": public, "scoring_version": row["scoring"],
            "request": _reference(root, result["request"]), "host_registration": REGISTRATION,
            "program": row["program"], "selection": row["selection"],
            "receipt": _reference(root, result.get("receipt_path")), "run_id": receipt.get("run_id"),
            "native_run": _reference(root, result.get("native_run") or result.get("partial_native_run")),
            "host_terminal": _reference(root, result.get("host_evaluation_file")),
            "constraints": receipt.get("constraints", []),
            "termination_reason": receipt.get("termination_reason"),
            "steps": receipt.get("steps_executed"), "calls": receipt.get("tool_calls"),
            "retainer_evidence": native, "attempts": result["attempts"],
        }
    unbound = set(physical["cases"]) - observed_attempts
    if unbound:
        raise ValueError("Physical journal has attempts outside the request registration: " + ", ".join(sorted(unbound)))
    blockers = _blockers(root, slots)
    for request_id, blocker in blockers.items():
        slots[request_id]["blocker"] = blocker
    return {
        "panel": {"denominator": registered["denominator"], "slots": slots,
                  "states": dict(Counter(row["state"] for row in slots.values()))},
        "physical": physical, "recognized_facility_without_receipt": recognized_pending,
        "unverified_terminal_attempts": unverified_terminal,
        "closure_blockers": blockers,
    }


def _rehearsal(root: Path, folder: Path, parent_path: str, start: dict) -> dict:
    exercise = read(folder / "report.json")
    ledger = read(folder / BUDGET)
    registered = read(folder / REGISTRATION)
    synthetic = exercise["synthetic"]
    real = exercise["real_usage"]
    observed = open_budget.inspect(folder)
    if (
        exercise["status"] != "passed" or not read(folder / open_budget.CONFIG).get("test_only")
        or ledger["status"] != "closed" or ledger["test_only"] is not True
        or ledger["parent_budget"] != parent_path
        or ledger["project_remaining_at_start"] != start or ledger["project_remaining"] != start
        or ledger["synthetic"] != synthetic or ledger["real_usage"] != real
        or not synthetic["denominator"] == registered["denominator"] == len(registered["requests"])
        or any(real.values()) or synthetic["physical_launches"] != observed["physical_launches"]
        or synthetic["recoveries"] != observed["allocations"]["recovery"]["launched"]
        or synthetic["observed_cost"] != observed["observed_cost"]
    ):
        raise ValueError("Offline rehearsal must reconcile with its separate fixture journal and zero real usage")
    return {"report": _reference(root, folder / "report.json"), "ledger": _reference(root, folder / BUDGET),
            "dispatch_journal": _reference(root, folder / open_budget.DISPATCH),
            "evidence_grade": exercise["evidence_grade"], "real_usage": real, "synthetic": synthetic}


def close(root: Path, *, rehearsal_root: Path | None = None) -> dict:
    """Settle all accounted starts and release unused batch authority."""
    root = root.resolve()
    rehearsal_root = rehearsal_root or root / "rehearsal/fixture-batch"
    with _stage_lock(root), open_budget._lock(root):
        config = read(root / open_budget.CONFIG)
        report = status(root)
        physical, panel = report["physical"], report["panel"]
        closed_states = {"success", "valid_failure", "facility_failure"}
        open_requests = {
            request_id for request_id, row in panel["slots"].items()
            if row["state"] not in closed_states and request_id not in report["closure_blockers"]
        }
        if open_requests:
            raise ValueError("Resolve these requests or archive their external blockers before closing: "
                             + ", ".join(sorted(open_requests)))
        for case, row in physical["cases"].items():
            if row["state"] != "unsubmitted" and _live_worker(root / case):
                raise ValueError(f"The native worker is still running: {case}")
        parent = read(frozen_capability.REPO / config["parent_budget"])
        start = config["project_remaining_at_start"]
        if (
            parent["status"] != "closed" or parent["project_remaining"] != start
            or parent.get("project_remaining_uncommitted", start) != start
            or any(parent.get(key, 0) for key in ("inflight_attempts", "unresolved_attempts", "facility_recovery_pending"))
        ):
            raise ValueError("Opening balance differs from the last closed parent budget")
        rehearsal = _rehearsal(root, rehearsal_root, config["parent_budget"], start)
        limits = config["limits"]
        launched = physical["physical_launches"]
        held = physical["launch_exposure_upper_bound"] - launched
        unresolved = (physical["unresolved_attempts"] - report["recognized_facility_without_receipt"]
                      + report["unverified_terminal_attempts"])
        unused = physical["physical_remaining_uncommitted"]
        if config.get("test_only") or any(limits[key] for key in ("experiment_actor_entries", "input", "output")):
            raise ValueError("Real delivery uses the registered physical authority and zero model limits")
        if unused < 0 or any(row["launched"] + row["reserved_without_proof"] > row["limit"]
                             for row in physical["allocations"].values()):
            raise ValueError("Physical journal exceeds its registered allocation")
        remaining = {**start, "physical_launches": start["physical_launches"] - launched}
        uncommitted = {**remaining, "physical_launches": remaining["physical_launches"] - held}
        ledger = {
            "id": config["id"], "status": "closed", "parent_budget": config["parent_budget"],
            "project_remaining_at_start": start, "project_remaining": remaining,
            "project_remaining_uncommitted": uncommitted,
            "limits": limits, "allocations": physical["allocations"], "physical_launches": launched,
            "physical_native_resets": physical["resets_with_receipt"],
            "cost": {key: round(value, 6) for key, value in physical["observed_cost"].items()},
            "experiment_actor_entries": 0, "experimental_usage": {"input": 0, "output": 0},
            "probes": 0, "inflight_attempts": 0, "unresolved_attempts": unresolved,
            "unresolved_upper": {**dict.fromkeys(limits, 0), "physical_launches": held},
            "facility_recovery_pending": 0, "closed_unused_slots": unused,
            "released_batch_authority": {**limits, "physical_launches": unused},
            "panels": {PANEL: {"denominator": panel["denominator"], "states": panel["states"]}},
            "closure_blockers": report["closure_blockers"], "rehearsal": rehearsal,
            "native_report": NATIVE_REPORT, "dispatch_journal": open_budget.DISPATCH,
            "host_registration": REGISTRATION, "checkpoint": "checkpoint.md",
        }
        previous = read(root / BUDGET) if (root / BUDGET).is_file() else {"status": "active"}
        if previous["status"] == "closed":
            if previous != ledger or read(root / NATIVE_REPORT) != report:
                raise ValueError(f"Reconstructed settlement differs from the closed evidence at {root}")
            return ledger
        open_budget.require_open(root)
        atomic_json(root / NATIVE_REPORT, report)
        atomic_json(root / BUDGET, ledger)
        return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "close"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--rehearsal-root", type=Path)
    args = parser.parse_args()
    try:
        result = status(args.root) if args.action == "status" else close(args.root, rehearsal_root=args.rehearsal_root)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
