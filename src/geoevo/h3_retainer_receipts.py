"""Read and reconcile native H3 retainer receipts without changing the denominator."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import m3_supplement, open_budget
from geoevo.experiments import ExperimentRequest
from geoevo.m3_report import verified_rollout
from geoevo.open_compare import _live_worker

read = m3_supplement.read
LIMIT_REASONS = {"step_limit", "wall_timeout", "environment_truncated"}


def _panel(root: Path) -> Path:
    return root / "confirmation"


def _recognitions(root: Path, slot: str) -> list[dict]:
    path = _panel(root) / "recovery" / f"{slot}.json"
    return read(path) if path.is_file() else []


def recovery_directory(root: Path, number: int) -> Path:
    return _panel(root) / f"recovery-{number:03d}"


def _attempt(root: Path, slot: str, number: int) -> Path:
    directory = recovery_directory(root, number) if number else _panel(root)
    return directory / slot


def _requests(root: Path) -> list[ExperimentRequest]:
    return [ExperimentRequest(**row) for row in read(_panel(root) / "schedule.json")]


def _bind_attempt(root: Path, case: Path, request: ExperimentRequest) -> None:
    source = _panel(root) / f"frozen-source/{request.u}.py"
    if read(case / "request.json") != asdict(request) or (case / "program.py").read_bytes() != source.read_bytes():
        raise ValueError(f"Attempt differs from the frozen request or program: {case}")


def _result(root: Path, case: Path, request: ExperimentRequest, ledger: dict) -> dict:
    name = case.relative_to(root).as_posix()
    entry = ledger.get(name)
    result = {"case": name, "run": None, "receipt": None, "run_id": None,
              "status": "not_started", "verified": False, "cost": {}, "limit_hits": []}
    if entry is None or entry["state"] == "unsubmitted":
        if case.exists():
            raise ValueError(f"Unregistered attempt evidence: {case}")
        return result
    run = root / entry["run"] if entry["run"] else None
    receipt_path = root / entry["receipt"] if entry["receipt"] else None
    native = open_budget.partial_cost(run) if run else {}
    receipt = read(receipt_path) if receipt_path else {}
    limits = set(receipt.get("constraints", ())) & LIMIT_REASONS
    limits.update(reason for reason in (receipt.get("status"), receipt.get("termination_reason"),
                                        native.get("termination_reason")) if reason in LIMIT_REASONS)
    if (receipt.get("steps_executed") or native.get("steps_executed") or 0) >= request.max_steps:
        limits.add("step_limit")

    status = "allocated" if entry["state"] == "reserved_without_proof" else "unresolved"
    verified = False
    binding_issue = None
    if receipt_path:
        try:
            _bind_attempt(root, case, request)
            if any(receipt.get(key) != value for key, value in asdict(request).items()):
                raise ValueError("Receipt differs from the frozen request")
            if receipt["status"] == "completed":
                evidence = m3_supplement.raw(request, case.parent)
                verified = evidence["verified"]
                control = request.u.rsplit("-", 1)[1]
                if (receipt.get("q_started") and receipt.get("actual_q") != request.q) or (
                    receipt.get("u_started") and receipt.get("actual_u") != control
                ):
                    raise ValueError("Runtime Q/U identity differs from the registration")
                if verified:
                    status = "completed" if receipt["task_success"] and not limits else "failed"
            elif receipt["status"] == "wall_timeout":
                status = "failed"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            binding_issue = str(exc)
            verified = False
            status = "unresolved"
    costs = {key: receipt.get(key) if receipt.get(key) is not None else native.get(key)
             for key in open_budget.COST_FIELDS}
    return {**result, "status": status, "run": entry["run"], "receipt": entry["receipt"],
            "run_id": run.name if run else None, "verified": verified, "cost": costs,
            "limit_hits": sorted(limits), "binding_issue": binding_issue}


def audit(root: Path) -> dict:
    root = root.resolve()
    budget = open_budget.inspect(root)
    ledger = budget["cases"]
    slots = []
    reviewed = set()
    recognized = 0
    for request in _requests(root):
        recognitions = _recognitions(root, request.slot)
        attempts = []
        for number in range(len(recognitions) + 1):
            case = _attempt(root, request.slot, number)
            attempt = _result(root, case, request, ledger)
            reviewed.add(attempt["case"])
            if number < len(recognitions):
                disposition = recognitions[number]
                if attempt["case"] != disposition["attempt"] or attempt["run_id"] != disposition["run_id"]:
                    raise ValueError(f"Facility disposition does not identify its attempt: {case}")
                attempt["original_status"] = attempt["status"]
                attempt["status"] = "facility_failure"
                attempt["facility"] = disposition
                recognized += 1
            attempts.append(attempt)

        current = attempts[-1]
        status = current["status"]
        if recognitions and status == "not_started":
            status = "facility_recovery_pending"
        selected = current["case"] if status in {"completed", "failed"} else None
        slots.append({"slot": request.slot, "status": status, "selected_attempt": selected,
                      "recovered": bool(recognitions and selected), "attempts": attempts})

    unknown = set(ledger) - reviewed
    if unknown:
        raise ValueError("Dispatch entries absent from the frozen schedule: " + ", ".join(sorted(unknown)))
    states = Counter(slot["status"] for slot in slots)
    observed_cost = {key: sum(attempt["cost"].get(key) or 0 for slot in slots for attempt in slot["attempts"])
                     for key in open_budget.COST_FIELDS}
    return {
        "denominator": len(slots), "slots": slots, "states": dict(states),
        "inflight_or_unresolved": states["allocated"] + states["unresolved"],
        "facility_recovery_pending": states["facility_recovery_pending"],
        "recognized_facility_attempts": recognized,
        "recoveries_started": budget["allocations"]["recovery"]["launched"],
        "physical_launches": budget["physical_launches"], "observed_cost": observed_cost, "budget": budget,
    }


def reconcile(root: Path, slot: str) -> dict:
    """Recreate a missing coordinator receipt from a completed native run."""
    requests = {request.slot: request for request in _requests(root)}
    if slot not in requests:
        raise ValueError("Choose a slot in the frozen schedule")
    request = requests[slot]
    case = _attempt(root, slot, len(_recognitions(root, slot)))
    receipt_path = case / "receipt.json"
    if _live_worker(case):
        raise ValueError("A native worker is still active")
    if receipt_path.is_file() and verified_rollout(receipt_path, read(receipt_path)):
        return {"status": "verified_receipt", "receipt": str(receipt_path.relative_to(root))}
    runs = sorted(case.glob("*/run-*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one native identity")
    run = runs[0]
    identity = read(run / "run.json")
    if identity["status"] != "finalized":
        raise ValueError("The native run did not finalize")
    _bind_attempt(root, case, request)
    pair, outcome = read(run / "pair.json"), read(run / "outcome.json")
    candidate = {
        **asdict(request), "case_id": request.slot, "status": "completed", "exit_code": None,
        "worker_module": "geoevo.retainer_task", "wall_s": outcome.get("timing", {}).get("wall_s"),
        "run_id": identity["run_id"], "run_dir": str(run.relative_to(case.parent)),
        "recovered_from_native_terminal": True,
        **{key: outcome[key] for key in ("program_ok", "task_success", "steps_executed",
                                         "simulator_duration_s", "termination_reason", "finalization_errors")},
        **{key: pair.get(key) for key in ("failure_reason", "failed_phase", "q_started", "u_started",
                                          "actual_q", "actual_u", "response", "constraints",
                                          "program_constraints", "environment_closed", "tool_calls")},
        "q_response_valid": pair["q_response"]["valid"], "actual_sampling": pair["sampling"],
    }
    if not verified_rollout(receipt_path, candidate):
        raise ValueError("Native terminal files do not jointly establish a verified result")
    if receipt_path.is_file():
        m3_supplement.write_frozen(case / "original-outer-receipt.json", receipt_path.read_bytes())
    atomic_json(receipt_path, candidate)
    return {"status": "reconciled_native_terminal", "receipt": str(receipt_path.relative_to(root))}


def recognize_facility(root: Path, request: ExperimentRequest, disposition: dict) -> int:
    """Record an independently evidenced facility fault, retaining its native attempt."""
    recognitions = _recognitions(root, request.slot)
    original = _attempt(root, request.slot, len(recognitions))
    if recognitions and not original.exists():
        if disposition != recognitions[-1]["operator_disposition"]:
            raise ValueError("A different facility disposition already staged this recovery")
        return len(recognitions)
    if (
        disposition.get("status") != "facility_failure"
        or disposition.get("attempt") != str(original.relative_to(root))
        or not disposition.get("reason")
        or not disposition.get("independent_host_failure")
    ):
        raise ValueError("Recovery requires independent facility evidence for this exact attempt")
    evidence_path = (root / disposition["independent_host_failure"]).resolve()
    if not evidence_path.is_relative_to(root) or not evidence_path.is_file() or not evidence_path.stat().st_size:
        raise ValueError("Archive the independent facility evidence in the batch first")
    if not original.is_dir() or _live_worker(original):
        raise ValueError("Recovery requires an existing attempt and an exited worker")
    _bind_attempt(root, original, request)
    budget = open_budget.inspect(root)
    if (budget["allocations"]["recovery"]["launched"] + budget["allocations"]["recovery"]["reserved_without_proof"]
            >= budget["allocations"]["recovery"]["limit"]):
        raise ValueError("The facility recovery allowance is exhausted")
    entry = budget["cases"][str(original.relative_to(root))]
    if not entry["run"]:
        raise ValueError("The original attempt has no reconciled native identity")
    run = root / entry["run"]
    identity = read(run / "run.json")
    if identity["run_id"] != run.name or identity["seed"] != request.seed:
        raise ValueError("The original native identity differs from its assignment")
    outcome_path = run / "outcome.json"
    outcome = read(outcome_path) if outcome_path.is_file() else {}
    if (run / "pair.json").exists() and outcome:
        raise ValueError("Native terminal task evidence exists. Reconcile and retain it")
    if outcome and outcome["termination_reason"] != "harness_error":
        raise ValueError("A native task terminal outcome keeps its original result")
    if _result(root, original, request, budget["cases"])["verified"]:
        raise ValueError("A verified outcome keeps its original result")
    partial = open_budget.partial_cost(run)
    if outcome.get("termination_reason") == "step_limit" or (partial.get("steps_executed") or 0) >= request.max_steps:
        raise ValueError("A real step limit occupies its original slot")
    record = {"attempt": str(original.relative_to(root)), "run_id": run.name,
              "native_status": identity["status"], "partial_cost": partial,
              "trajectory": str((run / "episode/steps.jsonl").relative_to(root)),
              "operator_disposition": disposition}
    atomic_json(_panel(root) / "recovery" / f"{request.slot}.json", [*recognitions, record])
    return len(recognitions) + 1
