"""Register and recover host-owned invocations of a frozen capability."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from cap_harness.artifacts import atomic_json
from geoevo import open_budget
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.task_intake import verify_native_result

if TYPE_CHECKING:
    from geoevo.frozen_capability import LoadedCapability

REGISTRATION = "host-requests.json"
REPO = Path(__file__).resolve().parents[2]


def _path(path: Path) -> str:
    absolute = path.resolve()
    return str(absolute.relative_to(REPO) if absolute.is_relative_to(REPO) else absolute)


def _binding(loaded: LoadedCapability) -> dict:
    public = asdict(loaded.capability)
    public["required_tools"] = list(public["required_tools"])
    return {
        "capability": public,
        "program": _path(loaded.source_path),
        "selection": _path(Path(loaded.evidence[0])),
    }


def register(
    root: Path, loaded: LoadedCapability, requests: list[ExperimentRequest], *,
    entry: str, scoring: str, allocation: str = "registered",
) -> dict:
    """Freeze the full request panel before admitting its first attempt."""
    root = root.resolve()
    with _stage_lock(root):
        open_budget.require_open(root)
        config = read(root / open_budget.CONFIG)
        cap = loaded.capability
        if scoring != cap.scoring:
            raise ValueError(f"{cap.task}: incompatible scoring {scoring!r}; expected {cap.scoring!r}")
        if not entry:
            raise ValueError("A host request requires a registered entry")
        if not requests or len({request.slot for request in requests}) != len(requests):
            raise ValueError("Register a nonempty panel with unique request identities")
        if allocation == "recovery" or len(requests) > config["physical_allocation"].get(allocation, 0):
            raise ValueError(f"The request panel exceeds the parent physical allocation {allocation!r}")
        if loaded.source_path.read_bytes() != loaded.source.encode("utf-8"):
            raise ValueError(f"Frozen program bytes differ: {loaded.source_path}")

        rows = {}
        for request in requests:
            if request.goal != cap.goal:
                raise ValueError(f"{request.slot}: incompatible goal {request.goal!r}; expected {cap.goal!r}")
            rows[request.slot] = {
                **_binding(loaded), "entry": entry, "scoring": scoring,
                "allocation": allocation, "assignment": asdict(request),
            }
        open_budget.check_seeds(root, (request.seed for request in requests))
        registration = {"denominator": len(rows), "requests": rows}
        path = root / REGISTRATION
        if path.is_file():
            if read(path) != registration:
                raise ValueError(f"Registered requests differ from {path}")
        else:
            if open_budget.inspect(root)["cases"]:
                raise ValueError("Register the complete request panel before any physical dispatch")
            atomic_json(path, registration)
        return registration


def _registered(root: Path, loaded: LoadedCapability, request_id: str) -> tuple[dict, ExperimentRequest]:
    registration = read(root / REGISTRATION)
    rows = registration["requests"]
    if loaded.source_path.read_bytes() != loaded.source.encode("utf-8"):
        raise ValueError(f"Frozen program bytes differ: {loaded.source_path}")
    if registration["denominator"] != len(rows):
        raise ValueError(f"Invalid denominator in {root / REGISTRATION}")
    if request_id not in rows:
        raise ValueError(f"Unknown host request {request_id!r} in {root / REGISTRATION}")
    row = rows[request_id]
    for field, value in {**_binding(loaded), "scoring": loaded.capability.scoring}.items():
        if row.get(field) != value:
            raise ValueError(f"{request_id}: registered {field} differs from the loaded capability")
    request = ExperimentRequest.from_dict(row["assignment"])
    if (request.slot, request.goal) != (request_id, loaded.capability.goal):
        raise ValueError(f"{request_id}: registered identity or goal differs from its assignment")
    return row, request


def registered_assignment(root: Path, loaded: LoadedCapability, request_id: str) -> tuple[str, ExperimentRequest]:
    """Return the host entry and request named by the selected capability and request ID."""
    row, request = _registered(root.resolve(), loaded, request_id)
    return row["entry"], request


def _disposition_path(root: Path, request_id: str) -> Path:
    return root / "physical" / "recovery" / f"{request_id}.json"


def _attempt(root: Path, request_id: str, number: int) -> Path:
    directory = root / "physical"
    if number:
        directory /= f"recovery-{number:03d}"
    return directory / request_id


def _bind_attempt(case: Path, request: ExperimentRequest, source: str) -> None:
    if read(case / "request.json") != asdict(request):
        raise ValueError(f"Request binding differs at {case / 'request.json'}")
    if (case / "program.py").read_bytes() != source.encode("utf-8"):
        raise ValueError(f"Frozen program bytes differ at {case / 'program.py'}")


def _attempt_state(
    root: Path, case: Path, request: ExperimentRequest, loaded: LoadedCapability, ledger: dict, verify: Callable,
) -> tuple[dict, dict]:
    name = case.relative_to(root).as_posix()
    entry = ledger.get(name, {})
    attempt = {
        "case": name, "state": entry.get("state", "not_started"), "allocation": entry.get("allocation"),
        "run_id": None, "run": entry.get("run"), "receipt": entry.get("receipt"), "cost": {},
    }
    if not entry and case.exists():
        raise ValueError(f"Physical attempt has no parent reservation: {case}")
    run = root / entry["run"] if entry.get("run") else None
    receipt_path = root / entry["receipt"] if entry.get("receipt") else None
    if run or receipt_path:
        _bind_attempt(case, request, loaded.source)
    raw = read(receipt_path) if receipt_path else None
    if raw is not None:
        if (
            any(raw.get(field) != value for field, value in asdict(request).items())
            or raw.get("worker_module", "geoevo.experiments") != loaded.capability.worker
        ):
            raise ValueError(f"Receipt differs from the registered request or worker: {receipt_path}")
    if run:
        identity = read(run / "run.json")
        if (
            run.parent != case / f"{request.seed:04d}"
            or identity["seed"] != request.seed
            or identity["run_id"] != run.name
            or (raw and raw.get("run_dir") != str(run.relative_to(case.parent)))
        ):
            raise ValueError(f"Native identity differs from the registered request: {run}")
        attempt["run_id"] = run.name
    meters = raw if raw is not None else open_budget.partial_cost(run) if run else {}
    attempt["cost"] = {key: meters[key] for key in open_budget.COST_FIELDS if meters.get(key) is not None}

    detail = {"receipt": raw, "receipt_path": str(receipt_path) if receipt_path else None}
    if raw is None:
        waiting = attempt["state"] == "reserved_without_proof" or case.exists()
        detail["state"] = "awaiting_receipt" if waiting else "not_started"
    else:
        detail["state"] = raw["status"]
        if raw["status"] == "completed":
            detail.update(verify(receipt_path, raw))
    if run and "native_run" not in detail:
        detail["partial_native_run"] = str(run)
    return attempt, detail


def read_result(
    root: Path, loaded: LoadedCapability, request_id: str, *, verify: Callable = verify_native_result,
) -> dict:
    """Return the current outcome and the full attempt chain for a registered invocation."""
    root = root.resolve()
    registration, request = _registered(root, loaded, request_id)
    ledger = open_budget.inspect(root)["cases"]
    disposition_path = _disposition_path(root, request_id)
    dispositions = read(disposition_path) if disposition_path.is_file() else []
    attempts = []
    for number in range(len(dispositions) + 1):
        case = _attempt(root, request_id, number)
        attempt, result = _attempt_state(root, case, request, loaded, ledger, verify)
        if number < len(dispositions):
            facility = dispositions[number]
            if facility["attempt"] != attempt["case"] or facility["run_id"] != attempt["run_id"]:
                raise ValueError(f"Facility disposition does not identify the original attempt: {case}")
            attempt["facility"] = facility
        attempts.append(attempt)
    if dispositions and result["state"] == "not_started":
        result["state"] = "facility_recovery_pending"
    return {
        **result, "request_id": request_id, "slot": request.slot, "version": request.version,
        "capability_version": loaded.capability.version, "scoring_version": registration["scoring"],
        "entry": registration["entry"], "host_registration": str(root / REGISTRATION),
        "request": str(case / "request.json"), "attempts": attempts,
    }


def _reconcile(
    case: Path, run: Path, request: ExperimentRequest, worker: str, verify: Callable,
) -> dict | None:
    identity = read(run / "run.json")
    outcome_path, pair_path = run / "outcome.json", run / "pair.json"
    if identity["status"] != "finalized" or not (outcome_path.is_file() and pair_path.is_file()):
        return None
    pair, outcome = read(pair_path), read(outcome_path)
    candidate = {
        **asdict(request), "case_id": request.slot, "status": "completed", "exit_code": None,
        "worker_module": worker, "wall_s": outcome.get("timing", {}).get("wall_s"),
        "run_id": identity["run_id"], "run_dir": str(run.relative_to(case.parent)),
        "recovered_from_native_terminal": True,
        **{key: outcome[key] for key in (
            "program_ok", "task_success", "steps_executed", "simulator_duration_s",
            "termination_reason", "finalization_errors",
        )},
        **{key: pair.get(key) for key in (
            "failure_reason", "failed_phase", "q_started", "u_started", "actual_q", "actual_u",
            "response", "constraints", "program_constraints", "environment_closed", "tool_calls",
        )},
        "q_response_valid": (pair.get("q_response") or {}).get("valid", False),
        "actual_sampling": pair.get("sampling"),
    }
    if "workorder_execution" in pair:
        candidate["workorder_execution"] = pair["workorder_execution"]
    receipt = case / "receipt.json"
    verify(receipt, candidate)
    if receipt.is_file():
        write_frozen(case / "original-outer-receipt.json", receipt.read_bytes())
    atomic_json(receipt, candidate)
    return candidate


def _recognize_facility(
    root: Path, request: ExperimentRequest, attempt: dict, dispositions: list[dict], disposition: dict,
) -> None:
    if (
        disposition.get("status") != "facility_failure"
        or not disposition.get("reason")
        or disposition.get("attempt") != attempt["case"]
        or disposition.get("run_id") != attempt["run_id"]
        or not attempt["run"]
        or not disposition.get("independent_host_failure")
    ):
        raise ValueError(f"{request.slot}: facility recovery requires evidence for this exact native attempt")
    evidence = (root / disposition["independent_host_failure"]).resolve()
    if not evidence.is_relative_to(root) or not evidence.is_file() or not evidence.stat().st_size:
        raise ValueError(f"Archive independent facility evidence in this batch: {evidence}")
    run = root / attempt["run"]
    outcome_path = run / "outcome.json"
    outcome = read(outcome_path) if outcome_path.is_file() else {}
    if (
        (outcome and (outcome["termination_reason"] != "harness_error" or (run / "pair.json").is_file()))
        or attempt["cost"].get("steps_executed", 0) >= request.max_steps
    ):
        raise ValueError(f"{request.slot}: a native task terminal or step limit retains its original result")
    allocation = open_budget.inspect(root)["allocations"].get("recovery", {})
    if allocation.get("launched", 0) + allocation.get("reserved_without_proof", 0) >= allocation.get("limit", 0):
        raise ValueError("The batch's facility recovery allowance is exhausted")
    record = {
        "attempt": attempt["case"], "run_id": attempt["run_id"], "partial_cost": attempt["cost"],
        "operator_disposition": disposition,
    }
    atomic_json(_disposition_path(root, request.slot), [*dispositions, record])


def execute(
    root: Path, loaded: LoadedCapability, request_id: str,
    launch: Callable[[ExperimentRequest, Path, int], dict], *, facility_evidence: Path | None = None,
    verify: Callable = verify_native_result, fixture: bool = False,
) -> dict:
    """Read, reconcile, or submit exactly the named request under its parent allocation."""
    root = root.resolve()
    with _stage_lock(root) as lock:
        registration, request = _registered(root, loaded, request_id)
        view = read_result(root, loaded, request_id, verify=verify)
        disposition_path = _disposition_path(root, request_id)
        dispositions = read(disposition_path) if disposition_path.is_file() else []
        if view["state"] == "completed":
            if facility_evidence and (
                not dispositions or read(facility_evidence) != dispositions[-1]["operator_disposition"]
            ):
                raise ValueError(f"{request_id}: a verified native result already exists")
            return view["receipt"]

        attempt = view["attempts"][-1]
        case = root / attempt["case"]
        if _live_worker(case):
            raise ValueError(f"{request_id}: native worker is still active at {case}")
        if attempt["run"] and view["state"] != "wall_timeout":
            run = root / attempt["run"]
            if (run / "outcome.json").is_file() and (run / "pair.json").is_file():
                open_budget.require_open(root)
                reconciled = _reconcile(case, run, request, loaded.capability.worker, verify)
                if reconciled is not None:
                    return reconciled

        if not facility_evidence and case.exists():
            if view["receipt"] is not None:
                return view["receipt"]
            raise ValueError(f"{request_id}: {view['state']} at {case}; reconcile the existing native attempt")

        open_budget.require_open(root)
        config = read(root / open_budget.CONFIG)
        if fixture != (config.get("test_only") is True):
            raise ValueError("An explicit fixture writer is required only for test-only host batches")

        if facility_evidence:
            if view["state"] == "wall_timeout":
                raise ValueError(f"{request_id}: a registered wall timeout retains its original result")
            proposed = read(facility_evidence)
            if dispositions and not case.exists():
                if proposed != dispositions[-1]["operator_disposition"]:
                    raise ValueError(f"{request_id}: a different facility disposition already exists")
            else:
                _recognize_facility(root, request, attempt, dispositions, proposed)
                case = _attempt(root, request_id, len(dispositions) + 1)
                dispositions.append(proposed)
        open_budget.check_seeds(root, [request.seed])
        if open_budget.registered(root, case):
            open_budget.release_unsubmitted(root, case)
        availability = open_budget.inspect(root)
        if min(availability["physical_remaining_uncommitted"],
               availability["project_physical_remaining_uncommitted"]) < 1:
            raise ValueError("The current batch or project balance cannot cover this request")
        open_budget.admit(root, "recovery" if dispositions else registration["allocation"], [case])
        launch(request, case.parent, lock.fileno())
        result = read_result(root, loaded, request_id, verify=verify)
        if result["receipt"] is None:
            raise ValueError(f"{request_id}: {result['state']} at {case}; reconcile the existing native attempt")
        return result["receipt"]
