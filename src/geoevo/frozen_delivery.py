"""Journal and verify the two known physical requests registered for frozen delivery."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import frozen_capability, open_actor, open_budget
from geoevo.comparison_evidence import endpoint
from geoevo.decision_window_program import run_admitted
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_pilot import _stage_lock

ROOT = Path("outputs/frozen-capability-delivery")
REGISTRATION = "physical-registration.json"
SLOTS = {
    "m2_known": {
        "public": {
            "task": "slider", "goal": "open_clear", "api": "slider-rgbd-v1", "version": "parent-1",
        },
        "original": "outputs/batch2/baseline-m2-parent-1/final-test/fresh-instance",
        "program": "outputs/batch2/baseline-m2-parent-1/frozen/program.py",
        "worker_module": "geoevo.experiments",
    },
    "v6_known": {
        "public": {
            "task": "slider-button", "goal": "open_press", "api": "slider-spring-button-v6",
            "version": "routed-B1-A-q-B1-A-u",
        },
        "original": "outputs/m3-admission/comparison/blocks/B1/A/confirmation/s1-r1",
        "program": "outputs/m3-admission/comparison/blocks/B1/A/frozen/program.py",
        "worker_module": "geoevo.m3_task",
    },
}


def _endpoint(receipt: Path, request: dict, slot: dict) -> dict:
    worker = slot["worker_module"]
    # The M2 receipt predates the worker_module field. Its archived worker is the default.
    if read(receipt).get("worker_module", "geoevo.experiments") != worker:
        raise ValueError(f"Physical worker differs from the registered scorer: {receipt}")
    result = endpoint(receipt, assignment=request, program=frozen_capability.REPO / slot["program"],
                      evidence_class=slot.get("evidence_class", "historical_native"))
    result["frozen_program"] = slot["program"]
    result["scoring_version"] = f"{worker}:{request['version']}"
    return result


def _binding(name: str):
    spec = SLOTS[name]
    loaded = frozen_capability.load(frozen_capability.lookup(**spec["public"]))
    request = asdict(frozen_capability.host_request(loaded))
    original = Path(spec["original"]) / "receipt.json"
    checked = _endpoint(original, request, spec)
    if not checked["verified"]:
        raise ValueError(f"Known profile lacks a verified original endpoint: {original}")
    row = {
        **spec,
        "request": request,
        "original_run": checked["run"],
        "original_run_id": checked["run_id"],
        "scoring_version": checked["scoring_version"],
        "evidence_class": "new_native_known_request",
        "formal_holdout": False,
        "recovery_limit": 1,
    }
    return loaded, row


def register(root: Path) -> dict:
    """Freeze both requests after offline loading and before either dispatch."""
    open_budget.require_open(root)
    rows = {name: _binding(name)[1] for name in SLOTS}
    open_budget.check_seeds(root, (row["request"]["seed"] for row in rows.values()))
    data = {"panel": "known_frozen_consumer_smoke", "denominator": len(rows), "slots": rows}
    write_frozen(root / REGISTRATION, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())
    return data


def _case(root: Path, name: str, slot: dict) -> Path:
    return root / "physical" / name / slot["request"]["slot"]


def dispatch(root: Path, name: str) -> dict:
    """Dispatch a registered original slot under the batch's real physical budget."""
    slot = read(root / REGISTRATION)["slots"][name]
    loaded, check = _binding(name)
    if slot != check:
        raise ValueError(f"Physical preregistration changed: {name}")
    case = _case(root, name, slot)
    return run_admitted(
        root, name, [case], lambda path: frozen_capability.execute(loaded, path.parent)
    )[0]


def native_report(root: Path) -> dict:
    """Read the new native outcomes using the original host's completed score."""
    registered = read(root / REGISTRATION)
    if registered["denominator"] != len(SLOTS) or set(registered["slots"]) != set(SLOTS):
        raise ValueError("Frozen smoke registration differs from its two planned slots")
    physical = open_budget.inspect(root)
    rows = {}
    for name, slot in registered["slots"].items():
        spec = SLOTS[name]
        original = frozen_capability.REPO / spec["original"]
        if (any(slot.get(key) != value for key, value in spec.items())
                or slot["request"] != read(original / "request.json")
                or slot["original_run_id"] != read(original / "receipt.json")["run_id"]):
            raise ValueError(f"Smoke registration differs from the original binding: {name}")
        receipt = _case(root, name, slot) / "receipt.json"
        if not receipt.is_file():
            rows[name] = {"state": "absent", "verified": False}
            continue
        result = _endpoint(receipt, slot["request"], slot)
        journal_case = receipt.parent.relative_to(root).as_posix()
        journal = physical["cases"].get(journal_case, {})
        run_dir = read(receipt).get("run_dir")
        expected_run = str(Path(journal_case).parent / run_dir) if run_dir else None
        if (journal.get("allocation") != name or journal.get("state") != "terminal"
                or journal.get("run") != expected_run):
            raise ValueError(f"Native receipt is not bound to the registered physical attempt: {name}")
        if result["verified"]:
            run = Path(result["run"])
            identity = read(run / "run.json")
            pair = read(run / "pair.json")
            steps = Path(result["trace"]).read_text(encoding="utf-8").splitlines()
            if (
                result["run_id"] == slot["original_run_id"]
                or result["scoring_version"] != slot["scoring_version"]
                or identity["capture"]["max_steps"] != slot["request"]["max_steps"]
                or not 0 <= result["steps"] <= slot["request"]["max_steps"]
                or len(steps) != result["steps"]
                or not (run / "episode/reset.json").is_file()
            ):
                raise ValueError(f"Native run or limit differs from the registered smoke slot: {name}")
            result.update(
                state="success" if result["success"] else "valid_failure",
                host_evaluation=pair["host_evaluation"],
                original_run=slot["original_run"],
                original_run_id=slot["original_run_id"],
                version=slot["public"]["version"],
            )
        # Keep report references stable across relative and absolute CLI roots.
        for field in ("receipt", "run", "program", "pair", "trace", "native_program_result"):
            if result.get(field):
                path = Path(result[field]).resolve()
                result[field] = str(path.relative_to(frozen_capability.REPO)
                                    if path.is_relative_to(frozen_capability.REPO) else path)
        rows[name] = result
    return {
        "physical": physical,
        "panel": {"denominator": registered["denominator"],
                  "states": dict(Counter(row["state"] for row in rows.values())), "slots": rows},
    }


def close(root: Path) -> dict:
    """Settle the known requests and link the closed, separately metered fixture batch."""
    with _stage_lock(root), open_budget._lock(root):
        return _close(root)


def _close(root: Path) -> dict:
    config = read(root / open_budget.CONFIG)
    report = native_report(root)
    physical, panel = report["physical"], report["panel"]
    launched = physical["physical_launches"]
    if not (
        launched == panel["denominator"] == physical["native_run_ids_unique"]
        == physical["resets_with_receipt"] == physical["launch_exposure_upper_bound"]
        and not physical["unresolved_attempts"]
        and all(row["verified"] for row in panel["slots"].values())
    ):
        raise ValueError("The known-slot native endpoints and physical exposure must reconcile")

    fixture_dir = root / "rehearsal/fixture-batch"
    fixture = read(fixture_dir / "budget.json")
    exercise = read(fixture_dir / "report.json")
    synthetic = fixture["synthetic"]
    raw = open_budget.inspect(fixture_dir)
    recorded = synthetic["physical"]
    charges = open_actor.batch_status(fixture_dir / "actor-ledger-registration.json", fixture=True)
    interruption = recorded["recovery"]["interruption"]
    old_attempt, replacement = (raw["cases"].get(interruption[key], {}) for key in
                                ("original_attempt", "recovery_attempt"))
    if not (
        raw == read(fixture_dir / recorded["raw_status"])
        and raw["physical_launches"] == recorded["launches"] == exercise["synthetic"]["physical_launches"]
        and raw["states"]["terminal"] == recorded["terminal_receipts"]
        and {key: value["launched"] for key, value in raw["allocations"].items()} == recorded["allocations"]
        and recorded["allocations"]["facilities"] == recorded["recoveries"] == exercise["synthetic"]["physical_recoveries"]
        and {key: round(value, 6) for key, value in raw["observed_cost"].items()}
        == recorded["cost_including_interrupted"] == exercise["synthetic"]["physical_cost"]
        and raw["unresolved_attempts"] == 1 and old_attempt.get("state") == "launched_no_terminal"
        and old_attempt["run"] == interruption["original_native_run"]
        and open_budget.partial_cost(fixture_dir / old_attempt["run"]) == interruption["partial_cost_preserved"]
        and replacement.get("state") == "terminal" and replacement["allocation"] == "facilities"
        and read(fixture_dir / interruption["original_attempt"] / "request.json")
        == read(fixture_dir / interruption["recovery_attempt"] / "request.json")
        and charges["measured"] == synthetic["actor"]["measured"] == exercise["synthetic"]["actor_measured"]
        and not charges["bound_violations"] and not any(charges["inflight_upper"].values())
        and not any(charges["terminal_unmetered_upper"].values())
    ):
        raise ValueError("Fixture settlement differs from its physical or actor journals")
    parent = read(frozen_capability.REPO / config["parent_budget"])
    if not (
        fixture["status"] == "closed" and fixture["test_only"] is True
        and fixture["parent_budget"] == config["parent_budget"]
        and parent["status"] == "closed"
        and fixture["project_remaining"] == config["project_remaining_at_start"] == parent["project_remaining"]
        and not any(fixture["real"].values())
        and not synthetic["physical"]["unresolved"] and not synthetic["physical"]["reserved"]
        and not any(synthetic["actor"]["remaining_inflight_upper"].values())
        and not any(synthetic["actor"]["terminal_unmetered_upper"].values())
        and exercise["status"] == "passed"
        and exercise["real_eligibility"]["eligible"] is False
        and exercise["frozen_consumer"]["executable"] is False
    ):
        raise ValueError("The rehearsal must be closed with zero real or outstanding exposure")

    start = config["project_remaining_at_start"]
    remaining = {**start, "physical_launches": physical["project_physical_remaining_uncommitted"]}
    unused = physical["physical_remaining_uncommitted"]
    limits = config["limits"]
    ledger = {
        "id": config["id"], "status": "closed", "parent_budget": config["parent_budget"],
        "limits": limits, "allocations": physical["allocations"],
        "physical_launches": launched, "physical_native_resets": physical["resets_with_receipt"],
        "cost": physical["observed_cost"], "experiment_actor_entries": 0, "probes": 0,
        "experimental_usage": {"input": 0, "output": 0},
        "inflight_attempts": 0, "unresolved_attempts": 0, "facility_recovery_pending": 0,
        "unresolved_upper": dict.fromkeys(limits, 0), "closed_unused_slots": unused,
        "released_batch_authority": {**limits, "physical_launches": unused},
        "project_remaining_at_start": start, "project_remaining": remaining,
        "project_remaining_uncommitted": remaining,
        "panels": {"known_frozen_consumer_smoke": {
            "denominator": panel["denominator"], "states": panel["states"],
        }},
        "rehearsal": {
            "report": str((fixture_dir / "report.json").relative_to(root)),
            "ledger": str((fixture_dir / "budget.json").relative_to(root)),
            "evidence_grade": exercise["evidence_grade"], "real_usage": fixture["real"],
            "synthetic_physical_launches": synthetic["physical"]["launches"],
            "synthetic_physical_recoveries": synthetic["physical"]["recoveries"],
            "synthetic_physical_cost": synthetic["physical"]["cost_including_interrupted"],
            "synthetic_actor_measured": synthetic["actor"]["measured"],
        },
        "native_report": "native-report.json", "dispatch_journal": open_budget.DISPATCH,
        "checkpoint": "checkpoint.md",
    }
    budget = root / "budget.json"
    previous = read(budget)
    if previous["status"] == "closed":
        if previous != ledger or read(root / "native-report.json") != report:
            raise ValueError(f"Reconstructed settlement differs from the closed evidence at {root}")
    else:
        open_budget.require_open(root)
        atomic_json(root / "native-report.json", report)
        atomic_json(budget, ledger)
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "dispatch", "status", "close"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--slot", choices=SLOTS)
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    if args.report_file and args.report_file.resolve().is_relative_to(args.root.resolve()):
        parser.error("Write the review copy outside the registered batch")
    if args.action == "register":
        result = register(args.root)
    elif args.action == "dispatch":
        if args.slot is None:
            parser.error("dispatch requires --slot")
        result = dispatch(args.root, args.slot)
    elif args.action == "close":
        result = close(args.root)
    else:
        result = native_report(args.root)
    if args.report_file is not None:
        atomic_json(args.report_file, result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
