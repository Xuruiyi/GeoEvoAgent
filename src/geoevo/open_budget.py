"""Admission and native receipt accounting for the bounded open-learning pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.m3_supplement import read, write_frozen

DEFAULT_CONFIG = Path("configs/geoevo/open-pilot.json")
CONFIG = "pilot-registration.json"
DISPATCH = "physical-dispatch.json"
COST_FIELDS = ("steps_executed", "simulator_duration_s", "tool_calls", "wall_s")


def closed_project_balance(settlement: dict) -> dict:
    """Read a reconciled project balance from either settlement format."""
    current = settlement.get("project_remaining")
    legacy = settlement.get("closed_balance")
    balance = current if current is not None else legacy
    if (
        settlement.get("status") != "closed" or settlement.get("unresolved") != 0
        or any(settlement.get(field, 0) != 0 for field in
               ("inflight", "outstanding_reservation", "facility_recovery_pending"))
        or (current is not None and settlement.get("outstanding_reservation") != 0)
        or (current is None and (settlement.get("inflight") != 0 or settlement.get("facility_recovery_pending") != 0))
        or (legacy is not None and legacy != balance)
        or not isinstance(balance, dict) or "physical_launches" not in balance
        or any(type(value) is not int or value < 0 for value in balance.values())
    ):
        raise ValueError("The parent must have a closed project balance with no outstanding attempts or reservations")
    return balance


def initialize(root: Path, path: Path = DEFAULT_CONFIG) -> dict:
    config = read(path)
    if read(Path(config["parent_checkpoint"]))["project_remaining"] != config["project_remaining_at_start"]:
        raise ValueError("Start balance differs from the inherited project checkpoint")
    parent_budget = read(Path(config["parent_budget"]))
    remaining = parent_budget.get("project_remaining_uncommitted", parent_budget.get("project_remaining"))
    if remaining != config["project_remaining_at_start"]:
        raise ValueError("Start balance differs from the inherited original receipts")
    if any(type(limit) is not int or limit < 0 or limit > remaining[key]
           for key, limit in config["limits"].items()):
        raise ValueError("The pilot hard limits must fit the inherited project balance")
    if sum(config["physical_allocation"].values()) != config["limits"]["physical_launches"]:
        raise ValueError("The initial physical allocation must reconcile with the hard cap")
    formal = read(Path(config["formal_registration"]))["formal_evaluation_holdout"]
    seeds = formal["seeds_by_condition_and_button_center_y_sign"]
    config["formal_excluded_seeds"] = sorted(seed for group in seeds.values() for cell in group.values() for seed in cell)
    write_frozen(root / CONFIG, (json.dumps(config, indent=2, sort_keys=True) + "\n").encode())
    return config


@contextmanager
def _lock(root: Path):
    with (root / ".physical-dispatch.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _entries(root: Path) -> dict:
    path = root / DISPATCH
    return read(path) if path.is_file() else {}


def registered(root: Path, case: Path) -> bool:
    key = case.resolve().relative_to(root.resolve()).as_posix()
    return _entries(root).get(key, {}).get("state") == "admitted"


def check_seeds(root: Path, seeds: Iterable[int]) -> None:
    formal = read(root / CONFIG)["formal_excluded_seeds"]
    if set(formal).intersection(seeds):
        raise ValueError("Physical assignments overlap a formal holdout seed")


def require_open(root: Path) -> None:
    budget = root / "budget.json"
    if budget.is_file() and read(budget).get("status") != "active":
        raise ValueError("This program is settled. Use a newly authorized batch for additional starts")


def _start_time(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def admit(root: Path, allocation: str, cases: list[Path]) -> None:
    """Reserve exactly the new physical attempts before any worker can start."""
    if not cases:
        return
    root = root.resolve()
    config = read(root / CONFIG)
    paths = [path.resolve().relative_to(root).as_posix() for path in cases]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate physical attempts in the launch batch")
    limits = config["physical_allocation"]
    launch_limit = (config["fixture_launches"] if config.get("evidence_class") == "synthetic"
                    and "fixture_launches" in config else config["limits"]["physical_launches"])
    with _lock(root):
        require_open(root)
        entries = _entries(root)
        if any(path in entries and entries[path]["state"] != "unsubmitted" for path in paths):
            raise ValueError("Reconcile the original physical attempt before submitting it again")
        if any((root / path).exists() for path in paths):
            raise ValueError("New physical attempts require unused output directories")
        current = Counter(entry["allocation"] for entry in entries.values() if entry["state"] != "unsubmitted")
        if current[allocation] + len(paths) > limits[allocation]:
            raise ValueError(f"Physical allocation exceeded for {allocation}")
        other_reserves = sum(limit - current[key] for key, limit in limits.items() if key != allocation)
        if sum(current.values()) + len(paths) + other_reserves > launch_limit:
            raise ValueError("Insufficient hard launch balance after reserving the other phases")
        pid = os.getpid()
        for path in paths:
            history = entries.get(path, {}).get("unsubmitted_dispatches", [])
            entries[path] = {"allocation": allocation, "state": "admitted", "pid": pid,
                             "pid_start": _start_time(pid), "unsubmitted_dispatches": history}
        atomic_json(root / DISPATCH, entries)


def release_unsubmitted(root: Path, case: Path) -> None:
    """Release a reservation only after the launcher exited before starting this case."""
    root = root.resolve()
    path = case.resolve().relative_to(root).as_posix()
    with _lock(root):
        entries = _entries(root)
        entry = entries[path]
        if (root / path).exists() or _start_time(entry["pid"]) == entry["pid_start"]:
            raise ValueError("Case has a live launcher or host-side launch evidence")
        if entry["state"] == "admitted":
            history = entry["unsubmitted_dispatches"]
            history.append({key: entry[key] for key in ("pid", "pid_start")})
            entry["state"] = "unsubmitted"
            atomic_json(root / DISPATCH, entries)


def partial_cost(run: Path) -> dict:
    """Read a partial trajectory without changing the live native record."""
    outcome = run / "outcome.json"
    if outcome.is_file():
        return read(outcome)
    steps = run / "episode/steps.jsonl"
    if not steps.is_file():
        return {}
    last = {"step_index": 0, "simulator_time_s": 0.0}
    with steps.open(encoding="utf-8") as handle:
        for line in handle:
            if line.endswith("\n"):
                last = json.loads(line)
    return {"steps_executed": last["step_index"], "simulator_duration_s": last["simulator_time_s"]}


def inspect(root: Path) -> dict:
    """Count confirmed launches, partial trajectories and outstanding reservations separately."""
    config = read(root / CONFIG)
    entries = _entries(root)
    costs = dict.fromkeys(COST_FIELDS, 0)
    states = Counter()
    allocations = {key: {"limit": limit, "launched": 0, "reserved_without_proof": 0}
                   for key, limit in config["physical_allocation"].items()}
    native_ids = set()
    resets = 0
    cases = {}
    for path, dispatch in entries.items():
        case = root / path
        receipt = case / "receipt.json"
        runs = sorted(case.glob("*/run-*"))
        if len(runs) > 1:
            raise ValueError(f"More than one native run at {case}")
        run = runs[0] if runs else None
        if receipt.is_file():
            row = read(receipt)
            state = "terminal"
            if row["run_id"] != (run.name if run else None):
                raise ValueError(f"Native and outer run identity disagree at {case}")
        elif run is not None:
            row = partial_cost(run)
            state = "native_terminal_without_receipt" if (run / "outcome.json").is_file() else "launched_no_terminal"
        else:
            row = {}
            state = "unsubmitted" if dispatch["state"] == "unsubmitted" else "reserved_without_proof"
        allocation = allocations[dispatch["allocation"]]
        if state == "terminal" or run is not None:
            allocation["launched"] += 1
        elif state == "reserved_without_proof":
            allocation["reserved_without_proof"] += 1
        for key in COST_FIELDS:
            costs[key] += row.get(key) or 0
        if run is not None:
            if run.name in native_ids:
                raise ValueError(f"Duplicate native physical identity: {run.name}")
            native_ids.add(run.name)
            resets += (run / "episode/reset.json").is_file()
            model_log = run / "trace/model/turns.jsonl"
            if model_log.is_file() and model_log.stat().st_size:
                raise ValueError(f"Unexpected model traffic inside a physical worker: {model_log}")
        request = case / "request.json"
        if request.is_file() and read(request)["seed"] in config["formal_excluded_seeds"]:
            raise ValueError(f"An attempt uses a formal holdout seed: {case}")
        states[state] += 1
        cases[path] = {"state": state, "allocation": dispatch["allocation"],
                       "run": str(run.relative_to(root)) if run else None,
                       "receipt": str(receipt.relative_to(root)) if receipt.is_file() else None}
    launched = sum(row["launched"] for row in allocations.values())
    held = states["reserved_without_proof"]
    return {
        "physical_launches": launched,
        "resets_with_receipt": resets,
        "native_run_ids_unique": len(native_ids),
        "launch_exposure_upper_bound": launched + held,
        "physical_remaining_uncommitted": config["limits"]["physical_launches"] - launched - held,
        "project_physical_remaining_uncommitted": config["project_remaining_at_start"]["physical_launches"] - launched - held,
        "unresolved_attempts": held + states["launched_no_terminal"] + states["native_terminal_without_receipt"],
        "states": dict(states), "allocations": allocations, "observed_cost": costs, "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "status", "release-unsubmitted"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", type=Path)
    args = parser.parse_args()
    if args.action == "init":
        initialize(args.root, args.config)
    elif args.action == "release-unsubmitted":
        if args.case is None:
            parser.error("--case is required when releasing an unsubmitted reservation")
        release_unsubmitted(args.root, args.case)
    report = inspect(args.root)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
