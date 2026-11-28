"""Journal physical starts for the decision-window program before dispatching a worker."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import open_budget
from geoevo.experiments import run as run_episode
from geoevo.m3_supplement import read, register
from geoevo.open_pilot import _stage_lock

DEFAULT_ROOT = Path("outputs/decision-window-program")
DEFAULT_CONFIG = Path("configs/geoevo/decision-window-program.json")
NATIVE_RECORDS = (
    "outcome.json", "pair.json", "episode/reset.json", "episode/steps.jsonl",
    "episode/public-entry.npz", "evaluation/button-native.json",
    "evaluation/button-integrators.jsonl",
)
GATE_ALLOCATIONS = {
    "development-screen": "b_screen",
    "development-cross": "b_cross",
    "development-cross-repetition": "b_cross",
    "confirmation-independent": "b_independent",
    "development-diagnostic": "b_diagnostic_recovery",
}


def initialize(root: Path, config_path: Path = DEFAULT_CONFIG) -> dict:
    config = read(config_path)
    parent = read(Path(config["parent_budget"]))
    settlement = read(Path(config["offline_settlement"]))["settlement"]
    if (
        parent["status"] != "closed"
        or parent["unresolved_attempts"]
        or parent["facility_recovery_pending"]
        or settlement["status"] != "closed"
        or settlement["parent"] != config["parent_budget"]
        or settlement["project_remaining"] != parent["project_remaining_uncommitted"]
        or any(settlement["new_usage"].values())
    ):
        raise ValueError("The physical balance and zero-usage offline settlement must reconcile")
    if any(
        sum(row[key] for row in config["model_allocation"].values()) != config["limits"][key]
        for key in ("experiment_actor_entries", "input", "output")
    ):
        raise ValueError("The two model allocations must reconcile with the hard cap")
    return open_budget.initialize(root, config_path)


def run_admitted(
    root: Path,
    allocation: str,
    cases: list[Path],
    execute: Callable[[Path], dict],
    *,
    workers: int = 1,
) -> list[dict]:
    """Run a frozen wave. Pending native runs in this allocation require reconciliation."""
    root = root.resolve()
    cases = [path.resolve() for path in cases]
    with _stage_lock(root):
        open_budget.require_open(root)
        config = read(root / open_budget.CONFIG)
        if not 1 <= workers <= config["concurrency"]["simulation_max"]:
            raise ValueError("Physical wave exceeds the registered concurrency")
        if allocation == "a_confirmation" and (len(cases) != 1 or workers != 1):
            raise ValueError("A requires one registered slot followed by its terminal review")

        entries = open_budget._entries(root)
        for path in cases:
            entry = entries.get(path.relative_to(root).as_posix())
            if entry is not None and entry["state"] == "admitted" and not path.exists():
                open_budget.release_unsubmitted(root, path)
        status = open_budget.inspect(root)
        if any(
            row["allocation"] == allocation and row["state"] not in {"terminal", "unsubmitted"}
            for row in status["cases"].values()
        ):
            raise ValueError(f"Reconcile original native identity and partial evidence in {allocation}")
        if len(cases) > min(status["physical_remaining_uncommitted"], status["project_physical_remaining_uncommitted"]):
            raise ValueError("The current program or project balance cannot cover this wave")

        os.environ.pop("EGL_PLATFORM", None)
        os.environ.update(config["backend_environment"])
        open_budget.admit(root, allocation, cases)
        if workers == 1:
            return [execute(path) for path in cases]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(execute, cases))


def receipt_index(root: Path, physical: dict) -> list[dict]:
    rows = []
    for case, entry in physical["cases"].items():
        receipt = read(root / entry["receipt"]) if entry["receipt"] else {}
        run = Path(entry["run"]) if entry["run"] else None
        rows.append({
            "case": case,
            **entry,
            "slot": receipt.get("case_id"),
            "seed": receipt.get("seed"),
            "condition": receipt.get("condition"),
            "run_id": receipt.get("run_id"),
            "worker_status": receipt.get("status"),
            "cost": {key: receipt.get(key) for key in open_budget.COST_FIELDS},
            "native_records": [str(run / name) for name in NATIVE_RECORDS if run and (root / run / name).is_file()],
        })
    return rows


def run_gate_panel(root: Path, panel: Path) -> list[dict]:
    panel = panel.resolve()
    panel.relative_to(root / "b")
    activation = read(panel / "activation.json")
    stage = activation["stage"]
    allocation = GATE_ALLOCATIONS[stage]
    if not activation["basis"] or activation["allocation"] != allocation:
        raise ValueError("Gate panel requires a recorded activation basis and its corresponding allocation")
    config = read(root / open_budget.CONFIG)
    registered = read(panel / "registration.json")
    if registered["active_stage"] != stage:
        raise ValueError("Gate activation and frozen panel stage differ")
    requests = register(registered, stage, panel)
    if not requests or len(requests) > config["physical_allocation"][allocation]:
        raise ValueError("Gate panel has an invalid frozen slot count")
    open_budget.check_seeds(root, (item.seed for item in requests))
    sources = {item.u: (panel / "frozen-source" / f"{item.u}.py").read_text(encoding="utf-8")
               for item in requests}
    by_path = {panel / item.slot: item for item in requests}
    if len(by_path) != len(requests):
        raise ValueError("Duplicate gate slot in the frozen panel")
    accounted = open_budget.inspect(root)["cases"]
    for path in by_path:
        row = accounted.get(path.relative_to(root).as_posix())
        if path.exists() and (row is None or row["state"] != "terminal"):
            raise ValueError(f"Reconcile existing evidence before executing this panel: {path}")
    remaining = [path for path in by_path if not path.exists()]
    if remaining:
        run_admitted(
            root, allocation, remaining,
            lambda path: run_episode(by_path[path], sources[by_path[path].u], panel,
                                     worker_module=registered["worker_module"]),
            workers=config["concurrency"]["simulation_default"],
        )
    return [read(path / "receipt.json") for path in by_path]


def advance_b3(root: Path, *, one_slot: bool) -> dict:
    from geoevo import decision_window_b3

    branch = root / "a"
    schedule = {item["slot"]: item for item in read(branch / "schedule.json")}
    open_budget.check_seeds(root, (item["seed"] for item in schedule.values()))
    result = decision_window_b3.review(branch)
    for _ in range(1 if one_slot else len(schedule)):
        slot = result["next_slot"]
        if slot is None:
            break
        run_admitted(root, "a_confirmation", [branch / slot],
                     lambda path: decision_window_b3.run_slot(branch, path.name))
        result = decision_window_b3.review(branch)
        atomic_json(branch / "results.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "status", "a-next", "a-run", "b-panel"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "init":
        with _stage_lock(root):
            initialize(root, args.config)
        result = open_budget.inspect(root)
    elif args.action == "status":
        result = open_budget.inspect(root)
    elif args.action == "b-panel":
        if args.panel is None:
            parser.error("--panel is required when running a frozen gate panel")
        result = run_gate_panel(root, args.panel)
    else:
        result = advance_b3(root, one_slot=args.action == "a-next")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
