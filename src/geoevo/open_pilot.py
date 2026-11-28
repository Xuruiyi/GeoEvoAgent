"""Run the registered model-independent stages of the open-learning pilot."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import m2, m3_supplement, open_budget
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest
from geoevo.experiments import run as run_episode
from geoevo.m3_report import verified_rollout


@contextmanager
def _stage_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".execution.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def _engineering_ready(root: Path) -> None:
    if m3_supplement.read(root / "engineering/accepted.json")["passed"] is not True:
        raise ValueError("Complete the comparator's offline acceptance before physical development")


def develop(root: Path, config_path: Path, stage: str, *, run: bool) -> dict:
    config = m3_supplement.read(config_path)
    pilot = m3_supplement.read(root / open_budget.CONFIG)
    concurrency = pilot["concurrency"]
    workers = config["limits"].setdefault("workers", concurrency["simulation_default"])
    if type(workers) is not int or not 1 <= workers <= concurrency["simulation_max"]:
        raise ValueError("Development panel exceeds the registered simulation concurrency limit")
    if stage not in config["stages"] or Path(stage).name != stage or stage in {".", ".."}:
        raise ValueError("Choose a registered development stage directory")
    directory = root / "development" / stage
    with _stage_lock(directory):
        requests = m3_supplement.register(config, stage, directory)
        open_budget.check_seeds(root, (slot.seed for slot in requests))
        if not run:
            return {"registered": len(requests), "registration": str(directory / "registration.json")}
        _engineering_ready(root)
        entries = open_budget._entries(root)
        cases = [directory / slot.slot for slot in requests if not (directory / slot.slot).exists()]
        for case in cases:
            recorded = entries.get(case.resolve().relative_to(root.resolve()).as_posix())
            if recorded is not None and recorded["state"] == "admitted":
                open_budget.release_unsubmitted(root, case)
        open_budget.admit(root, "development", cases)
        return m3_supplement.execute(config, requests, directory)


def regression(root: Path, archive: Path) -> dict:
    _engineering_ready(root)
    output = root / "m2-regression"
    summary = output / "summary.json"
    source_dir = archive / "final-test/fresh-instance"
    original_path = source_dir / "receipt.json"
    original = m3_supplement.read(original_path)
    source = (archive / "frozen/program.py").read_text()
    if source != (source_dir / "program.py").read_text() or not verified_rollout(original_path, original):
        raise ValueError("The archived M2 final source and raw receipt disagree")
    if _runtime() != m3_supplement.read(archive / "frozen/runtime.json"):
        raise ValueError("The installed runtime differs from the M2 regression comparator")
    request = ExperimentRequest(**m3_supplement.read(source_dir / "request.json"))
    open_budget.check_seeds(root, (request.seed,))
    case = output / request.slot
    with _stage_lock(output):
        if summary.is_file():
            return m3_supplement.read(summary)
        receipt_path = case / "receipt.json"
        if receipt_path.is_file():
            receipt = m3_supplement.read(receipt_path)
        else:
            m2._backend(m3_supplement.read(archive / "frozen/config.json"))
            open_budget.admit(root, "m2_regression", [case])
            receipt = run_episode(request, source, output)
        fields = ("actual_q", "actual_u", "steps_executed", "tool_calls")
        matches = {key: receipt[key] == original[key] for key in fields}
        report = {
            "passed": verified_rollout(receipt_path, receipt) and receipt["task_success"] is True
            and receipt["run_id"] != original["run_id"] and all(matches.values()),
            "original_run_id": original["run_id"], "matches_original": matches,
            "original_receipt": str(original_path), "receipt": receipt,
        }
        atomic_json(summary, report)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register-development", "develop", "m2-regression"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage")
    parser.add_argument("--m2-archive", type=Path, default=Path("outputs/batch2/baseline-m2-parent-1"))
    args = parser.parse_args()
    if args.action == "m2-regression":
        result = regression(args.root, args.m2_archive)
    else:
        if not args.stage or not args.config:
            parser.error("Provide --stage and --config for the physical development panel")
        result = develop(args.root, args.config, args.stage, run=args.action == "develop")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("passed") is False or result.get("unresolved_slots"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
