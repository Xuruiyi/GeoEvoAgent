"""Bind GeoEvo work orders and inspect registered task evidence offline."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from cap_harness.artifacts import atomic_json
from geoevo import experiments, frozen_run, m3_supplement, open_actor, open_compare
from geoevo.m3_report import verified_rollout
from geoevo.m3_supplement import read
from geoevo.workorder import bind_workorder

M2_ARCHIVE = Path("outputs/batch2/baseline-m2-parent-1")


def workorder_request(worker_module: str, workorder: dict, **assignment) -> experiments.ExperimentRequest:
    """Resolve a public order to the existing task worker and host request schema."""
    if not isinstance(workorder, dict) or not isinstance(workorder.get("goal"), str):
        raise ValueError("A structured work order must identify one supported goal")
    goal = workorder["goal"]
    if assignment.get("goal", goal) != goal:
        raise ValueError("The host assignment and public work order must bind the same goal")
    order = bind_workorder(worker_module, goal, workorder)
    task = import_module(worker_module)
    if assignment.get("condition") not in task.CONDITIONS:
        raise ValueError(f"The host assignment requires a supported condition for {worker_module}")
    assignment.setdefault("version", task.VERSION)
    assignment.setdefault("max_steps", task.MAX_STEPS)
    assignment.setdefault("timeout_s", task.TIMEOUT_S)
    return experiments.ExperimentRequest.from_dict({**assignment, "goal": goal, "workorder": order})


def dispatch_workorder(worker_module: str, workorder: dict, source: str, output_root: Path, **assignment) -> dict:
    """Execute a bound order using the task's normal experiment worker."""
    request = workorder_request(worker_module, workorder, **assignment)
    return experiments.run(request, source, output_root, worker_module=worker_module)


def _check_binding(config, panel, task, stage, report_module):
    if config["task"] != panel["worker_module"] or config["task"] != task.WORKER_MODULE:
        raise ValueError("The comparison and physical panel must bind the same task worker")
    if set(config["groups"].values()) != set(panel["conditions"]):
        raise ValueError("The comparison and physical panel must bind the same conditions")
    for field in ("max_steps", "timeout_s"):
        if config[field] != panel["limits"][field]:
            raise ValueError(f"The comparison and physical panel limits differ: {field}")
    sources = {task.WORKER_MODULE, panel["policy_module"], report_module}
    if not sources <= set(panel["freeze_modules"]) or not sources <= set(config["task_sources"]):
        raise ValueError("Freeze the task, policy and native report in both entry points")
    if stage not in panel["stages"]:
        raise ValueError(f"Unknown registered stage: {stage}")


def _common_schedule(config, task):
    qs, us = open_compare._initial_pools(config, task)
    paths = [((q, q), (u, u)) for q, u in product(qs, us)]
    blocks = {
        name: open_compare._items(config, task, block, "common", paths, qs, us)
        for name, block in config["blocks"].items()
    }
    for source in dict.fromkeys(source for items in blocks.values() for _, source in items):
        open_compare._check_source(source)
    return tuple(qs), tuple(us), {
        name: [asdict(slot) for slot, _ in items] for name, items in blocks.items()
    }


def verify_native_result(receipt_path: Path, row: dict | None = None) -> dict:
    """Verify one completed slot and return its native execution and host score."""
    row = read(receipt_path) if row is None else row
    if not verified_rollout(receipt_path, row):
        raise ValueError(f"Native outcome disagrees with the completed receipt: {receipt_path}")
    run = receipt_path.parent.parent / row["run_dir"]
    identity = run / "run.json"
    if read(identity).get("status") != "finalized":
        raise ValueError(f"Run has no native terminal manifest: {identity}")
    pair = run / "pair.json"
    return {
        "native_run": str(run),
        "native_manifest": str(identity),
        "native_outcome": str(run / "outcome.json"),
        "host_evaluation_file": str(pair),
        "host_score": read(pair)["host_evaluation"],
    }


def _representative(archive, slot, worker, checked):
    item = m3_supplement.raw(slot, archive)
    row = item["receipt"]
    if (
        row["worker_module"] != worker or not item["verified"] or not checked["verified"]
        or checked["raw_run"] != row["run_dir"]
    ):
        raise ValueError(f"The representative request has no matching native score: {slot.slot}")
    path = archive / row["run_dir"]
    pair = read(path / "pair.json")
    return {
        "request": str(archive / slot.slot / "request.json"),
        "receipt": str(archive / slot.slot / "receipt.json"),
        "frozen_program": str(archive / "frozen-source" / f"{slot.u}.py"),
        "native_run": str(path),
        "run_id": row["run_id"],
        "public_entry": str(path / pair["public_entry_frames"]) if pair["public_entry_frames"] else None,
        "planned_q_u": [slot.q, slot.u],
        "actual_q_u": [row["actual_q"], row["actual_u"]],
        "q_started": row["q_started"],
        "u_started": row["u_started"],
        "q_response_valid": row["q_response_valid"],
        "policy_response_m": row["response"],
        "task_success": row["task_success"],
        "host_endpoint_success": item["host"]["endpoint_success"],
        "constraints": row["constraints"],
        "termination_reason": row["termination_reason"],
        "steps": row["steps_executed"],
        "public_calls": row["tool_calls"],
        "host_terminal": str(path / "pair.json"),
        "native_outcome": str(path / "outcome.json"),
        "native_score": checked,
    }


def _archive_evidence(archive, stage, panel, slots, representative, report_module):
    registration = archive / "registration.json"
    schedule = archive / "schedule.json"
    if read(registration) != {**panel, "active_stage": stage}:
        raise ValueError("The physical archive registration differs from the selected panel or stage")
    if read(schedule) != [asdict(slot) for slot in slots]:
        raise ValueError("The physical archive schedule differs from the configured goal, version or slots")
    selected = next((slot for slot in slots if slot.slot == representative), None)
    if selected is None:
        raise ValueError(f"The representative request must be a registered slot: {representative}")
    with tempfile.TemporaryDirectory(prefix="geoevo-intake-score-") as directory:
        score_file = Path(directory) / "score.json"
        if frozen_run.restore(archive, report=(report_module, score_file)):
            raise ValueError(f"The physical archive could not be restored: {archive}")
        scoring = read(score_file)

    cases = {case["slot"]: case for case in scoring["cases"]}
    if (
        tuple(cases) != tuple(slot.slot for slot in slots)
        or len(scoring["cases"]) != len(slots)
        or scoring["source_summary_matches"] is not True
    ):
        raise ValueError("The frozen scorer did not reproduce the original registered denominator")
    paths = defaultdict(list)
    for slot in slots:
        paths[slot.u].append(cases[slot.slot])
    totals = {
        name: {
            "registered": len(rows),
            "verified": sum(row["verified"] for row in rows),
            "clean_success": sum(row["clean"] for row in rows),
            "control_steps": sum(row["steps"] or 0 for row in rows),
            "program": str(archive / "frozen-source" / f"{name}.py"),
        }
        for name, rows in paths.items()
    }
    cells = defaultdict(set)
    for slot in slots:
        cells[slot.u].add((slot.seed, slot.condition, slot.repeat))
    comparable = len({frozenset(entries) for entries in cells.values()}) == 1
    clean_paths = [
        name for name, stats in totals.items()
        if comparable and stats["clean_success"] == stats["registered"] == stats["verified"]
    ]
    strongest = min(
        clean_paths,
        key=lambda name: (totals[name]["control_steps"], name), default=None,
    )
    return {
        "origin": "historical_native",
        "registration": str(registration),
        "schedule": str(schedule),
        "runtime": str(archive / "runtime.json"),
        "scoring_source": str(archive / "frozen-source" / f"{report_module}.py"),
        "passed_physical_research_gate": scoring["passed_task_gate"],
        "measurement_resolution_m": scoring["response_resolution_m"],
        "paths": totals,
        "lowest_step_fully_successful_path_in_matched_panel": strongest,
        "representative": _representative(archive, selected, panel["worker_module"], cases[selected.slot]),
    }


def check(comparison_config, panel_config, stage, actor_config, *, archive=None, slot=None, scorer=None):
    """Plan the ordinary bindings, optionally proving them against archived native evidence."""
    if (archive is None) != (slot is None):
        raise ValueError("Supply both the physical archive and its representative slot")
    comparison = read(comparison_config)
    panel = read(panel_config)
    comparison["actor"] = read(actor_config)
    open_compare._validate(comparison)
    task = open_compare._task(comparison)
    comparison.setdefault("max_steps", task.MAX_STEPS)
    comparison.setdefault("timeout_s", task.TIMEOUT_S)
    scorer = scorer or getattr(task, "QUALIFICATION_MODULE", f"{task.__name__}_report")
    _check_binding(comparison, panel, task, stage, scorer)
    qs, us, common = _common_schedule(comparison, task)
    parent, parent_source = open_compare._parent(comparison, task)
    with tempfile.TemporaryDirectory(prefix="geoevo-intake-plan-") as directory:
        scratch = Path(directory)
        slots = m3_supplement.register(panel, stage, scratch)
        if (scratch / "frozen-source/strong.py").read_text(encoding="utf-8") != parent_source:
            raise ValueError("The physical panel's strong program differs from the comparison parent")

    evidence = (
        _archive_evidence(archive.resolve(), stage, panel, slots, slot, scorer)
        if archive is not None else None
    )
    return {
        "mode": "offline_only",
        "new_simulator_starts": 0,
        "new_experiment_actor_entries": 0,
        "task": task.WORKER_MODULE,
        "task_version": task.VERSION,
        "goal": task.GOAL,
        "goal_language": task.TASK.language,
        "public_contract": task.PUBLIC_API.strip(),
        "policy": panel["policy_module"],
        "scorer": scorer,
        "limits": panel["limits"],
        "registered_criteria": panel["criteria"],
        "initial_q": qs,
        "initial_u": us,
        "common_parent": asdict(parent),
        "physical_schedule": [asdict(item) for item in slots],
        "comparison_common_schedule": common,
        "comparison_partitions": comparison["blocks"],
        "comparison_allocation": comparison["allocation"],
        "physical_freeze_modules": panel["freeze_modules"],
        "comparison_freeze_modules": comparison["task_sources"],
        "archive_evidence": evidence,
    }


_M2_CHECK = """\
from dataclasses import asdict
import json
from pathlib import Path
import sys

archive, repository = map(Path, sys.argv[1:])
snapshot = archive / "runtime/src"
sys.path.insert(0, str(snapshot))
from geoevo import evaluation, m2

if Path(m2.__file__).resolve().parent != snapshot / "geoevo":
    raise ValueError("Expected the original M2 execution entry point")
evaluation._REPO = repository
frozen = evaluation.recover(archive / "frozen")
request, _ = m2._case(
    "fresh-instance", frozen.artifact, frozen.config,
    seed=frozen.config["frozen_evaluation_seed"], partition="final-test",
)
print(json.dumps({"artifact": frozen.artifact.manifest(), "request": asdict(request)}))
"""


def check_m2(archive: Path) -> dict:
    """Recover the archived slider binding and verify its original parent-1 receipt."""
    archive = archive.resolve()
    repository = Path(__file__).resolve().parents[2]
    recovered = json.loads(subprocess.check_output(
        [sys.executable, "-IB", "-c", _M2_CHECK, str(archive), str(repository)], text=True,
    ))
    path = archive / "final-test/fresh-instance/receipt.json"
    row = read(path)
    run = archive / "final-test" / row["run_dir"]
    outcome = (
        row["version"], row["actual_q"], row["actual_u"], row["task_success"],
        row["steps_executed"], row["tool_calls"],
    )
    if (
        outcome != ("parent-1", "empty", "full", True, 202, 11)
        or read(path.with_name("request.json")) != recovered["request"]
        or (archive / "frozen/program.py").read_bytes() != path.with_name("program.py").read_bytes()
        or not verified_rollout(path, row)
    ):
        raise ValueError("The archived M2 parent-1 request, frozen program and native receipt disagree")
    return {
        "mode": "offline_only",
        "origin": "historical_native",
        "new_simulator_starts": 0,
        "entry_point": str(archive / "runtime/src/geoevo/m2.py"),
        "historical_native_run": str(run),
        "receipt": str(path),
        "outcome": dict(zip(
            ("version", "actual_q", "actual_u", "task_success", "steps", "public_calls"), outcome,
        )),
        **recovered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    task = commands.add_parser("check")
    task.add_argument("--comparison-config", type=Path, required=True)
    task.add_argument("--panel-config", type=Path, required=True)
    task.add_argument("--stage", required=True)
    task.add_argument("--actor-config", type=Path, default=open_actor.DEFAULT_CONFIG)
    task.add_argument("--scorer", help="Override the report module declared by the task")
    task.add_argument("--archive", type=Path)
    task.add_argument("--slot")
    m2 = commands.add_parser("m2-check")
    m2.add_argument("--archive", type=Path, default=M2_ARCHIVE)
    for command in (task, m2):
        command.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    if args.report_file and args.archive and args.report_file.resolve().is_relative_to(args.archive.resolve()):
        parser.error("Write the check report outside the original physical archive")
    if args.command == "m2-check":
        result = check_m2(args.archive)
    else:
        result = check(
            args.comparison_config, args.panel_config, args.stage, args.actor_config,
            archive=args.archive, slot=args.slot, scorer=args.scorer,
        )
    if args.report_file:
        atomic_json(args.report_file, result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
