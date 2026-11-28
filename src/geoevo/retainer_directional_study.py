"""Prepare the 40-slot qualification draft and dispatch only synthetic rehearsals."""

from __future__ import annotations

import argparse
import ast
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from cap_harness.artifacts import atomic_json
from cap_harness.runtime import _ProgramValidator
from geoevo import evaluation, experiments, frozen_run, open_budget
from geoevo.comparison_evidence import action_comparison, endpoint, match_entry
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import (
    CONDITIONS,
    MAX_STEPS,
    PASSIVE_SETTINGS,
    TIMEOUT_S,
    WORKER_MODULE,
    public_workorder,
)
from geoevo.retainer_directional_policy import (
    CANDIDATES,
    DIRECTIONS,
    GOALS,
    INSPECTION,
    LEFT,
    PROGRAMS,
    RIGHT,
    SCORING_VERSION,
    VERSION,
    source_for,
)
from geoevo.retainer_directional_score import score
from geoevo.task_intake import workorder_request

REPO = Path(os.environ.get("GEOEVO_DIRECTIONAL_REPOSITORY", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = Path("configs/geoevo/retainer-directional-qualification.json")
KIND = "geoevo-retainer-directional-qualification-v1"
FIXTURE_WORKER = "geoevo.retainer_directional_fixture"
MODULES = (
    "geoevo.retainer_directional", "geoevo.retainer_directional_policy", "geoevo.retainer_directional_score",
    "geoevo.retainer_directional_study", "geoevo.retainer_policy", "geoevo.retainer_task",
    "geoevo.m3_task_policy", "geoevo.robosuite_bridge", "geoevo.experiments", "geoevo.comparison_evidence",
    "geoevo.task_intake", "geoevo.workorder", "geoevo.workorder_events", "geoevo.m3_report",
    "geoevo.evaluation", FIXTURE_WORKER,
)
SLOTS = {"source-development": 8, "source-qualification": 8, "target-qualification": 24}
LIMITS = {"physical_launches": 40, "control_steps": 44000, "worker_seconds": 8400,
          "experiment_actor_entries": 0, "probes": 0, "real_robot_runs": 0, "facility_recovery": 0}
FIXTURE_CASES = (
    ("retained", INSPECTION, "A"), ("retained", INSPECTION, "B"),
    ("returning", INSPECTION, "A"), ("returning", INSPECTION, "B"),
    ("returning", LEFT, "C"), ("retained", RIGHT, "C"),
)


def _runtime():
    repository = os.environ.get("GEOEVO_DIRECTIONAL_REPOSITORY")
    if repository is not None:
        evaluation._REPO = Path(repository)
    return evaluation._runtime()


def _freeze_json(path, value):
    write_frozen(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def _assignment(seed, condition, goal, program, partition):
    slot = f"{seed}-{condition}-{goal}-{program}"
    request = workorder_request(
        WORKER_MODULE, public_workorder(goal), slot=slot, seed=seed, condition=condition,
        partition=partition, q="closed_entry", u=program,
    )
    return request.to_dict()


def _schedule(config):
    if config["evidence_class"] == "synthetic":
        return [_assignment(0, condition, goal, program, "directional-fixture")
                for condition, goal, program in FIXTURE_CASES]
    requests = []
    for partition in config.get("partition_slots", SLOTS):
        target = partition == "target-qualification"
        goals = tuple(DIRECTIONS) if target else (INSPECTION,)
        programs = PROGRAMS if target else tuple(CANDIDATES)
        requests.extend(_assignment(*case, partition) for case in
                        product(config["layouts"][partition], CONDITIONS, goals, programs))
    return requests


def registration_design(path, *, partitions=SLOTS, limits=LIMITS):
    """Read the inherited closure and verify the registered panel."""
    config = read(path)
    parent = read(REPO / config["parent_settlement"])
    balance = open_budget.closed_project_balance(parent)
    prior = read(REPO / config["exclusion_registration"])
    history = config.get("historical_layout_exclusions")
    historical = set(read(REPO / history)["excluded_seeds"]) if history else set()
    excluded = sorted(set(prior["formal_excluded_seeds"]) | set(prior["all_layouts"]) | historical)
    layouts = config["layouts"]
    seeds = [value for row in layouts.values() for value in row]
    if (
        set(layouts) != set(partitions) or any(len(row) != 2 for row in layouts.values())
        or any(type(seed) is not int or seed < 1 for seed in seeds)
        or len(set(seeds)) != 2 * len(partitions) or set(seeds).intersection(excluded)
        or config["slot_limits"] != {"max_steps": MAX_STEPS, "timeout_s": TIMEOUT_S}
        or config["proposed_limits"] != limits or balance["physical_launches"] < limits["physical_launches"]
    ):
        raise ValueError("Draft must match the v2 limits, isolated layouts, and closed project balance")
    return config, balance, excluded


def prepare(path, root, *, fixture=False):
    """Freeze the complete engineering draft or the zero-physics rehearsal."""
    config, balance, excluded = registration_design(path)
    config = {
        **config, "kind": KIND, "evidence_class": "synthetic" if fixture else "registration_draft",
        "physical_authority": 0, "task_version": VERSION, "scoring_version": SCORING_VERSION,
        "worker": FIXTURE_WORKER if fixture else WORKER_MODULE, "modules": MODULES, "partition_slots": SLOTS,
        "known_excluded_layouts": excluded, "project_remaining_at_start": balance,
        "workorders": {goal: public_workorder(goal) for goal in GOALS},
        "passive_settings_stiffness_n_per_m_and_friction_n": PASSIVE_SETTINGS,
        "candidate_strokes_m": CANDIDATES,
        "qualification_pending": {
            "authorization": "Separate physical registration and approval",
            "development": "Estimate public RGB-D error and confirm legal source paths",
            "independent_gates": "Freeze task-relevant effect resolution, then check both source effects, "
                                 "goal-dependent target tradeoff and repeatable C gap",
        },
    }
    schedule = _schedule(config)
    with _stage_lock(root):
        _freeze_json(root / "registration.json", config)
        _freeze_json(root / "schedule.json", schedule)
        _freeze_json(root / "runtime.json", _runtime())
        for name in MODULES:
            module = import_module(name)
            write_frozen(root / "frozen-source" / f"{name}.py", Path(module.__file__).read_bytes())
        for program in PROGRAMS:
            source = source_for(program)
            tree = ast.parse(source)
            _ProgramValidator().visit(tree)
            compile(tree, f"{program}.py", "exec")
            write_frozen(root / "programs" / f"{program}.py", source.encode())
    return {"registration": str(root / "registration.json"), "registered": len(schedule),
            "physical_authority": 0, "evidence_class": config["evidence_class"]}


def _load(root):
    config = read(root / "registration.json")
    schedule = read(root / "schedule.json")
    if read(root / "runtime.json") != _runtime():
        raise ValueError("Installed runtime differs from the frozen directional registration")
    if (
        config["kind"] != KIND or config["physical_authority"] != 0
        or config["task_version"] != VERSION or config["scoring_version"] != SCORING_VERSION
        or tuple(config["modules"]) != MODULES or schedule != _schedule(config)
    ):
        raise ValueError("Directional registration, schedule and frozen scorer disagree")
    for program in PROGRAMS:
        if (root / "programs" / f"{program}.py").read_text(encoding="utf-8") != source_for(program):
            raise ValueError(f"Directional compiled program differs: {program}")
    return config, schedule


def report(root):
    """Recompute the registered denominator and every available original score."""
    config, schedule = _load(root)
    rows = []
    for assignment in schedule:
        path = root / assignment["slot"] / "receipt.json"
        if not path.is_file():
            rows.append({"assignment": assignment, "state": "not_started"})
            continue
        record = endpoint(
            path, assignment=assignment, program=root / "programs" / f"{assignment['u']}.py",
            score=score, evidence_class=config["evidence_class"],
        )
        rows.append({"assignment": assignment, **record})
    pairs = {}
    for condition in CONDITIONS:
        matched = [row for row in rows if row.get("verified") and row["condition"] == condition
                   and row["goal"] == INSPECTION]
        if len(matched) == 2:
            entry = match_entry(*matched, before_q=True)
            pairs[condition] = {
                "matched_entry": entry,
                **(action_comparison(*matched) if entry["matched"] else {}),
            }
    return {
        "evidence_class": config["evidence_class"], "task_version": VERSION, "scoring_version": SCORING_VERSION,
        "registered": len(rows), "scored": sum(row.get("verified", False) for row in rows),
        "successes": sum(row.get("success", False) for row in rows),
        "simulator_starts": 0, "model_entries": 0, "source_pairs": pairs, "rows": rows,
    }


def _require_fixture(config):
    if config["evidence_class"] != "synthetic" or config["worker"] != FIXTURE_WORKER:
        raise ValueError("The 40-slot draft requires a new authorized physical registration")


def _run_fixture(root):
    config, schedule = _load(root)
    _require_fixture(config)
    # Serialize creation of the original cases. An interrupted case is preserved
    # where its requests, receipts and partial trace already live.
    with _stage_lock(root):
        for assignment in schedule:
            case = root / assignment["slot"]
            if not case.exists():
                request = experiments.ExperimentRequest.from_dict(assignment)
                source = (root / "programs" / f"{request.u}.py").read_text(encoding="utf-8")
                experiments.run(request, source, root, worker_module=FIXTURE_WORKER)
        evidence = report(root)
        atomic_json(root / "report.json", evidence)
    return evidence


def _snapshot_action(root, action):
    config = read(root / "registration.json")
    if tuple(config["modules"]) != MODULES:
        raise ValueError("Unexpected archive modules for directional readback")
    with frozen_run.snapshot_sources(REPO, root / "frozen-source", MODULES) as snapshot:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(snapshot), str(REPO / "src"))),
                   PYTHONDONTWRITEBYTECODE="1", GEOEVO_DIRECTIONAL_REPOSITORY=str(REPO))
        result = subprocess.check_output([sys.executable, "-m", "geoevo.retainer_directional_study",
                                          "--archive", str(root), action], env=env, text=True)
    return json.loads(result)


def run_fixture(root):
    """Dispatch synthetic cases using the registered source snapshots."""
    _require_fixture(read(root / "registration.json"))
    return _snapshot_action(root, "_run-fixture")


def read_frozen(root):
    """Verify and score the original receipts in a new frozen-source process."""
    return _snapshot_action(root, "report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    setup.add_argument("--fixture", action="store_true")
    commands.add_parser("run-fixture")
    commands.add_parser("report")
    commands.add_parser("_run-fixture", help=argparse.SUPPRESS)
    commands.add_parser("read-frozen")
    args = parser.parse_args()
    root = args.archive.resolve()
    operation = {"run-fixture": run_fixture, "report": report, "read-frozen": read_frozen,
                 "_run-fixture": _run_fixture}
    result = prepare(args.config, root, fixture=args.fixture) if args.action == "prepare" else operation[args.action](root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
