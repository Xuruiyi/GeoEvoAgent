"""Register, dispatch and review the bounded eccentric-payload pre-pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
from itertools import product
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import eccentric_policy as policy
from geoevo import eccentric_task as task
from geoevo import open_budget
from geoevo.decision_window_program import run_admitted
from geoevo.experiments import run
from geoevo.m3_supplement import planned_requests, read, register, write_frozen

ROOT = Path("outputs/framework-integration-pilot")
CONFIG = Path("configs/geoevo/framework-integration-pilot.json")
PHASES = ("reference", "development", "cross", "independent", "diagnostics")
PARENTS = (("trial", "reference"), ("empty", "strong"))
MODULES = [
    task.WORKER_MODULE, policy.__name__, "geoevo.retainer_policy", "geoevo.m3_task_policy",
    "geoevo.robosuite_bridge", "geoevo.experiments", "geoevo.m3_supplement",
    "geoevo.eccentric_geometry", "cap_harness.api", "cap_harness.runtime",
    "cap_harness.robosuite.adapter",
]


def phase_config(config, phase, revision=None):
    choices = {
        "reference": PARENTS[:1], "development": PARENTS,
        "cross": tuple(product(policy.INITIAL_QS, policy.INITIAL_US)),
        "independent": PARENTS, "diagnostics": PARENTS,
    }
    stage = f"confirmation-{phase}" if phase == "independent" else f"development-{phase}"
    limit = config["physical_allocation"][phase]
    initial = revision is None
    factory = policy.__name__ if initial else f"geoevo.eccentric_policy_v{revision[-1]}"
    modules = list(MODULES)
    if not initial:
        modules.extend(f"geoevo.eccentric_policy_v{index}" for index in range(2, int(revision[-1]) + 1))
    return stage, {
        "id": f"{config['id']}-{phase}" + ("" if initial else f"-{revision}"), "version": task.VERSION,
        "worker_module": task.WORKER_MODULE, "policy_module": factory,
        "conditions": list(task.CONDITIONS), "freeze_modules": modules,
        "limits": {"max_steps": config["steps"], "timeout_s": config["wall_s"],
                   "workers": config["concurrency"]["simulation_default"],
                   "development_slots": limit if phase != "independent" else 0,
                   "confirmation_slots": limit if phase == "independent" else 0},
        "backend_environment": config["backend_environment"],
        "stages": {stage: {
            "partition": f"eccentric-{phase}",
            "cells": list(map(list, product(config["layout_partitions"][phase], task.CONDITIONS))),
            "paths": [{"id": u if u in ("reference", "strong") else f"{q}-{u}",
                       "args": [q, u], "repeats": 2 if phase == "diagnostics" else 1}
                      for q, u in choices[phase]],
        }},
    }


def initialize(root, config_path):
    config = read(config_path)
    parent = read(Path(config["parent_budget"]))
    if parent["status"] != "closed" or any(parent[key] for key in (
        "inflight_attempts", "unresolved_attempts", "facility_recovery_pending"
    )):
        raise ValueError("Reconcile parent before registering a new batch")
    geometry = read(root / "eccentric-geometry.json")
    separation = policy.DECISION_THRESHOLD_M + policy.READOUT_FLOOR_M
    if not geometry["geometric_clamp_passed"] or any(
        (row["synthetic_pose_rgbd_difference_m"] or 0)
        * (1 if row["condition"] == task.CONDITIONS[0] else -1) < separation
        for row in geometry["rows"]
    ):
        raise ValueError("Geometric grasp and camera visibility first require an offline resolution")
    config = open_budget.initialize(root, config_path)
    if not (root / open_budget.DISPATCH).exists():
        atomic_json(root / open_budget.DISPATCH, {})
    for phase in PHASES:
        stage, spec = phase_config(config, phase)
        panel = root / "eccentric" / phase
        requests = register(spec, stage, panel)
        if len(requests) != config["physical_allocation"][phase]:
            raise ValueError(f"Incomplete panel: {phase}")
        open_budget.check_seeds(root, (r.seed for r in requests))


def phase_requests(root, phase, revision=None):
    panel = root / "eccentric" / phase
    activation = panel / "activation.json"
    if revision is None and activation.is_file():
        revision = read(activation).get("revision")
    if revision is not None:
        panel = panel / revision
    spec = read(panel / "registration.json")
    requests = planned_requests(spec, spec["active_stage"], goal=task.GOAL, version=task.VERSION)
    schedule = [asdict(request) for request in requests]
    if (read(panel / "schedule.json") != schedule
            or (revision is not None and read(panel.parent / "schedule.json") != schedule)):
        raise ValueError(f"Registered assignments differ from the frozen {phase} schedule")
    return panel, requests


def dispatch(root, phase, slots, revision=None):
    panel, requests = phase_requests(root, phase, revision)
    launched = open_budget.inspect(root)["cases"]
    if any(
        path.startswith(f"eccentric/{phase}/") and Path(path).name in slots
        and record["state"] != "unsubmitted"
        for path, record in launched.items()
    ):
        raise ValueError("Use the original identity to reconcile a started slot")
    geometry = read(root / "eccentric-geometry.json")
    if not geometry["geometric_clamp_passed"] or not (root / "eccentric-preregistration.md").is_file():
        raise ValueError("Need the geometry pass and frozen decision-window registration")
    assignments = {request.slot: request for request in requests}
    if not set(slots) <= assignments.keys() or len(set(slots)) != len(slots):
        raise ValueError("Dispatch requires distinct frozen slot names")
    first = [r.slot for r in requests[:2]] if phase == "reference" else []
    if first and any(not (panel / slot / "receipt.json").is_file() for slot in first):
        next_slot = next(slot for slot in first if not (panel / slot / "receipt.json").is_file())
        if slots != [next_slot]:
            raise ValueError("The first matched pair requires sequential dispatch and review")
    if phase != "reference" and not read(root / "eccentric" / phase / "activation.json")["basis"]:
        raise ValueError("Need the prerequisite evidence to activate this panel")
    for module in read(panel / "registration.json")["freeze_modules"]:
        live = Path(importlib.import_module(module).__file__)
        if live.read_bytes() != (panel / "frozen-source" / f"{module}.py").read_bytes():
            raise ValueError(f"Active task version changed since freezing {module}")

    def execute(path):
        request = assignments[path.name]
        source = panel / "frozen-source" / f"{request.u}.py"
        return run(request, source.read_text(), path.parent, worker_module=task.WORKER_MODULE)

    workers = min(read(root / open_budget.CONFIG)["concurrency"]["simulation_default"], len(slots))
    return run_admitted(root, phase, [panel / slot for slot in slots], execute, workers=workers)


def activate_revision(root, phase, basis, revision):
    if phase not in {"development", "cross", "independent", "diagnostics"}:
        raise ValueError("The initial reference archive keeps its original public policy")
    panel = root / "eccentric" / phase
    if revision == "public-v2" and any(
        path.startswith(f"eccentric/{phase}/") for path in open_budget.inspect(root)["cases"]
    ):
        raise ValueError("Activate the original shared correction before starting this panel")
    stage, spec = phase_config(read(root / open_budget.CONFIG), phase, revision)
    registered = register(spec, stage, panel / revision)
    original = read(panel / "schedule.json")
    if [request.slot for request in registered] != [row["slot"] for row in original]:
        raise ValueError("A shared correction must preserve the slot list")
    activation = {"basis": basis, "revision": revision}
    target = panel / revision / "activation.json" if (panel / "activation.json").exists() else panel / "activation.json"
    write_frozen(target, (json.dumps(activation, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "dispatch", "activate", "status"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--slot", action="append")
    parser.add_argument("--basis")
    parser.add_argument("--revision", choices=("public-v2", "public-v3", "public-v4", "public-v5"))
    args = parser.parse_args()
    if args.action == "register":
        initialize(args.root, args.config)
    elif args.action == "activate":
        if not args.phase or not args.basis or not args.revision:
            parser.error("activate requires --phase, --basis and --revision")
        activate_revision(args.root, args.phase, args.basis, args.revision)
    elif args.action == "dispatch":
        if not args.phase or not args.slot:
            parser.error("dispatch requires --phase and --slot")
        for row in dispatch(args.root, args.phase, args.slot, args.revision):
            print(row["case_id"], row["status"], row.get("task_success"), row.get("failure_reason"), flush=True)
    else:
        settled = args.root / "budget.json"
        status = read(settled) if settled.is_file() else open_budget.inspect(args.root)
        print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
