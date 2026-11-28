"""Register, advance and settle the bounded 75-degree egress program."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import gate_egress_policy as policy
from geoevo import gate_egress_report as scoring
from geoevo import open_budget
from geoevo.decision_window_program import receipt_index, run_admitted
from geoevo.experiments import run
from geoevo.gate_egress_task import CONDITIONS, GOAL, VERSION, WORKER_MODULE
from geoevo.m3_supplement import planned_requests, read, register, write_frozen
from geoevo.open_pilot import _stage_lock

ROOT = Path("outputs/gate-egress-program")
CONFIG = Path("configs/geoevo/gate-egress-program.json")
PANELS = ("entry-first", "entry-rest", "solvability", "cross", "repeat", "independent")
ADVANCE = ("activate_entry_rest", "activate_solvability", "activate_cross",
           "activate_repeat", "activate_independent", "qualified")
MODULES = (
    WORKER_MODULE, policy.__name__, scoring.__name__, "geoevo.gate_egress_geometry",
    "geoevo.gate_egress_program", "geoevo.gate_access_task", "geoevo.gate_access_report",
    "geoevo.gate_access_policy", "geoevo.gate_access_geometry",
    "geoevo.decision_window_gate_policy", "geoevo.decision_window_gate_task",
    "geoevo.decision_window_gate_diagnostic", "geoevo.decision_window_gate_report",
    "geoevo.retainer_policy", "geoevo.m3_task_policy", "geoevo.robosuite_bridge",
    "geoevo.experiments", "geoevo.m3_supplement", "geoevo.m3_report",
    "cap_harness.api", "cap_harness.runtime", "cap_harness.robosuite.adapter",
)


def freeze(path, data):
    write_frozen(path, (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def path_spec(q, u, *, entry=False, threshold=None):
    return {
        "id": u if u in ("reference", "strong") else f"{q}-{u}",
        "args": [q, u],
        "kwargs": {"entry_check": True} if entry else {"threshold": threshold} if u == "reference" else {},
    }


def panel_spec(config, allocation, threshold=None):
    partitions = config["layout_partitions"]
    first, second = partitions["entry"]
    prefix = "confirmation" if allocation == "independent" else "development"
    names = {
        "entry-first": ("entry-first",), "entry-rest": ("entry-rest", "entry-rest-forward"),
        "solvability": ("solvability",), "cross": ("cross",), "repeat": ("repeat",),
        "independent": ("independent",),
    }[allocation]
    # The asymmetric remainder is one spend allocation with two frozen slot groups.
    if allocation == "entry-rest":
        definitions = (("entry-rest", (first,), ("back_first",)),
                       ("entry-rest-forward", (second,), ("forward_first", "back_first")))
    elif allocation == "entry-first":
        definitions = ((names[0], (first,), ("forward_first",)),)
    else:
        definitions = ((names[0], partitions[allocation], ("forward_first", "back_first")),)

    stages = {}
    for name, seeds, directions in definitions:
        if allocation in scoring.ENTRY:
            paths = [path_spec("empty", u, entry=True) for u in directions]
        elif allocation in ("solvability", "independent"):
            paths = [path_spec("probe_forward", "reference", threshold=threshold), path_spec("empty", "strong")]
        else:
            trials = ("empty", "probe_forward", "probe_back") if allocation == "cross" else (config["repeat_q"],)
            paths = [path_spec(q, u) for q, u in product(trials, directions)]
        stages[f"{prefix}-{name}"] = {
            "partition": f"gate-egress-{allocation}",
            "cells": list(map(list, product(seeds, CONDITIONS))), "paths": paths,
        }
    return {
        "id": f"{config['id']}-{allocation}", "version": VERSION, "worker_module": WORKER_MODULE,
        "policy_module": policy.__name__, "conditions": list(CONDITIONS), "freeze_modules": list(MODULES),
        "limits": {"max_steps": policy.REQUEST_STEPS, "timeout_s": 200,
                   "workers": config["concurrency"]["entry_first" if allocation == "entry-first"
                                                    else "simulation_default"],
                   "development_slots": config["physical_allocation"][allocation] if prefix == "development" else 0,
                   "confirmation_slots": config["physical_allocation"][allocation] if prefix == "confirmation" else 0},
        "entry_criteria": config["entry_criteria"],
        "stages": stages,
    }


def _panel_path(root, allocation, stage, spec):
    return root / allocation if len(spec["stages"]) == 1 else root / allocation / stage


def _known_seeds(value, candidates):
    if isinstance(value, dict):
        return set().union(*(_known_seeds(item, candidates) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_known_seeds(item, candidates) for item in value))
    if type(value) is int and value in candidates:
        return {value}
    return set()


def initialize(root, config_path):
    cfg = read(config_path)
    parent = read(Path(cfg["parent_budget"]))
    inherited = cfg["project_remaining_at_start"]
    if (parent["status"] != "closed" or parent["project_remaining_uncommitted"] != inherited
            or read(Path(cfg["parent_checkpoint"]))["remaining"] != inherited
            or any(parent[key] for key in ("inflight_attempts", "unresolved_attempts", "facility_recovery_pending"))):
        raise ValueError("Parent receipts, balance or in-flight status did not reconcile")
    if cfg["physical_allocation"] != dict(zip(PANELS, (2, 6, 8, 12, 4, 8), strict=True)):
        raise ValueError("Changed panel denominator")
    if cfg["limits"] != {"physical_launches": 40, "experiment_actor_entries": 0, "input": 0, "output": 0}:
        raise ValueError("Changed authorized caps")
    if cfg["probes"] != 0 or cfg["concurrency"] != {"entry_first": 2, "simulation_default": 4, "simulation_max": 8}:
        raise ValueError("Changed probe or concurrency boundary")
    timing = cfg["entry_time"]
    if ((tuple(timing["red"]), tuple(timing["yellow"]), timing["entry_close"], timing["settle"],
         timing["horizon"], timing["usable"], timing["wall_timeout_s"], timing["control_hz"])
            != (policy.RED, policy.YELLOW, policy.GRIPPER_STEPS, policy.SETTLE_STEPS, 800, 799, 200, 20)):
        raise ValueError("Entry timing differs from the action compiler")
    if not (root / open_budget.CONFIG).is_file():
        seeds = [seed for ids in cfg["layout_partitions"].values() for seed in ids]
        if len(seeds) != 8 or len(set(seeds)) != 8:
            raise ValueError("Expected eight partition-disjoint layouts")
        formal = read(Path(cfg["formal_registration"]))["formal_evaluation_holdout"]
        reserved = sorted({seed for by_sign in formal["seeds_by_condition_and_button_center_y_sign"].values()
                           for cell in by_sign.values() for seed in cell})
        candidates = set(seeds)
        archive = Path("outputs")
        sources = list(Path("configs/geoevo").glob("*.json"))
        for pattern in ("*registration*.json", "schedule.json", "request.json"):
            sources.extend(path for path in archive.rglob(pattern) if not path.resolve().is_relative_to(root.resolve()))
        overlap = [(str(path), sorted(found)) for path in sources
                   if path.resolve() != config_path.resolve() and (found := _known_seeds(read(path), candidates))]
        if overlap or candidates.intersection(reserved):
            raise ValueError(f"Layouts overlap previous registrations or formal holdout: {overlap}")
        freeze(root / "seed-screen.json", {"candidates": seeds, "prior_registration_files_checked": len(sources) - 1,
                                          "formal_holdout_count": len(reserved), "overlap": overlap})
        freeze(root / open_budget.CONFIG, {**cfg, "formal_excluded_seeds": reserved})
        freeze(root / open_budget.DISPATCH, {})
    frozen = read(root / open_budget.CONFIG)
    if {key: frozen[key] for key in cfg} != cfg:
        raise ValueError("Configuration differs from frozen batch")
    for allocation in PANELS:
        threshold = policy.SOLVABILITY_THRESHOLD_M if allocation == "solvability" else None
        spec = panel_spec(cfg, allocation, threshold)
        schedule = [asdict(item) for stage in spec["stages"]
                    for item in planned_requests(spec, stage, goal=GOAL, version=VERSION)]
        if len(schedule) != cfg["physical_allocation"][allocation]:
            raise ValueError(f"Schedule denominator differs for {allocation}")
        freeze(root / allocation / "slots.json", schedule)
        if allocation != "independent":
            for stage in spec["stages"]:
                register(spec, stage, _panel_path(root, allocation, stage, spec))
    return frozen


def _read_panel(root, cfg, allocation):
    rows, entries = [], []
    spec = panel_spec(cfg, allocation, 0.0 if allocation == "solvability" else None)
    for stage in spec["stages"]:
        directory = _panel_path(root, allocation, stage, spec)
        if (directory / "registration.json").is_file():
            part, initial = scoring.read_slots(directory, allocation)
            rows.extend(part)
            entries.extend(initial)
    if not rows:
        rows = [{
            "allocation": allocation, "slot": item["slot"], "seed": item["seed"], "condition": item["condition"],
            "design": [item["q"], item["u"]], "state": "not_started", "verified": False, "receipt": None,
        } for item in read(root / allocation / "slots.json")]
    return rows, entries


def review(root):
    cfg = read(root / open_budget.CONFIG)
    geometry = read(root / "geometry.json")
    timing = read(root / "timing.json")
    out = {}
    allowed = geometry["passed"] and timing["passed"]
    preceding = None
    cross = None
    for allocation, expected in zip(PANELS, ADVANCE, strict=True):
        rows, entries = _read_panel(root, cfg, allocation)
        summary = scoring.summarize(rows, entries)
        if allocation == "entry-first":
            preceding = (rows, entries)
        combined = scoring.summarize(preceding[0] + rows, preceding[1] + entries) if allocation == "entry-rest" else None
        activation = root / allocation / "activation.json"
        if not allowed:
            decision, details = "closed_not_triggered", {}
        elif not activation.is_file():
            decision, details = "ready", {}
        elif summary["receipt_slots"] < summary["denominator"]:
            decision, details = "in_progress", {}
        else:
            decision, details = scoring.outcome(
                allocation, summary, combined=combined, cross=cross,
                threshold=read(activation).get("threshold_m"), floor=cfg["response_resolution_floor_m"],
            )
        summary.update(disposition=decision, metrics=details)
        if combined and decision not in ("closed_not_triggered", "ready", "in_progress"):
            summary["combined_entry"] = {key: value for key, value in combined.items() if key != "slots"}
        out[allocation] = summary
        if allocation == "cross":
            cross = summary
        allowed = allowed and decision == expected
    return out


def _run_panel(root, cfg, allocation, basis, calibration):
    threshold = policy.SOLVABILITY_THRESHOLD_M if allocation == "solvability" else (
        calibration.get("threshold_m") if allocation == "independent" else None
    )
    spec = panel_spec(cfg, allocation, threshold)
    frozen_schedule = read(root / allocation / "slots.json")
    assignments = {}
    for stage in spec["stages"]:
        panel = _panel_path(root, allocation, stage, spec)
        for item in register(spec, stage, panel):
            assignments[(panel / item.slot).resolve()] = (item, panel.resolve())
    if [asdict(item) for item, _ in assignments.values()] != frozen_schedule:
        raise ValueError("Dispatch selection differs from frozen slot order")
    open_budget.check_seeds(root, (request.seed for request, _ in assignments.values()))
    freeze(root / allocation / "activation.json", {"basis": basis, "threshold_m": threshold,
                                                    "calibration": calibration})
    state = open_budget.inspect(root)
    for path in assignments:
        accounted = state["cases"].get(path.relative_to(root.resolve()).as_posix())
        if path.exists() and (accounted is None or accounted["state"] != "terminal"):
            raise ValueError(f"Reconcile original native identity, outcome and partial evidence at {path}")
    pending = [path for path in assignments if not path.exists()]

    def execute(path):
        request, panel = assignments[path]
        source = (panel / "frozen-source" / f"{request.u}.py").read_text()
        return run(request, source, panel, worker_module=WORKER_MODULE)

    if pending:
        run_admitted(root, allocation, pending, execute, workers=spec["limits"]["workers"])


def advance(root):
    cfg = read(root / open_budget.CONFIG)
    if (root / "budget.json").is_file():
        return read(root / "budget.json")
    reports = review(root)
    for index, allocation in enumerate(PANELS):
        if reports[allocation]["disposition"] in ("ready", "in_progress"):
            basis = "geometry.json + timing.json" if index == 0 else PANELS[index - 1] + "/task-quality.json"
            calibration = reports["repeat"]["metrics"] if allocation == "independent" else {}
            _run_panel(root, cfg, allocation, basis, calibration)
            reports = review(root)
        atomic_json(root / allocation / "task-quality.json", reports[allocation])
    return settle(root, reports)


def settle(root, reports):
    state = open_budget.inspect(root)
    index = receipt_index(root, state)
    seen = [row for row in index if row["run_id"]]
    if (state["unresolved_attempts"] or len(seen) != len(index)
            or len(seen) != state["physical_launches"]
            or any(row["disposition"] in ("ready", "in_progress") for row in reports.values())):
        raise ValueError("Reconcile remaining native identities, receipts and panel commitments before settlement")
    cfg = read(root / open_budget.CONFIG)
    remaining = dict(cfg["project_remaining_at_start"])
    remaining["physical_launches"] -= len(seen)
    panels = {name: {key: report[key] for key in ("denominator", "receipt_slots", "verified", "states",
                                                 "cost", "phase_step_cost", "disposition", "metrics")}
              for name, report in reports.items()}
    summary = {
        "status": "closed", "parent_budget": cfg["parent_budget"], "registered_denominator": 40,
        "physical_launches": len(seen), "experiment_actor_entries": 0, "probes": 0,
        "experimental_tokens": {"input": 0, "output": 0}, "facility_recovery_pending": 0,
        "inflight_attempts": 0, "unresolved_attempts": 0, "closed_unused_slots": 40 - len(seen),
        "project_remaining_at_start": cfg["project_remaining_at_start"], "project_remaining": remaining,
        "project_remaining_uncommitted": remaining, "panels": panels, "allocations": state["allocations"],
        "cost": state["observed_cost"],
    }
    freeze(root / "receipt-index.json", index)
    freeze(root / "budget.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "advance", "review", "status"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    if args.action in ("register", "advance"):
        with _stage_lock(args.root / ".program"):
            result = initialize(args.root, args.config) if args.action == "register" else advance(args.root)
    elif args.action == "status":
        result = open_budget.inspect(args.root)
    else:
        result = review(args.root)
    if args.report_file:
        atomic_json(args.report_file, result)
    if args.action == "review":
        result = {key: value["disposition"] for key, value in result.items()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
