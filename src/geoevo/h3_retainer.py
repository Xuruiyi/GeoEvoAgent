"""Freeze and dispatch the bounded H3 retainer confirmation panel."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess

from geoevo import experiments, m3_supplement, open_budget
from geoevo.evaluation import _runtime
from geoevo.h3_retainer_receipts import audit, recognize_facility, reconcile, recovery_directory
from geoevo.open_pilot import _stage_lock

CONFIG = Path("configs/geoevo/h3-retainer.json")
STAGE = "confirmation"
REPO = Path(__file__).resolve().parents[2]
SEED_RECORDS = (
    "*registration*.json", "*schedule*.json", "*compare*.json", "*admission*.json",
    "*task*.json", "request.json", "receipt.json", "run.json", "*init*.json", "*seed*.json",
    "layout.json", "manifest.json",
)
read = m3_supplement.read
write_frozen = m3_supplement.write_frozen


def source_for(q: str, u: str) -> str:
    from geoevo.retainer_policy import INITIAL_QS, INITIAL_US, compile_route

    return compile_route(INITIAL_QS[q], INITIAL_US[u], q_name=q, low_name=u)


def _save(path: Path, value: object) -> None:
    write_frozen(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def _backend(config: dict) -> None:
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])


def panel_config(config: dict) -> dict:
    seeds = config["layout_seeds"]
    conditions = config["conditions"]
    choices = config["choices"]
    if len(seeds) != 8 or len(set(seeds)) != 8 or any(type(seed) is not int for seed in seeds):
        raise ValueError("Register exactly eight distinct new layout seeds")
    if conditions != ["retained", "returning"] or config["controls"] != ["indexed", "feedback"]:
        raise ValueError("Use both frozen conditions and both fixed continuation controls")
    if set(choices) != set(config["controls"]) or set(choices.values()) != {"empty", "short_release"}:
        raise ValueError("Confirmation requires the two distinct source-selected trials")
    if (
        config["request_limits"] != dict(max_steps=1100, timeout_s=210, workers=8,
                                         development_slots=0, confirmation_slots=64)
        or config["concurrency"] != dict(simulation_default=8, simulation_max=8)
        or config["physical_allocation"] != dict(confirmation=64, recovery=4)
        or config["limits"] != dict(physical_launches=68, experiment_actor_entries=0, input=0, output=0)
        or config["access_probes"] != 0
    ):
        raise ValueError("Confirmation exceeds or differs from the registered physical or model design")

    paths = [
        {"id": f"{q}-{u}", "args": [q, u]}
        for q in (choices[name] for name in config["controls"]) for u in config["controls"]
    ]
    # Each wave contains both conditions and all four Q/U pairs at two layouts.
    # Cycle the wave pairings so each seed uses both conditions in different waves.
    waves = [(seed, seeds[(index + 4) % len(seeds)]) for index, seed in enumerate(seeds)]
    cells = [[seed, condition] for pair in waves for seed, condition in zip(pair, conditions, strict=True)]
    return {
        **config, "limits": config["request_limits"], "budget_limits": config["limits"],
        "stages": {STAGE: {"partition": "h3-retainer-confirmation", "cells": cells, "paths": paths}},
    }


def check_prior_seeds(repo: Path, seeds: list[int], root: Path, config_path: Path) -> dict:
    """Reject overlap with archived execution, development, selection or reservation records."""
    pattern = r"\b(?:" + "|".join(map(str, seeds)) + r")\b"
    scope = ["configs/geoevo", "outputs", "validation-artifacts", "项目文档"]
    argv = ["rg", "--hidden", "--no-ignore", "-l", "-0", pattern]
    argv += [item for glob in SEED_RECORDS for item in ("-g", glob)]
    argv += ["-g", "*.md", "--", *scope]
    scan = subprocess.run(argv, cwd=repo, capture_output=True, check=False)
    if scan.returncode not in (0, 1):
        raise ValueError("Cannot verify seed exclusion: " + scan.stderr.decode(errors="replace"))
    collisions = []
    for leaf in scan.stdout.decode().split("\0"):
        if not leaf:
            continue
        path = repo / leaf
        if path.resolve() != config_path.resolve() and not path.resolve().is_relative_to(root.resolve()):
            collisions.append(leaf)
    if collisions:
        raise ValueError("Candidate layouts appear in previous records: " + ", ".join(sorted(collisions)))
    return {"checked": seeds, "scope": scope, "record_patterns": [*SEED_RECORDS, "*.md"], "overlaps": []}


def freeze(root: Path, config_path: Path = CONFIG) -> dict:
    root = root.resolve()
    with _stage_lock(root):
        config = read(config_path)
        panel = panel_config(config)
        source_selection = root / "source-selection.json"
        selection = read(source_selection)
        if (
            selection.get("status") != "distinct_selection"
            or selection.get("source_seed") != config["source_seed"]
            or selection.get("selection") != config["choices"]
            or selection.get("empty_feedback_equivalence", {}).get("verified") is not True
        ):
            raise ValueError("A complete, distinct archived selection must agree with the four registered groups")
        exclusions = check_prior_seeds(REPO, config["layout_seeds"], root, config_path)
        parent = Path(config["parent_budget"])
        inherited = read(parent)
        if inherited.get("unresolved_attempts") != 0 or inherited.get("status") != "closed":
            raise ValueError("The H3 batch needs the latest settled parent balance")
        pilot = open_budget.initialize(root, config_path)
        open_budget.check_seeds(root, config["layout_seeds"])

        _backend(config)
        from geoevo import retainer_policy, retainer_task

        archive = Path(config["source_archive"])
        if (
            config["policy_revision"] != retainer_policy.POLICY_REVISION
            or config["scenario_version"] != retainer_task.VERSION
            or (archive / "frozen-source/geoevo.retainer_policy.py").read_bytes()
            != Path(retainer_policy.__file__).read_bytes()
            or (archive / "frozen-source/geoevo.m3_task_policy.py").read_bytes()
            != Path(importlib.import_module("geoevo.m3_task_policy").__file__).read_bytes()
        ):
            raise ValueError("The confirmation controls do not match the v4 source donor")
        protocol = Path(config["protocol_doc"]).read_text(encoding="utf-8")
        section = protocol.index("## 14. H3 保持载台配对先导")
        end = protocol.find("\n## ", section + 1)
        write_frozen(root / "protocol.md", protocol[section:None if end < 0 else end].encode())
        write_frozen(root / "parent-budget.json", parent.read_bytes())
        write_frozen(root / "source-registration.json", (archive / "registration.json").read_bytes())
        _save(root / "seed-exclusion.json", exclusions)
        worker_archive = archive.with_name("development-independent")
        worker_source = worker_archive / "frozen-source/geoevo.retainer_task.py"
        if worker_source.read_bytes() != Path(retainer_task.__file__).read_bytes():
            raise ValueError("The active host scorer differs from the archived v4 independent panel")
        panel["native_passive_settings"] = read(worker_archive / "registration.json")["native_passive_settings"]
        if panel["native_passive_settings"] != {
            condition: {"stiffness_n_per_m": stiffness, "frictionloss_n": friction}
            for condition, (stiffness, friction) in retainer_task.PASSIVE_SETTINGS.items()
        }:
            raise ValueError("Host passive coefficients differ from the frozen v4 values")
        write_frozen(root / "source-retainer-task.py", (archive / "frozen-source/geoevo.retainer_task.py").read_bytes())
        _save(root / "worker-provenance.json", {
            "active_source": f"{STAGE}/frozen-source/geoevo.retainer_task.py",
            "exact_archive": str(worker_source),
            "source_panel_worker": "source-retainer-task.py",
            "difference_from_source_panel": "Equivalent passive numeric settings moved into PASSIVE_SETTINGS; "
                                            "native readback added; geometry and success/constraint rules retained.",
        })
        requests = m3_supplement.register(panel, STAGE, root / STAGE)
        _save(root / "activation.json", {
            "stage": STAGE, "allocation": "confirmation", "denominator": len(requests),
            "source_selection": selection["selection"], "project_initial": pilot["project_remaining_at_start"],
            "protocol": "protocol.md", "source_evidence": source_selection.name,
        })
        return {"registered": len(requests), "root": str(root), "launches": 0}


def _registered(root: Path):
    activation = read(root / "activation.json")
    directory = root / STAGE
    config = read(directory / "registration.json")
    requests = [experiments.ExperimentRequest(**row) for row in read(directory / "schedule.json")]
    worker = importlib.import_module(config["worker_module"])
    expected = m3_supplement.planned_requests(config, STAGE, goal=worker.GOAL, version=worker.VERSION)
    if activation["denominator"] != 64 or requests != expected or len(requests) != 64:
        raise ValueError("Confirmation assignments differ from the frozen design")
    return config, requests


def _preflight(root: Path):
    if (root / "budget.json").exists():
        raise ValueError("Use a new authorized batch after settlement")
    config = read(root / STAGE / "registration.json")
    _backend(config)
    config, requests = _registered(root)
    for module in config["freeze_modules"]:
        original = Path(importlib.import_module(module).__file__).read_bytes()
        if original != (root / STAGE / f"frozen-source/{module}.py").read_bytes():
            raise ValueError(f"Loaded dependency changed since freeze: {module}")
    if _runtime() != read(root / STAGE / "runtime.json"):
        raise ValueError("The live runtime differs from the registered runtime")
    for path in config["stages"][STAGE]["paths"]:
        if source_for(*path["args"]).encode() != (root / STAGE / f"frozen-source/{path['id']}.py").read_bytes():
            raise ValueError("A frozen policy program differs from the registered Q/U source")
    open_budget.check_seeds(root, (request.seed for request in requests))
    return config, requests


def _submit(root: Path, config: dict, requests: list, directory: Path, allocation: str) -> None:
    cases = [directory / request.slot for request in requests]
    entries = open_budget._entries(root)
    for case in cases:
        record = entries.get(case.relative_to(root).as_posix())
        if record and record["state"] == "admitted" and not case.exists():
            open_budget.release_unsubmitted(root, case)

    previous = audit(root)
    status = previous["budget"]
    if previous["inflight_or_unresolved"] or len(cases) > min(
        status["physical_remaining_uncommitted"], status["project_physical_remaining_uncommitted"]
    ):
        raise ValueError("Unresolved physical reservations or insufficient batch/project balance")
    items = [(request, (root / STAGE / f"frozen-source/{request.u}.py").read_text(encoding="utf-8"))
             for request in requests]
    journal = root / "prelaunch"
    number = 1 + sum(1 for _ in journal.glob("*.json"))
    _save(journal / f"{number:03d}-{allocation}.json", {
        **{key: value for key, value in status.items() if key != "cases"},
        "allocation": allocation,
        "new_slots": [case.relative_to(root).as_posix() for case in cases],
    })
    open_budget.admit(root, allocation, cases)
    experiments.collect_pairs(items, directory, workers=min(len(items), config["limits"]["workers"]),
                              worker_module=config["worker_module"])


def dispatch(root: Path, waves: int | None = None) -> dict:
    root = root.resolve()
    with _stage_lock(root):
        config, requests = _preflight(root)
        directory = root / STAGE
        width = config["limits"]["workers"]
        dispatched = 0
        for start in range(0, len(requests), width):
            for request in requests[start:start + width]:
                case = directory / request.slot
                if not case.exists() and open_budget.registered(root, case):
                    open_budget.release_unsubmitted(root, case)
            status = audit(root)
            if status["inflight_or_unresolved"] or status["facility_recovery_pending"]:
                return status
            pending = [request for request in requests[start:start + width]
                       if not (directory / request.slot).exists()]
            if pending:
                if waves is not None and dispatched >= waves:
                    break
                _submit(root, config, pending, directory, "confirmation")
                dispatched += 1
        return audit(root)


def recover(root: Path, slot: str, evidence: Path) -> dict:
    root = root.resolve()
    with _stage_lock(root):
        config, requests = _preflight(root)
        registered = {request.slot: request for request in requests}
        if slot not in registered:
            raise ValueError("Recovery must refer to an original registered slot")
        request = registered[slot]
        new_attempt = recognize_facility(root, request, read(evidence))
        directory = recovery_directory(root, new_attempt)
        for path in (root / STAGE / "frozen-source").glob("*.py"):
            write_frozen(directory / "frozen-source" / path.name, path.read_bytes())
        _submit(root, config, [request], directory, "recovery")
        return audit(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "audit", "recover", "reconcile"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--waves", type=int, help="Maximum new confirmation waves in this invocation")
    parser.add_argument("--slot")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.waves is not None and args.waves < 1:
        parser.error("--waves needs a positive bound")
    if args.action in {"recover", "reconcile"} and not args.slot:
        parser.error("--slot is required")
    if args.action == "recover" and args.evidence is None:
        parser.error("--evidence is required for a facility recovery")
    if args.action == "freeze":
        output = freeze(args.root, args.config)
    elif args.action == "run":
        output = dispatch(args.root, args.waves)
    elif args.action == "recover":
        output = recover(args.root, args.slot, args.evidence)
    elif args.action == "reconcile":
        with _stage_lock(args.root):
            output = reconcile(args.root.resolve(), args.slot)
    else:
        output = audit(args.root)
    if args.action in {"run", "recover"}:
        output = {k: v for k, v in output.items() if k not in {"slots", "budget"}}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if args.action in {"run", "recover"} and (output["inflight_or_unresolved"] or output["facility_recovery_pending"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
