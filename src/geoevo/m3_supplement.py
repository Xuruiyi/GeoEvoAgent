"""Freeze and execute a registered M3 physical-admission panel."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import fcntl
import importlib
import json
import os
from pathlib import Path
import time

from cap_harness.artifacts import atomic_json
from cap_harness.runtime import _ProgramValidator
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.m3_report import verified_rollout


def read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write_frozen(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Registered content changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def planned_requests(
    config: dict, stage_name: str, *, goal: str, version: str
) -> list[ExperimentRequest]:
    stage = config["stages"][stage_name]
    partition = stage["partition"]
    limits = config["limits"]
    requests = [
        ExperimentRequest(
            f"{seed}-{condition}-{path['id']}-{repeat}",
            seed=seed,
            partition=partition,
            condition=condition,
            goal=goal,
            q=path.get("q", path["args"][0]),
            u=path["id"],
            version=version,
            repeat=repeat,
            max_steps=limits["max_steps"],
            timeout_s=limits["timeout_s"],
            sampling={"design": "balanced_fixed_panel", "p_q": None, "p_u": None},
        )
        for seed, condition in stage["cells"]
        for path in stage["paths"]
        for repeat in range(1, path.get("repeats", 1) + 1)
    ]
    caps = {
        "development": limits["development_slots"],
        "confirmation": limits["confirmation_slots"],
    }
    for kind, cap in caps.items():
        planned = sum(
            len(item["cells"]) * sum(path.get("repeats", 1) for path in item["paths"])
            for name, item in config["stages"].items()
            if name.startswith(kind)
        )
        if planned > cap:
            raise ValueError(f"{kind} schedule exceeds its registered cap: {planned} > {cap}")
    if not requests or len({slot.slot for slot in requests}) != len(requests):
        raise ValueError("The stage requires unique scheduled slots")
    if (
        set(config["conditions"]) != {slot.condition for slot in requests}
        or any(slot.seed < 1000 for slot in requests)
        or not 1 <= limits["workers"] <= 24
    ):
        raise ValueError("Use the registered conditions, fresh seed namespace and worker bound")
    return requests


def register(config: dict, stage_name: str, directory: Path) -> list[ExperimentRequest]:
    worker = importlib.import_module(config["worker_module"])
    factory = importlib.import_module(config["policy_module"]).source_for
    requests = planned_requests(config, stage_name, goal=worker.GOAL, version=worker.VERSION)
    programs = {}
    for path in config["stages"][stage_name]["paths"]:
        source = factory(*path["args"], **path.get("kwargs", {}))
        tree = ast.parse(source, filename=path["id"])
        _ProgramValidator().visit(tree)
        compile(tree, path["id"], "exec")
        programs[path["id"]] = source

    def freeze_json(name: str, value: object) -> None:
        write_frozen(directory / name, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())

    sources = directory / "frozen-source"
    for name in config["freeze_modules"]:
        source = Path(importlib.import_module(name).__file__)
        write_frozen(sources / f"{name}.py", source.read_bytes())
    for name, source in programs.items():
        write_frozen(sources / f"{name}.py", source.encode())
    freeze_json("runtime.json", _runtime())
    freeze_json("schedule.json", [asdict(slot) for slot in requests])
    freeze_json("registration.json", {**config, "active_stage": stage_name})
    return requests


def raw(slot: ExperimentRequest, directory: Path) -> dict:
    """Bind the terminal sidecar to the registered assignment and native run."""
    case = directory / slot.slot
    receipt = read(case / "receipt.json")
    if read(case / "request.json") != asdict(slot):
        raise ValueError(f"Request differs from frozen schedule: {case}")
    if any(receipt.get(key) != value for key, value in asdict(slot).items()):
        raise ValueError(f"Receipt differs from frozen schedule: {case}")
    if receipt["status"] != "completed":
        return {"receipt": receipt, "verified": False}

    if not verified_rollout(case / "receipt.json", receipt):
        return {"receipt": receipt, "verified": False}
    run = directory / receipt["run_dir"]
    pair = read(run / "pair.json")
    program = (case / "program.py").read_bytes()
    verified = (
        program == (directory / "frozen-source" / f"{slot.u}.py").read_bytes()
        and (run / "episode/reset.json").is_file()
        and (run / "episode/steps.jsonl").is_file()
    )
    return {
        "receipt": receipt,
        "verified": verified,
        "host": pair["host_evaluation"],
        "public_diagnostics": pair["public_policy_diagnostics"],
        "public_samples": pair["public_samples"],
    }


def execute(config: dict, requests: list[ExperimentRequest], directory: Path) -> dict:
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    pending = []
    interrupted = []
    for slot in requests:
        case = directory / slot.slot
        if (case / "receipt.json").is_file():
            continue
        if case.exists():
            interrupted.append(slot.slot)
            continue
        path = directory / "frozen-source" / f"{slot.u}.py"
        pending.append((slot, path.read_text(encoding="utf-8")))
    started = time.monotonic()
    if pending:
        collect_pairs(
            pending,
            directory,
            workers=config["limits"]["workers"],
            worker_module=config["worker_module"],
        )
    evidence = [raw(slot, directory) for slot in requests if slot.slot not in interrupted]
    receipts = [item["receipt"] for item in evidence]
    run_ids = [row["run_id"] for row in receipts if row["run_id"] is not None]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Expected independent run IDs for every started native episode")
    summary = {
        "id": config["id"],
        "denominator": len(requests),
        "verified_slots": sum(item["verified"] for item in evidence),
        "physical_launches": len(receipts),
        "resets_with_receipt": sum(
            (directory / row["run_dir"] / "episode/reset.json").is_file()
            for row in receipts
            if row["run_dir"]
        ),
        "experiment_actor_calls": 0,
        "model_usage": {"unit": "tokens", "input": 0, "output": 0},
        "steps_observed": sum(row["steps_executed"] or 0 for row in receipts),
        "tool_calls_observed": sum(row["tool_calls"] or 0 for row in receipts),
        "simulator_s_observed": sum(row["simulator_duration_s"] or 0 for row in receipts),
        "worker_wall_s": sum(row["wall_s"] for row in receipts),
        "slots": evidence,
    }
    if interrupted:
        summary["unresolved_slots"] = interrupted
        summary["possible_launches_upper_bound"] = len(receipts) + len(interrupted)
        atomic_json(directory / "progress.json", summary)
    elif not (directory / "summary.json").is_file():
        summary["panel_wall_s"] = time.monotonic() - started
        atomic_json(directory / "summary.json", summary)
    return {key: value for key, value in summary.items() if key != "slots"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output_root / args.stage
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".execution.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = read(args.config)
        requests = register(config, args.stage, directory)
        if args.action == "register":
            print(f"Registered {len(requests)} slots at {directory}")
        else:
            report = execute(config, requests, directory)
            print(json.dumps(report, indent=2))
            if report.get("unresolved_slots"):
                parser.exit(2, "Check workers and partial receipts before restoring these slots.\n")


if __name__ == "__main__":
    main()
