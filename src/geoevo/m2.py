"""Reproduce the M2 slider learning loop, evaluate, and replay the frozen result."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
import os
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo.capabilities import (
    PUBLIC_GOAL,
    CompiledArtifact,
    Route,
    bundle,
    initial_pool,
)
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.learn import dispatch_actor, fit_router, intake_actor, propose_prompt, revise

DEFAULT_CONFIG = Path("configs/geoevo/m2.json")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _backend(config: dict) -> None:
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])


def _request(slot: str, config: dict, **overrides) -> ExperimentRequest:
    values = {key: config[key] for key in ("condition", "goal", "max_steps", "timeout_s")}
    values.update(overrides)
    return ExperimentRequest(slot, **values)


def _case(slot: str, artifact: CompiledArtifact, config: dict, **overrides) -> tuple:
    q = artifact.route.q
    u = artifact.route.low if artifact.route.high is None else "routed"
    sampling = {
        "policy": "fixed-program",
        "p_q": 1.0,
        "p_u": 1.0,
        "legal_q": [q],
        "legal_u": [artifact.route.low],
    }
    if artifact.route.high is not None:
        sampling["legal_u"].append(artifact.route.high)
    request = _request(
        slot, config, q=q, u=u, version=artifact.version, sampling=sampling, **overrides
    )
    return request, artifact.source


def _batch(items: list, directory: Path, workers: int) -> list[dict]:
    existing = {}
    pending = []
    for request, source in items:
        slot = directory / request.slot
        if not (slot / "receipt.json").is_file():
            pending.append((request, source))
            continue
        if (
            _read(slot / "request.json") != asdict(request)
            or (slot / "program.py").read_text(encoding="utf-8") != source
        ):
            raise ValueError(f"Existing slot has a different assignment or source: {request.slot}")
        existing[request.slot] = _read(slot / "receipt.json")
    new = collect_pairs(pending, directory, workers=workers) if pending else []
    existing.update((row["slot"], row) for row in new)
    receipts = [existing[request.slot] for request, _ in items]
    atomic_json(directory / "summary.json", receipts)
    for row in receipts:
        print(
            f"{row['slot']} {row['status']} success={row.get('task_success')} "
            f"steps={row.get('steps_executed')} failure={row.get('failure_reason')}",
            flush=True,
        )
    return receipts


def _artifact(version: str, route: Route, pool: tuple, config: dict, parent: str | None = None):
    return bundle(
        version=version, parent=parent, route=route, pool=pool, max_steps=config["max_steps"]
    )


def _gate_cases(artifacts: tuple[CompiledArtifact, ...], config: dict) -> list[tuple]:
    return [
        _case(
            f"{partition}-{artifact.version}",
            artifact,
            config,
            seed=config[key],
            partition=partition,
        )
        for partition, key in (
            ("selection", "independent_selection_seed"),
            ("regression", "old_capability_regression_seed"),
        )
        for artifact in artifacts
    ]


def prepare(directory: Path, config_path: Path, workers: int) -> None:
    directory.mkdir(parents=True)
    config = _read(config_path)
    atomic_json(directory / "config.json", config)
    _backend(config)
    pool = initial_pool()
    cases = []
    for q, u in product(config["trials"], config["controls"]):
        slot = f"initial-{q}-{u}"
        artifact = _artifact(slot, Route(q, u), pool, config)
        request, source = _case(slot, artifact, config, seed=config["source_development_seed"])
        cases.append((request, source))
    receipts = _batch(cases, directory / "development", workers)
    fit = fit_router(receipts, trials=tuple(config["trials"]), controls=tuple(config["controls"]))
    atomic_json(directory / "initial-router.json", fit.report())
    if fit.route is None or not all(
        row.get("program_ok") and row.get("u_started") for row in receipts
    ):
        raise ValueError("The initial crossing did not yield a complete route and episode records")
    prompt = propose_prompt(PUBLIC_GOAL, pool, receipts)
    (directory / "actor-prompt.txt").write_text(prompt, encoding="utf-8")
    print(f"actor prompt {directory / 'actor-prompt.txt'}", flush=True)


def _evidence(receipts: list[dict], stage: str) -> list[dict]:
    return [
        {
            "partition": row["partition"],
            "slot": row["slot"],
            "version": row["version"],
            "run_id": row["run_id"],
            "run_dir": f"{stage}/{row['run_dir']}" if row["run_dir"] else None,
            "receipt": f"{stage}/{row['slot']}/receipt.json",
        }
        for row in receipts
    ]


def _totals(receipts: list[dict]) -> dict:
    return {
        "requests": len(receipts),
        "recorded_steps": sum(row.get("steps_executed") or 0 for row in receipts),
        "recorded_tool_calls": sum(row.get("tool_calls") or 0 for row in receipts),
        "simulator_s": round(sum(row.get("simulator_duration_s") or 0 for row in receipts), 6),
        "worker_wall_s": round(sum(row["wall_s"] for row in receipts), 6),
    }


def _actor_source(directory: Path, response: Path | None, origin: Path | None) -> tuple[str, str]:
    if response is not None and origin is not None:
        stage = "actor-delegation"
        source = intake_actor(response, origin, directory / stage)
        (directory / stage / "prompt.txt").write_text(
            (directory / "actor-prompt.txt").read_text(encoding="utf-8"), encoding="utf-8"
        )
    else:
        stage = "actor"
        actor_dir = directory / stage
        if _read(actor_dir / "receipt.json")["status"] != "completed":
            raise ValueError("The configured actor call did not produce a completed response")
        source = _read(actor_dir / "response.json")["source"]
    return source, stage


def finish(directory: Path, workers: int, response: Path | None, origin: Path | None) -> bool:
    from geoevo.evaluation import freeze, validate

    if (response is None) != (origin is None):
        raise ValueError("A separate actor response requires its execution receipt")
    config = _read(directory / "config.json")
    _backend(config)
    initial_rows = _read(directory / "development/summary.json")
    initial_route = Route(**_read(directory / "initial-router.json")["route"])
    initial = initial_pool()
    source, actor_stage = _actor_source(directory, response, origin)
    actor = revise(source, parent=initial_route.low)
    pool = (*initial, actor)
    parent = _artifact("parent-1", initial_route, initial, config)

    (directory / "actor-candidates").mkdir()
    (directory / "actor-candidates" / "candidate.py").write_text(actor.source, encoding="utf-8")
    atomic_json(directory / "actor-candidates" / "candidate.json", asdict(actor))
    trials = tuple(config["trials"])
    cases = []
    for q in trials:
        version = f"development-actor-{q}"
        artifact = _artifact(version, Route(q, actor.version), pool, config, parent=parent.version)
        cases.append(_case(version, artifact, config, seed=config["source_development_seed"]))
    actor_rows = _batch(cases, directory / "actor-development", workers)
    candidate_fit = fit_router(actor_rows, trials=trials, controls=(actor.version,))
    expanded = fit_router(
        [*initial_rows, *actor_rows], trials=trials, controls=(*config["controls"], actor.version)
    )
    atomic_json(
        directory / "updated-router.json",
        {
            "expanded_pool": expanded.report(),
            "actor_candidate": candidate_fit.report(),
        },
    )
    if candidate_fit.route is None:
        raise ValueError("No candidate route had an evaluable development denominator")
    candidate = _artifact("candidate-1", candidate_fit.route, pool, config, parent=parent.version)

    gate_rows = _batch(_gate_cases((parent, candidate), config), directory / "independent", workers)
    decision = validate(parent, candidate, gate_rows)
    atomic_json(directory / "decision.json", decision)
    print(f"decision {decision['reason']}", flush=True)
    if decision["active_version"] is None:
        return False
    active = candidate if decision["accepted"] else parent

    # A fault must be terminal before scheduling its successor.
    faults = [
        _case(
            "invalid-depth",
            active,
            config,
            seed=config["fault_seed"],
            partition="fault-injection",
            invalid_sensor=True,
        ),
        _case(
            "step-budget",
            active,
            config,
            seed=config["fault_seed"],
            partition="fault-injection",
            max_steps=1,
        ),
    ]
    fault_rows = _batch(faults, directory / "faults", 1)
    invalid, budget = fault_rows
    invalid_ok = (
        invalid.get("failure_reason") == "invalid_slider_rgbd"
        and invalid.get("steps_executed") == 0
        and invalid.get("u_started") is False
        and invalid.get("environment_closed") is True
    )
    budget_ok = (
        budget.get("termination_reason") == "step_limit"
        and budget.get("steps_executed") == 1
        and budget.get("environment_closed") is True
    )
    all_rows = [*initial_rows, *actor_rows, *gate_rows, *fault_rows]
    evidence = (
        _evidence(initial_rows, "development")
        + _evidence(actor_rows, "actor-development")
        + _evidence(gate_rows, "independent")
        + _evidence(fault_rows, "faults")
    )
    freeze(
        active, directory=directory / "frozen", config=config, decision=decision, evidence=evidence
    )

    import subprocess
    import sys

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "geoevo.m2",
            "replay",
            "--directory",
            str(directory),
        ],
        check=False,
    )
    final_path = directory / "final-test/summary.json"
    final = _read(final_path) if final_path.is_file() else None
    passed = bool(
        invalid_ok
        and budget_ok
        and completed.returncode == 0
        and any(row.get("program_ok") and not row.get("task_success") for row in initial_rows)
        and all(row.get("run_id") and row.get("environment_closed") for row in all_rows)
    )
    actor_receipts = [
        str(path.relative_to(directory))
        for path in (
            directory / "actor/receipt.json",
            directory / "actor-delegation/receipt.json",
        )
        if path.is_file()
    ]
    counts = [_read(directory / path) for path in actor_receipts]
    atomic_json(
        directory / "summary.json",
        {
            "passed": passed,
            "decision": decision,
            "initial_route": asdict(initial_route),
            "candidate_route": asdict(candidate.route),
            "actor_evidence": f"{actor_stage}/receipt.json",
            "actor_attempts": sum(row.get("requested_calls", 0) for row in counts),
            "completed_actor_calls": sum(row["completed_calls"] for row in counts),
            "actor_receipts": actor_receipts,
            "invalid_sensor_handled": invalid_ok,
            "step_budget_handled": budget_ok,
            "development": _totals([*initial_rows, *actor_rows]),
            "selection": _totals([row for row in gate_rows if row["partition"] == "selection"]),
            "regression": _totals([row for row in gate_rows if row["partition"] == "regression"]),
            "faults": _totals(fault_rows),
            "final_test": final,
            "frozen": "frozen/program.json",
        },
    )
    return passed


def replay(directory: Path, output_dir: Path | None) -> bool:
    from geoevo.evaluation import evaluate, recover, trustworthy

    frozen = recover(directory / "frozen")
    _backend(frozen.config)
    request, _ = _case(
        "fresh-instance",
        frozen.artifact,
        frozen.config,
        seed=frozen.config["frozen_evaluation_seed"],
        partition="final-test",
    )
    output_dir = output_dir or directory / "final-test"
    receipt = evaluate(frozen, request, output_dir)
    distinct_run = receipt["run_id"] not in {entry["run_id"] for entry in frozen.evidence}
    passed = bool(distinct_run and trustworthy(receipt) and receipt["task_success"])
    atomic_json(
        output_dir / "summary.json",
        {
            "passed": passed,
            "recovered_version": frozen.artifact.version,
            "recovered_dependencies": [
                fragment.version for fragment in frozen.artifact.dependencies
            ],
            "recovered_runtime": frozen.runtime,
            "runner_pid": os.getpid(),
            "verified_prior_episodes": len(frozen.evidence),
            "fresh_run": distinct_run,
            "receipt": receipt,
        },
    )
    print(f"frozen {frozen.artifact.version} run={receipt['run_id']} success={passed}", flush=True)
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "finish", "replay"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model")
    parser.add_argument("--actor-timeout", type=int, default=180)
    parser.add_argument("--actor-response", type=Path)
    parser.add_argument("--actor-origin", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.stage == "prepare":
        prepare(directory, args.config, args.workers)
    elif args.stage == "generate":
        dispatch_actor(
            (directory / "actor-prompt.txt").read_text(encoding="utf-8"),
            directory / "actor",
            model=args.model,
            timeout_s=args.actor_timeout,
        )
    elif args.stage == "finish":
        return 0 if finish(directory, args.workers, args.actor_response, args.actor_origin) else 1
    else:
        return 0 if replay(directory, args.output_root) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
