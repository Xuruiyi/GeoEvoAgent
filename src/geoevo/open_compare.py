"""Matched exploratory comparison with four actor proposals per arm and block."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import fcntl
import importlib
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from textwrap import indent

from cap_harness.artifacts import atomic_json
from cap_harness.runtime import _ProgramValidator
from geoevo import comparison_evidence as evidence_report
from geoevo import open_actor, open_actor_ledger, open_budget
from geoevo.capabilities import ProgramSpec, Route
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, run
from geoevo.learn import _score
from geoevo.m3_compare import (
    _aggregate,
    _aggregate_key,
    _case,
    _exact,
    _full_cases,
    _json,
    _ok,
    _public_rows,
    _route_source,
    _score_key,
    _workset,
)
from geoevo.m3_report import verified_rollout
from geoevo.m3_supplement import planned_requests, read

ARMS = ("A", "B", "C")
STRUCTURED = ("Q1", "U1", "Q2", "U2")
FREE = ("C1", "C2", "C3", "C4")
STAGE_COUNTS = (4, 6, 2, 4)
DEFAULT_CONFIG = Path("configs/geoevo/open-compare.json")
ALLOCATIONS = {
    "common": "shared",
    "development": "learning",
    "selection": "selection",
    "confirmation": "confirmation",
    "diagnosis": "diagnosis",
    "initial_complete": "initial_complete",
    "always_empty": "same_u_empty",
}
BATCH_PHYSICAL_ALLOCATIONS = {
    "shared": "three_arm", "learning": "three_arm", "selection": "three_arm",
    "confirmation": "three_arm", "diagnosis": "three_arm", "recovery": "facilities",
    "initial_complete": "initial_completion", "same_u_empty": "empty_completion",
}
SOURCE_COLUMNS = (
    "evidence", "group", "stage", "q", "u", "repeat",
    "task_success", "program_ok", "steps_executed", "failed_phase", "constraints",
    "q_started", "u_started", "q_response_valid", "response", "actual_q", "actual_u",
    "observations", "public_diagnostics", "public_failure_label",
)


def _freeze_json(path: Path, value: object) -> None:
    _exact(path, _json(value) + "\n")


def _check_source(source: str) -> ast.Module:
    tree = ast.parse(source)
    _ProgramValidator().visit(tree)
    compile(tree, "<CaP proposal>", "exec")
    return tree


def _validate(config: dict) -> None:
    groups, blocks = config["groups"], config["blocks"]
    if len(groups) != 2 or len(set(groups.values())) != 2 or len(blocks) != 3:
        raise ValueError("Use three independent blocks with two anonymous physical groups")
    if not 1 <= config["workers"] <= 24 or not (
        1 <= config["block_workers"] <= 3
        and config["block_workers"] * config["workers"] <= 24
    ):
        raise ValueError("Use at most 24 aggregate simulator workers")
    if any(not key.isascii() or not key.isalnum() for key in (*blocks, *groups)):
        raise ValueError("Use alphanumeric ASCII block and group IDs")
    seen = set()
    for block in blocks.values():
        for part in ("development", "free_source", "selection", "confirmation", "diagnosis"):
            if set(block[part]) != set(groups):
                raise ValueError("Every partition must cover both registered groups")
            counts = []
            for group, value in block[part].items():
                seeds = [value] if part == "development" else value
                counts.append(len(seeds))
                for seed in seeds:
                    if type(seed) is not int or seed < 33000 or seed in seen:
                        raise ValueError("Use independent fresh source and holdout seeds")
                    seen.add(seed)
            expected = {
                "development": [1, 1], "free_source": [3, 3], "selection": [1, 2],
                "confirmation": [2, 2], "diagnosis": [2, 2],
            }[part]
            if sorted(counts) != expected:
                raise ValueError(f"Unexpected {part} denominator: {counts}")
    open_actor.validate_config(config["actor"], 36)
    if config["actor"]["max_calls"] != 36:
        raise ValueError("Register exactly four actor proposals per arm per block")
    if type(config.get("completion_controls", False)) is not bool:
        raise ValueError("completion_controls must be a boolean")


def _task(config: dict):
    return importlib.import_module(config["task"])


def _initial_pools(config: dict, task) -> tuple[dict, dict]:
    qs = {name: task.INITIAL_QS[name] for name in ("empty", config["initial_q"])}
    us = {name: task.INITIAL_US[name] for name in (config["strong_u"], config["backup_u"])}
    if len(qs) != 2 or len(us) != 2:
        raise ValueError("Register empty and bounded initial trials and two distinct controls")
    return qs, us


def _parent(config: dict, task) -> tuple[Route, str]:
    route = Route("empty", config["strong_u"])
    return route, task.compile_free(task.SHARED_FREE_SOURCE)


def _qualified(evidence: dict, actor: dict) -> bool:
    if evidence.get("test_only"):
        return actor["backend"] in {open_actor.OFFLINE, open_actor.FIXTURE} and (
            evidence.get("passed_task_gate") is True or evidence.get("status") == "qualified"
        )
    return actor["backend"] != open_actor.FIXTURE and evidence.get("passed_task_gate") is True


def _bind_task_qualification(config: dict, task, report_path: Path, evidence: dict) -> dict[Path, str]:
    """Bind a live comparison to the independently accepted original physical panel."""
    if evidence.get("test_only"):
        return {}
    panel = report_path.resolve().parent
    registration = panel / "registration.json"
    schedule = panel / "schedule.json"
    if any(
        not evidence.get(key) or Path(evidence[key]).resolve() != expected
        for key, expected in (("registration", registration), ("schedule", schedule))
    ):
        raise ValueError("Qualification must reference the original frozen registration and schedule")
    accepted = read(registration)
    stage = accepted["active_stage"]
    if (
        evidence["id"] != accepted["id"] or evidence["stage"] != stage
        or accepted["worker_module"] != task.WORKER_MODULE
        or accepted["stages"][stage].get("admission_panel") is not True
        or evidence.get("source_summary_matches") is not True
    ):
        raise ValueError("Qualification does not bind to the independently registered task")
    requested = planned_requests(accepted, stage, goal=task.GOAL, version=task.VERSION)
    if (
        [asdict(item) for item in requested] != read(schedule)
        or evidence["denominator"] != len(requested) or evidence["verified"] != len(requested)
    ):
        raise ValueError("Qualification does not bind to all registered verified physical slots")
    if {item.condition for item in requested} != set(config["groups"].values()):
        raise ValueError("Comparison physical conditions differ from the qualified panel")
    if any((item.max_steps, item.timeout_s) != (config["max_steps"], config["timeout_s"])
           for item in requested):
        raise ValueError("Comparison request limits differ from the qualified panel")
    proposed = {
        seed for block in config["blocks"].values() for partition in block.values()
        for value in partition.values() for seed in ([value] if isinstance(value, int) else value)
    }
    if proposed & {item.seed for item in requested}:
        raise ValueError("The qualification seeds must be independent of all comparison partitions")
    starting = panel / "frozen-source/strong.py"
    if starting.read_bytes() != _parent(config, task)[1].encode():
        raise ValueError("Accepted native task did not use the current frozen starting program")
    if config["task"] == "geoevo.open_task":
        from geoevo.open_task_report import report

        measured_fixture = accepted["fixture"]["button_stiffness_n_per_m"]
        if measured_fixture != {key: task.STIFFNESS_N_PER_M[key] for key in measured_fixture}:
            raise ValueError("Comparison spring stiffness differs from the qualified fixture")
        checked = report(panel)
        if not checked["passed_task_gate"] or (
            checked["response_resolution_m"] != evidence["response_resolution_m"]
        ):
            raise ValueError("Original native evidence does not reproduce the task qualification")
    elif module := getattr(task, "QUALIFICATION_MODULE", None):
        checked = importlib.import_module(module).report(panel)
        if not checked["passed_task_gate"] or checked != evidence:
            raise ValueError("Original native evidence does not reproduce the task qualification")
        for name in (task.WORKER_MODULE, accepted["policy_module"]):
            if (panel / "frozen-source" / f"{name}.py").read_bytes() != Path(
                importlib.import_module(name).__file__
            ).read_bytes():
                raise ValueError("Comparison task source differs from the qualified physical worker")
    else:
        raise ValueError("A live comparison requires a native task qualification scorer")
    return {
        file: file.read_text(encoding="utf-8")
        for file in (registration, schedule, starting)
    }


def _physical_journal(root: Path, config: dict) -> tuple[Path, dict]:
    actor = config["actor"]
    batch = open_actor_ledger.bound_batch(root, actor)
    if batch is None:
        return root, {}
    if actor["batch_allocation"] != "learning":
        raise ValueError("A live three-arm comparison requires the registered learning journal")
    return batch.parent, BATCH_PHYSICAL_ALLOCATIONS


def init(
    root: Path, config_path: Path, task_acceptance: Path | None = None,
    actor_config: Path = open_actor.DEFAULT_CONFIG,
) -> dict:
    config = read(config_path)
    config["actor"] = read(actor_config)
    _validate(config)
    budget_root, allocations = _physical_journal(root, config)
    if config.get("completion_controls"):
        pilot = read(budget_root / open_budget.CONFIG)
        extra = pilot["physical_allocation"]
        names = (ALLOCATIONS[role] for role in ("initial_complete", "always_empty"))
        if any(extra.get(allocations.get(name, name)) != 12 for name in names):
            raise ValueError("Register both four-per-block completion control allocations before comparison")
    task = _task(config)
    _initial_pools(config, task)
    config["max_steps"] = config.get("max_steps", task.MAX_STEPS)
    config["timeout_s"] = config.get("timeout_s", task.TIMEOUT_S)
    config["task_version"] = task.VERSION
    for dependency in ("geoevo.comparison_evidence", "geoevo.h3_archive_evidence",
                       "geoevo.open_actor_provider", "geoevo.open_actor_ledger"):
        if dependency not in config["task_sources"]:
            config["task_sources"].append(dependency)
    result = read(task_acceptance) if task_acceptance is not None else None
    if (
        result is None or not _qualified(result, config["actor"])
        or type(result.get("response_resolution_m")) not in {int, float}
        or not 0 < result["response_resolution_m"] < math.inf
    ):
        raise ValueError("Supply qualified task evidence and independently measured readout resolution")
    if result.get("task_version", task.VERSION) != task.VERSION:
        raise ValueError("Qualified task version differs from the registered worker")
    bindings = _bind_task_qualification(config, task, task_acceptance, result)
    config["response_resolution_m"] = result["response_resolution_m"]
    _freeze_json(root / "task-acceptance.json", result)
    for path, source in bindings.items():
        _exact(root / "task-qualification" / path.name, source)
    _freeze_json(root / "registration.json", config)
    _freeze_json(root / "runtime.json", _runtime())
    _exact(root / "starting-program.py", _parent(config, task)[1])
    for name in config["task_sources"]:
        module = importlib.import_module(name)
        _exact(
            root / "task-sources" / f"{name}.py",
            Path(module.__file__).read_text(encoding="utf-8"),
        )
    return config


def _load(root: Path):
    config = read(root / "registration.json")
    evidence = read(root / "task-acceptance.json")
    if (
        config["response_resolution_m"] != evidence["response_resolution_m"]
        or not _qualified(evidence, config["actor"])
    ):
        raise ValueError("Qualified readout resolution has changed")
    if read(root / "runtime.json") != _runtime():
        raise ValueError("The installed runtime differs from the registration")
    for name in config["task_sources"]:
        module = importlib.import_module(name)
        if Path(module.__file__).read_bytes() != (root / "task-sources" / f"{name}.py").read_bytes():
            raise ValueError(f"Registered source changed: {name}")
    task = _task(config)
    start = (root / "starting-program.py").read_bytes()
    if start != _parent(config, task)[1].encode():
        raise ValueError("Registered common parent changed")
    if not evidence.get("test_only"):
        originals = root / "task-qualification"
        registered = read(originals / "registration.json")
        scheduled = read(originals / "schedule.json")
        if (
            (originals / "strong.py").read_bytes() != start
            or registered["id"] != evidence["id"]
            or registered["active_stage"] != evidence["stage"]
            or len(scheduled) != evidence["denominator"]
        ):
            raise ValueError("Frozen task qualification binding changed")
    return config, task


def _verify(path: Path, receipt: dict) -> bool:
    if not verified_rollout(path, receipt):
        return False
    run_dir = path.parent.parent / receipt["run_dir"]
    pair = read(run_dir / "pair.json")
    return (
        read(run_dir / "run.json").get("status") == "finalized"
        and pair["response"] == receipt["response"]
        and (run_dir / "episode/reset.json").is_file()
        and (run_dir / "episode/steps.jsonl").is_file()
    )


def _read_attempt(panel: Path, attempt: Path, request: ExperimentRequest, source: str) -> dict:
    receipt_path = attempt / "receipt.json"
    receipt = read(receipt_path)
    assignment = asdict(request)
    if (
        read(attempt / "request.json") != assignment
        or any(receipt.get(key) != value for key, value in assignment.items())
        or (attempt / "program.py").read_text(encoding="utf-8") != source
    ):
        raise ValueError(f"Native attempt differs from frozen assignment: {attempt}")
    verified = _verify(receipt_path, receipt)
    if receipt.get("run_dir"):
        receipt["run_dir"] = str(attempt.parent.relative_to(panel) / receipt["run_dir"])
    return {
        **receipt,
        "verified": verified,
        "receipt_path": str(receipt_path.relative_to(panel)),
    }


def _recovery_plan(panel: Path, slot: str) -> list[dict]:
    path = panel / "recovery" / f"{slot}.json"
    return read(path) if path.is_file() else []


def _attempt_directory(panel: Path, slot: str, number: int) -> Path:
    return panel / f"attempt-{number:03d}" / slot


def _panel(root: Path, config: dict, task, panel: Path, allocation: str, items: list) -> dict:
    """Persist all assignments, resume independent slots, and preserve every attempt."""
    if len({request.slot for request, _ in items}) != len(items):
        raise ValueError(f"Duplicate simulation slots in {panel}")
    budget_root, allocations = _physical_journal(root, config)
    open_budget.check_seeds(budget_root, (request.seed for request, _ in items))
    _freeze_json(panel / "schedule.json", [asdict(request) for request, _ in items])

    new = defaultdict(list)
    cases = {}
    for request, source in items:
        _exact(panel / "programs" / f"{request.slot}.py", source)
        plan = _recovery_plan(panel, request.slot)
        attempt = _attempt_directory(panel, request.slot, len(plan) + 1)
        cases[request.slot] = attempt
        if not attempt.exists() and not open_budget.registered(budget_root, attempt):
            new["recovery" if plan else allocation].append((attempt, request, source))
    worker = run
    if config["actor"]["backend"] == open_actor.FIXTURE:
        worker = config.get("_fixture_worker")
        if new and worker is None:
            raise ValueError("A fixture comparison requires an explicitly injected physical receipt writer")
    errors = {}
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        pending = {}
        for label, launches in new.items():
            if allocations:
                open_actor_ledger.assert_batch_open(Path(config["actor"]["batch_ledger"]))
            open_budget.admit(budget_root, allocations.get(label, label), [attempt for attempt, _, _ in launches])
            for attempt, request, source in launches:
                pending[request.slot] = pool.submit(
                    worker, request, source, attempt.parent, worker_module=task.WORKER_MODULE,
                )
        for slot, future in pending.items():
            try:
                future.result()
            except OSError as exc:
                errors[slot] = str(exc)
    rows, states = [], {}
    for request, source in items:
        attempt = cases[request.slot]
        if (attempt / "receipt.json").is_file():
            row = _read_attempt(panel, attempt, request, source)
            rows.append(row)
            states[request.slot] = {
                "state": "verified" if row["verified"] else "unverified_terminal",
                "receipt": row["receipt_path"],
            }
        else:
            states[request.slot] = {
                "state": "reserved_no_receipt" if attempt.exists() or open_budget.registered(budget_root, attempt)
                else "unsubmitted",
                "attempt": str(attempt.relative_to(panel)),
                "error": errors.get(request.slot),
            }
    run_ids = [row["run_id"] for row in rows if row.get("run_id")]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError(f"Reused native episode in {panel}")
    progress = {
        "allocation": allocation, "denominator": len(items), "slots": states,
        "verified": sum(row["verified"] for row in rows),
        "successes": sum(row["verified"] and _ok(row) for row in rows),
        "failures": sum(
            (row["verified"] and not _ok(row)) or row["status"] == "wall_timeout" for row in rows
        ),
        "violations": sum(bool(row.get("constraints")) for row in rows),
        "unverified": len(items) - sum(row["verified"] for row in rows),
        "unresolved": len(items) - sum(
            row["verified"] or row["status"] == "wall_timeout" for row in rows
        ),
    }
    atomic_json(panel / "progress.json", progress)
    return {"rows": rows, **progress}


def _live_worker(attempt: Path) -> bool:
    expected = os.fsencode(str(attempt))
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"--worker" in args and expected in args:
            return True
    return False


def _scheduled_attempt(root: Path, panel: Path, slot: str) -> tuple[dict, Path]:
    panel = panel.resolve()
    if not panel.is_relative_to(root.resolve() / "blocks"):
        raise ValueError("Choose a registered comparison panel")
    schedule = {row["slot"]: row for row in read(panel / "schedule.json")}
    if slot not in schedule:
        raise ValueError("Choose a slot in the original schedule")
    plan = _recovery_plan(panel, slot)
    return schedule[slot], _attempt_directory(panel, slot, len(plan) + 1)


def reconcile(root: Path, panel: Path, slot: str) -> dict:
    """Recover the coordinator receipt from a finished native attempt without relaunching."""
    assignment, attempt = _scheduled_attempt(root, panel, slot)
    receipt_path = attempt / "receipt.json"
    if receipt_path.is_file():
        return {
            "state": "existing_receipt",
            "verified": _verify(receipt_path, read(receipt_path)),
            "receipt": str(receipt_path.relative_to(root)),
        }
    if _live_worker(attempt):
        return {"state": "worker_active", "slot": slot}
    natives = list(attempt.glob("*/run-*/run.json"))
    if len(natives) != 1:
        return {"state": "native_identity_unresolved", "slot": slot}
    identity = read(natives[0])
    directory = natives[0].parent
    if (
        identity.get("status") != "finalized"
        or not (directory / "outcome.json").is_file()
        or not (directory / "pair.json").is_file()
    ):
        return {"state": "native_terminal_unresolved", "slot": slot}
    if read(attempt / "request.json") != assignment or (
        (attempt / "program.py").read_bytes() != (panel / "programs" / f"{slot}.py").read_bytes()
    ):
        raise ValueError("Native request or source differ from the frozen assignment")
    pair, outcome = read(directory / "pair.json"), read(directory / "outcome.json")
    config = read(root / "registration.json")
    candidate = {
        **assignment, "case_id": slot, "status": "completed", "exit_code": None,
        "worker_module": _task(config).WORKER_MODULE, "wall_s": None,
        "run_id": identity["run_id"], "run_dir": str(directory.relative_to(attempt.parent)),
        "recovered_from_native_terminal": True,
        **{key: outcome[key] for key in (
            "program_ok", "task_success", "steps_executed", "simulator_duration_s",
            "termination_reason", "finalization_errors",
        )},
        **{key: pair.get(key) for key in (
            "failure_reason", "failed_phase", "q_started", "u_started", "actual_q", "actual_u",
            "response", "constraints", "program_constraints", "environment_closed", "tool_calls",
        )},
        "q_response_valid": (pair.get("q_response") or {}).get("valid", False),
        "actual_sampling": pair.get("sampling"),
    }
    if not _verify(receipt_path, candidate):
        raise ValueError("Native terminal files do not jointly establish a verified receipt")
    atomic_json(receipt_path, candidate)
    return {"state": "reconciled_native_terminal", "receipt": str(receipt_path.relative_to(root))}


def recover(root: Path, panel: Path, slot: str, evidence: Path) -> dict:
    """Authorize a new attempt only against an independently checked facility event."""
    _, old = _scheduled_attempt(root, panel, slot)
    _evidence = read(evidence)
    if _evidence.get("status") != "facility_failure" or not _evidence.get("reason"):
        raise ValueError("Recovery requires the diagnosis and disposition of a facility failure")
    plan = _recovery_plan(panel, slot)
    if _evidence.get("attempt") != str(old.relative_to(root)):
        raise ValueError("Facility disposition must identify the current native attempt")
    if not old.exists() or _live_worker(old):
        raise ValueError(f"Recovery needs an existing native directory and an exited worker: {old}")
    receipt = old / "receipt.json"
    if receipt.is_file():
        terminal = read(receipt)
        if _verify(receipt, terminal):
            raise ValueError("A validated native result keeps its original outcome")
        if terminal["status"] == "wall_timeout" and not _evidence.get("independent_host_failure"):
            raise ValueError("A wall timeout requires independent host evidence to qualify for recovery")
    if any(item.parent.joinpath("outcome.json").is_file() for item in old.glob("*/run-*/pair.json")):
        raise ValueError("Native terminal evidence exists; reconcile it before scheduling any replay")
    entry = {"attempt": str(old.relative_to(root)), "host_disposition": _evidence}
    atomic_json(panel / "recovery" / f"{slot}.json", [*plan, entry])
    return entry


def _items(config: dict, task, block: dict, label: str, pairs: Iterable, qs: dict, us: dict):
    items = []
    for index, ((assigned_q, q), (assigned_u, u)) in enumerate(pairs, start=1):
        for group, seed in block["development"].items():
            item = _case(
                config, task, f"{group}-c{index:02d}", "development", group, seed,
                q=q, u=u, version=label,
            )
            item = replace(item, sampling={
                **item.sampling, "stage": label, "assigned_q": assigned_q, "assigned_u": assigned_u,
                "fallback": assigned_q != q or assigned_u != u,
            })
            source = (
                _parent(config, task)[1] if (q, u) == ("empty", config["strong_u"])
                else _route_source(task, qs, us, Route(q, u))
            )
            items.append((item, source))
    return items


def _source_info(path: Path, kind: str) -> tuple[str | None, dict]:
    response = open_actor.source(path)
    if response is None:
        return None, {"status": "actor_response_failed"}
    try:
        tree = _check_source(response)
        entry = "run_policy" if kind.startswith("C") else kind[0].lower()
        if entry == "run_policy":
            candidates = [
                node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry
            ]
            if len(candidates) != 1 or ast.unparse(candidates[0].args) != "report":
                raise ValueError("A complete policy must define run_policy(report)")
        else:
            body = [node for node in tree.body if not isinstance(node, ast.Import)]
            ProgramSpec(path.name, entry, entry, ast.unparse(ast.Module(body=body, type_ignores=[])),
                        "ASPIRE actor")
    except (ValueError, SyntaxError) as exc:
        return None, {"status": "invalid_source", "error": str(exc)}
    _exact(path / "candidate.py", response)
    return response, {"status": "accepted_for_development"}


def _compile_free(task, sources: dict[str, str], selected: str) -> str:
    """Expose previous full policies with their own unchanged previous-policy bindings."""
    libraries = [f"def common_policy(report):\n{indent(task.SHARED_FREE_SOURCE.rstrip(), '    ')}"
                 "\n    return run_policy(report)"]
    previous = "common_policy"
    for kind, source in sources.items():
        name = f"policy_{kind.lower()}"
        libraries.append(
            f"def {name}(report):\n    previous_policy = {previous}\n"
            f"{indent(source.rstrip(), '    ')}\n    return run_policy(report)"
        )
        previous = name
        if kind == selected:
            break
    libraries.append(f"def run_policy(report):\n    return {previous}(report)")
    compiled = task.compile_free("\n\n".join(libraries))
    _check_source(compiled)
    return compiled


def _number(value) -> float | None:
    if type(value) in {int, float} and math.isfinite(value):
        return value
    return None


def _supported_routes(rows: list[dict], qs: dict, us: dict, resolution: float):
    blocks = defaultdict(lambda: defaultdict(list))
    responses = defaultdict(set)
    for row in rows:
        if row["partition"] != "development":
            raise ValueError("Only source records can fit a route")
        block = (row["sampling"]["group"], row["seed"])
        cells = blocks[block]
        q, u = row["q"], row["u"]
        if not row["verified"] or q not in qs or u not in us:
            continue
        if row["q_started"] is True and row["actual_q"] != q:
            continue
        if row["u_started"] is True and row["actual_u"] != u:
            continue
        response = _number(row["response"]) if row["q_started"] is True else None
        if response is not None:
            responses[q].add(response)
        cells[q, u].append({
            **row, "q_response_valid": response is not None,
            "u_started": row["u_started"] is True,
        })
    routes = [Route(q, u) for q, u in product(qs, us)]
    for q, readings in responses.items():
        if q == "empty":
            continue
        values = sorted(readings)
        for left, right in zip(values, values[1:]):
            if right - left >= resolution:
                middle = left + (right - left) / 2
                routes.extend(Route(q, low, high, middle) for low, high in permutations(us, 2))
    return tuple(sorted(
        (score for route in routes if (score := _score(route, blocks)).complete),
        key=_score_key,
    ))


def _label(value, limit: int = 60):
    return (
        value if isinstance(value, str) and len(value) <= limit and value.isascii()
        and value.replace("_", "").replace("-", "").isalnum() else None
    )


def _numbers(values):
    return [_number(value) for value in values] if isinstance(values, (tuple, list)) else None


def _public_table(panels: list[tuple[str, Path, list[dict]]], task=None) -> list[dict]:
    """Expose the same source-only public evidence schema as each own panel arrives."""
    table = []
    for stage, path, rows in panels:
        public = _public_rows(path, rows)
        for index, (row, data) in enumerate(zip(rows, public, strict=True), start=1):
            data["evidence"] = f"{stage}-{index}"
            data["stage"] = stage
            for key in ("failed_phase", "actual_q", "actual_u"):
                data[key] = _label(data[key])
            data["constraints"] = [
                label for value in data["constraints"] if (label := _label(value)) is not None
            ]
            observations = data.get("observations", {})
            compact_observations = {
                phase: [
                    _number(sample.get("timestamp_s")),
                    _numbers(sample.get("end_effector_m")),
                    _numbers(sample.get("slider_visible_median_m")),
                    _numbers(sample.get("button_visible_median_m")),
                ]
                for phase, sample in observations.items()
            }
            data["observations"] = compact_observations or None
            diagnostics = data.get("public_diagnostics") or {}
            residuals = [
                [_label(item[0]), _number(item[1]), _number(item[2])]
                for item in diagnostics.get("tracking_residuals", [])[-3:]
                if isinstance(item, list) and len(item) == 3
            ]
            press_events, shallow_residual = [], None
            report = {}
            if row.get("run_dir"):
                pair = path / row["run_dir"] / "pair.json"
                if pair.is_file():
                    report = read(pair).get("public_policy_diagnostics") or {}
                    shallow_residual = _number(report.get("shallow_hand_height_residual_m"))
                    events = report.get("button_public_press")
                    if isinstance(events, list):
                        press_events = [
                            _numbers(event[:4]) for event in events[-3:]
                            if isinstance(event, list) and len(event) >= 4
                        ]
            data["public_diagnostics"] = [
                _numbers(diagnostics.get("button_target_m")),
                _number(diagnostics.get("first_press_visible_travel_m")),
                residuals or None, shallow_residual, press_events or None,
            ]
            if projector := getattr(task, "public_diagnostics", None):
                data["public_diagnostics"] = projector(report, _label, _number, _numbers)
                if compact_observations:
                    data["observations"] = {phase: values[:3] for phase, values in compact_observations.items()}
            data["public_failure_label"] = _label(data.get("public_failure_label"))
            table.append({key: data.get(key) for key in SOURCE_COLUMNS})
    return table


def _objective(config: dict, arm: str, kind: str, stage_ids: dict, table: list[dict]) -> dict:
    latest = {"U1": "Q1", "Q2": "U1", "U2": "Q2"}.get(kind)
    own = {"Q2": "Q1", "U2": "U1"}.get(kind)
    initial_qs = {"empty", config["initial_q"]}
    initial_us = {config["strong_u"], config["backup_u"]}
    direct = []
    for row in table:
        if arm == "A":
            if (
                row["stage"] == latest
                and (row["q"] == stage_ids[latest] if latest.startswith("Q")
                     else row["u"] == stage_ids[latest])
            ):
                direct.append(row)
        elif arm == "B" and row["stage"] == own:
            if kind.startswith("Q") and row["q"] == stage_ids[own] and row["u"] in initial_us:
                direct.append(row)
            if kind.startswith("U") and row["u"] == stage_ids[own] and row["q"] in initial_qs:
                direct.append(row)
    base = [row for row in table if row["stage"] == "common"]
    focus = direct or base
    advice = {
        "Q1": "Find public trial responses where existing continuations differ in achieved request outcome.",
        "U1": "Design a continuation that improves complete requests and obeys all physical limits.",
        "Q2": "Design a new bounded trial for the remaining observed continuation coverage gap.",
        "U2": "Design a further continuation that addresses the remaining complete-request constraints and failures.",
    }.get(kind, "Revise one complete program using own measured outcomes or keep frozen code.")
    if arm == "A" and direct:
        if kind.startswith("Q"):
            advice += " Target measured new-control coverage; seek a useful trial only for remaining gaps."
        else:
            advice += " Target the real post-trial state and failures observed with the preceding new Q."
    elif arm == "B":
        advice += (
            " Keep the proposal objective independent of updates from the other search operator."
            " The matched public evidence remains available; focus this objective on the signal rows."
        )
    return {
        "operator": kind,
        "advice": advice,
        "signal": [row["evidence"] for row in focus],
        "groups": {
            group: {
                "complete": sum(row["task_success"] is True and not row["constraints"] for row in rows),
                "failures": [
                    row["evidence"] for row in rows
                    if row["task_success"] is not True or row["constraints"]
                ],
                "requests": len(rows),
            }
            for group in config["groups"]
            if (rows := [row for row in focus if row["group"] == group])
        },
    }


def _proposal_prompt(
    config: dict, task, arm: str, kind: str, stage_ids: dict, table: list[dict],
    qs: dict, us: dict, free_sources: dict,
) -> str:
    if kind.startswith("Q"):
        directive = (
            'Define def q(report) returning bool. Propose a bounded public action/readout before the '
            'next controller. A successful readout is a finite scalar in meters in report["response"]. '
            'Return clean failure visibly. The same run continues from the actual post-trial state.'
        )
    elif kind.startswith("U"):
        directive = (
            "Define def u(report) returning bool. Propose one continuation for the entire remaining "
            "request. Closed-loop public sensing, bounded inline trial actions, recovery, and revising "
            "the successor are allowed, including after the empty Q."
        )
    else:
        directive = (
            "Define def run_policy(report) returning bool. Propose one complete policy after the "
            "common entry. You may freely probe, inline, monitor, correct, recover, change control, "
            "record experience in the code, and add helpers. Use common_policy(report) for the shared "
            "frozen program; previous_policy(report) for your most recent available prior policy; "
            "policy_c1(report), policy_c2(report), etc. for named earlier proposals provided below. "
            "All execute from the caller's actual current physical state."
        )
    paragraphs = [
        'Return exactly one JSON object {"source": "<CaP Python>"} for one candidate. '
        "Only the listed public API is available at runtime. Do not call actor tools, read files, "
        "inspect the simulator, or use undisclosed material. Use normal Python syntax and import math "
        "if needed. Use bounded actions, no private identifiers, and no import-from. "
        f'The full request has a {config["max_steps"]}-step budget. '
        f'For threshold routing the independent development resolution is '
        f'{config["response_resolution_m"]:.6g} meters.',
        directive,
        "The public task and API", task.PUBLIC_API,
        "The same public helper implementation supplied to all arms", task.public_helpers(),
        "Reusable initial sources and own prior proposals",
    ]
    evidence = [
        "Derived proposal objective",
        _json(_objective(config, arm, kind, stage_ids, table)),
        "Observed source evidence. An anonymous group exists only in learning, not at runtime. "
        + getattr(
            task, "PUBLIC_EVIDENCE",
            "The four per-phase observation values are timestamp, end effector, red slider and blue cap. "
            "Public diagnostics list estimated button target, first visible travel, tracking residuals, "
            "shallow residual and recent public press events [timestamp, command depth, visual travel, residual].",
        ),
        _json({"columns": SOURCE_COLUMNS, "rows": [list(row.values()) for row in table]}),
    ]
    initial_qs, initial_us = _initial_pools(config, task)
    common = {
        "initial_q": initial_qs, "initial_u": initial_us, "starting_free": task.SHARED_FREE_SOURCE,
    }
    names_to_sources = {
        **{key: val for key, val in qs.items() if key not in initial_qs},
        **{key: val for key, val in us.items() if key not in initial_us},
        **{f"policy_{key.lower()}": val for key, val in free_sources.items()},
    }
    # Every prior source gets the same application capacity; named C policies stay callable in full.
    for capacity in (4096, 2048, 1024, 512, 256, 0):
        prior = {
            name: {
                "source_bytes": len(source.encode()),
                "source_prefix": source.encode()[:capacity].decode("utf-8", errors="ignore"),
            }
            for name, source in names_to_sources.items()
        }
        prompt = "\n".join((*paragraphs, _json({**common, "own_prior": prior}), *evidence)) + "\n"
        if len(prompt.encode()) <= config["actor"]["max_input_bytes"]:
            return prompt
    raise ValueError("Registered input capacity cannot hold the common API and source evidence")


def _proposal(
    root: Path, config: dict, task, block: str, arm: str, kind: str, stage_ids: dict,
    panels: list, qs: dict, us: dict, free_sources: dict,
):
    table = _public_table(panels, task)
    prompt = _proposal_prompt(config, task, arm, kind, stage_ids, table, qs, us, free_sources)
    slot = stage_ids[kind]
    path = open_actor.register(root, slot, prompt, block=block, arm=arm, kind=kind)
    receipt_path = path / "receipt.json"
    if not receipt_path.is_file():
        state = "submitted_no_terminal" if (path / "dispatch.json").is_file() else "awaiting_actor"
        return path, None, {"state": state, "slot": slot}
    actor_result = read(receipt_path)
    if actor_result["backend"] in {open_actor.BOUNDED, open_actor.FIXTURE}:
        if actor_result["status"] in {"unmetered", "bound_violation"}:
            return path, None, {"state": f"actor_{actor_result['status']}", "slot": slot}
        if actor_result["entered_calls"] < 1:
            return path, None, {"state": "actor_verified_no_entry", "slot": slot}
    elif actor_result.get("entered_calls") != 1:
        return path, None, {"state": "awaiting_reconciled_actor_entry", "slot": slot}
    candidate, status = _source_info(path, kind)
    _freeze_json(path / "candidate.json", {"kind": kind, **status})
    return path, candidate, None


def _structured_panel(
    config: dict, task, block: dict, kind: str, slot: str, source: str | None, stage_ids: dict,
    qs: dict, us: dict,
):
    initial_qs, initial_us = _initial_pools(config, task)
    strong = config["strong_u"]
    if kind.startswith("Q") and source is not None:
        qs[slot] = source
    if kind.startswith("U") and source is not None:
        us[slot] = source
    resolved_q = lambda label: (label, label if label in qs else config["initial_q"])
    resolved_u = lambda label: (label, label if label in us else strong)
    if kind == "Q1":
        pairs = [(resolved_q(slot), resolved_u(u)) for u in initial_us]
    elif kind == "U1":
        pairs = [
            (resolved_q(q), resolved_u(slot))
            for q in (*initial_qs, stage_ids["Q1"])
        ]
    elif kind == "Q2":
        pairs = [(resolved_q(slot), resolved_u(stage_ids["U1"]))]
    else:
        pairs = [(resolved_q(q), resolved_u(slot)) for q in ("empty", stage_ids["Q2"])]
    return _items(config, task, block, kind, pairs, qs, us)


def _free_panel(
    config: dict, task, block: dict, kind: str, slot: str, source: str | None, free_sources: dict,
):
    fallback = source is None
    if not fallback:
        free_sources[kind] = source
    version = next(reversed(free_sources), "common-parent")
    compiled = (
        _parent(config, task)[1] if version == "common-parent"
        else _compile_free(task, free_sources, version)
    )
    count = STAGE_COUNTS[FREE.index(kind)] // 2
    offset = FREE.index(kind)
    items = []
    for group, seeds in block["free_source"].items():
        for ordinal in range(count):
            request = _case(
                config, task, f"{group}-r{ordinal + 1}", "development", group,
                seeds[(ordinal + offset) % len(seeds)],
                q="empty" if version == "common-parent" else "free",
                u=config["strong_u"] if version == "common-parent" else version,
                version=version, repeat=ordinal + 1,
            )
            sampling = {
                **request.sampling, "stage": kind, "requested_candidate": slot, "fallback": fallback,
            }
            items.append((replace(request, sampling=sampling), compiled))
    return items


def _source_record(root: Path, panels: list) -> list[dict]:
    return [
        {"stage": stage, "receipt": str((directory / row["receipt_path"]).relative_to(root))}
        for stage, directory, rows in panels
        for row in rows
    ]


def _finalist(
    root: Path, config: dict, task, arm_dir: Path, arm: str, panels: list, qs: dict, us: dict,
    free_sources: dict,
) -> dict:
    rows = [row for _, _, group in panels for row in group]
    if arm == "C":
        parent_route, parent_source = _parent(config, task)
        strong_parent = [
            row for row in panels[0][2] if row["q"] == "empty" and row["u"] == config["strong_u"]
        ]
        options = {"common-parent": (asdict(parent_route), parent_source, _aggregate(strong_parent))}
        for kind in free_sources:
            panel_rows = next(values for stage, _, values in panels if stage == kind)
            options[kind] = (None, _compile_free(task, free_sources, kind), _aggregate(panel_rows))
        version, (route, compiled, score) = min(
            options.items(), key=lambda value: _aggregate_key(value[1][2])
        )
        alternatives = {key: value[2] for key, value in options.items()}
    else:
        supported = _supported_routes(rows, qs, us, config["response_resolution_m"])
        if supported:
            best = supported[0]
            compiled = _route_source(task, qs, us, best.route)
            route, score, version = asdict(best.route), asdict(best), "compiled"
        else:
            retained, compiled = _parent(config, task)
            route, score, version = asdict(retained), None, "common-parent"
        alternatives = [asdict(candidate) for candidate in supported]
    result = {
        "version": version, "route": route, "development": score, "supported_candidates": alternatives,
        "response_resolution_m": config["response_resolution_m"], "source_receipts": _source_record(root, panels),
    }
    _exact(arm_dir / "finalist.py", compiled)
    _freeze_json(arm_dir / "finalist.json", result)
    return result


def _shared_block(root: Path, config: dict, task, name: str) -> tuple[Path, dict]:
    block = config["blocks"][name]
    directory = root / "blocks" / name / "shared" / "development"
    qs, us = _initial_pools(config, task)
    pairs = [((q, q), (u, u)) for q, u in product(qs, us)]
    result = _panel(
        root, config, task, directory, ALLOCATIONS["common"],
        _items(config, task, block, "common", pairs, qs, us),
    )
    if result["unresolved"] == 0:
        rows = result["rows"]
        supported = _supported_routes(rows, qs, us, config["response_resolution_m"])
        complete = [asdict(score) for score in supported if score.route.high is None]
        if complete:
            best = Route(**complete[0]["route"])
            source = _parent(config, task)[1] if best == _parent(config, task)[0] else (
                _route_source(task, qs, us, best)
            )
            _exact(directory / "initial-complete.py", source)
        source_receipts = _source_record(root, [("common", directory, rows)])
        _freeze_json(directory / "initial-complete-ranking.json", {
            "partition": "common_source", "expected_requests": len(pairs) * len(block["development"]),
            "source_receipts": source_receipts,
            "best_complete": complete[0]["route"] if complete else None,
            "ranked_complete_paths": complete,
        })
        _freeze_json(directory / "source-table.json", {
            "workset": _workset(rows, tuple(qs), tuple(us)),
            "supported_routes": [asdict(candidate) for candidate in supported],
            "receipts": source_receipts,
        })
    return directory, result


def _advance_block(root: Path, config: dict, task, name: str) -> dict:
    shared_dir, shared = _shared_block(root, config, task, name)
    if shared["unresolved"]:
        return {"state": "pending_shared_source", "unresolved": shared["unresolved"]}
    block_dir = root / "blocks" / name
    block = config["blocks"][name]
    states = {}
    for arm in ARMS:
        arm_dir = block_dir / arm
        qs, us = _initial_pools(config, task)
        free_sources = {}
        stages = FREE if arm == "C" else STRUCTURED
        slot_ids = {kind: f"{name}-{arm}-{kind}" for kind in stages}
        panels = [("common", shared_dir, shared["rows"])]
        for index, kind in enumerate(stages):
            _, candidate, pending = _proposal(
                root, config, task, name, arm, kind, slot_ids, panels, qs, us, free_sources,
            )
            if pending:
                states[arm] = {"count_complete": index, **pending}
                break
            path = arm_dir / "development" / kind
            if arm == "C":
                items = _free_panel(config, task, block, kind, slot_ids[kind], candidate, free_sources)
            else:
                items = _structured_panel(
                    config, task, block, kind, slot_ids[kind], candidate, slot_ids, qs, us,
                )
            if len(items) != STAGE_COUNTS[index]:
                raise ValueError(f"Changed matched request allocation for {kind}")
            result = _panel(root, config, task, path, ALLOCATIONS["development"], items)
            if result["unresolved"]:
                states[arm] = {
                    "state": "pending_native_evidence", "count_complete": index, "stage": kind,
                    "unresolved": result["unresolved"],
                }
                break
            panels.append((kind, path, result["rows"]))
            if kind == "U1":
                _finalist(
                    root, config, task, arm_dir / "after-u1", arm, panels, qs, us, free_sources,
                )
        else:
            finalist = _finalist(root, config, task, arm_dir, arm, panels, qs, us, free_sources)
            states[arm] = {"state": "development_complete", "version": finalist["version"]}
    return {"state": "learning", "arms": states}


def _panel_stats(panel: dict) -> dict:
    rows = panel["rows"]
    return {
        **{key: panel[key] for key in ("denominator", "successes", "failures", "violations", "unresolved")},
        "unverified": panel["unverified"],
        "observed_cost": {
            key: sum(row.get(key) or 0 for row in rows)
            for key in ("steps_executed", "simulator_duration_s", "tool_calls", "wall_s")
        },
    }


def _selection_block(root: Path, config: dict, task, name: str) -> dict:
    directory, block = root / "blocks" / name, config["blocks"][name]
    if any(not (directory / arm / "finalist.json").is_file() for arm in ARMS):
        return {"state": "pending_learning"}
    parent_route, parent_source = _parent(config, task)
    shared_dir = directory / "shared" / "selection"
    parent = _panel(
        root, config, task, shared_dir, ALLOCATIONS["selection"],
        _full_cases(config, task, block, "selection", "common-parent", parent_source, asdict(parent_route)),
    )
    states = {}
    for arm in ARMS:
        arm_dir = directory / arm
        local_selection = arm_dir / "selection"
        final = read(arm_dir / "finalist.json")
        source = (arm_dir / "finalist.py").read_text(encoding="utf-8")
        candidate = _panel(
            root, config, task, local_selection, ALLOCATIONS["selection"],
            _full_cases(config, task, block, "selection", final["version"], source, final["route"]),
        )
        evidence = _matched_evidence(root, task, {
            "parent": (shared_dir, parent), "candidate": (local_selection, candidate),
        }, stage="independent_selection", routes={"parent": asdict(parent_route), "candidate": final["route"]})
        atomic_json(arm_dir / "selection-evidence.json", evidence)
        if parent["unverified"] or candidate["unresolved"]:
            states[arm] = {
                "state": "pending_independent_selection",
                "parent": _panel_stats(parent), "candidate": _panel_stats(candidate),
            }
            continue
        previous, new = parent["rows"], candidate["rows"]
        parent_stats = _aggregate(previous)
        child_stats = _aggregate(new)
        pairs = _paired_audit(root, {
            "parent": (shared_dir, previous), "candidate": (local_selection, new),
        })
        comparison = evidence["comparisons"]["parent_vs_candidate"]
        if candidate["unverified"] == 0 and comparison["unmatched"]:
            states[arm] = {"state": "unmatched_selection", "pairs": pairs}
            continue
        accepted = (
            candidate["unverified"] == 0
            and all(not row["constraints"] for row in new)
            and all(not _ok(old) or _ok(updated) for old, updated in zip(previous, new, strict=True))
            and _aggregate_key(child_stats) < _aggregate_key(parent_stats)
        )
        selected_dir, selected_rows = (local_selection, new) if accepted else (shared_dir, previous)
        manifest = {
            "version": final["version"] if accepted else "common-parent",
            "accepted_finalist": accepted,
            "route": final["route"] if accepted else asdict(parent_route),
            "selection": {"parent": parent_stats, "candidate": child_stats, "pairs": pairs},
            "source_receipts": final["source_receipts"],
            "tested_source": str(
                (selected_dir / selected_rows[0]["receipt_path"]).with_name("program.py").relative_to(root)
            ),
            "dependencies": config["task_sources"],
            "response_resolution_m": config["response_resolution_m"],
            "actor_slots": [f"{name}-{arm}-{stage}" for stage in (FREE if arm == "C" else STRUCTURED)],
        }
        frozen = arm_dir / "frozen"
        _exact(frozen / "program.py", source if accepted else parent_source)
        _freeze_json(frozen / "manifest.json", manifest)
        states[arm] = {"state": "frozen", "accepted_finalist": accepted, "version": manifest["version"]}
    return {"state": "selection", "arms": states}


def _native_action_trace(path: Path, steps: int) -> list:
    with path.open(encoding="utf-8") as handle:
        native = [json.loads(line) for line in handle]
    if [item["step_index"] for item in native] != list(range(1, steps + 1)):
        raise ValueError(f"Native controls differ from the terminal budget: {path}")
    return [item["action"] for item in native]


def _scheduled_rows(panel: Path, result: dict) -> list[dict]:
    observed = {row["slot"]: row for row in result["rows"]}
    schedule = read(panel / "schedule.json")
    keys = {item["slot"] for item in schedule}
    if (len(keys) != len(schedule) or len(keys) != result["denominator"]
            or len(observed) != len(result["rows"]) or set(observed) - keys):
        raise ValueError(f"Report differs from the frozen denominator: {panel}")
    return [
        observed.get(item["slot"], {**item, "verified": False, "status": "unresolved"})
        for item in schedule
    ]


def _matched_evidence(root: Path, task, panels: dict, *, stage: str, routes: dict,
                      before_q: bool = False) -> dict:
    synthetic = read(root / "task-acceptance.json").get("test_only", False)
    scorer = getattr(task, "comparison_evidence", None)
    resolution = read(root / "registration.json")["response_resolution_m"]

    def score(run_dir, pair, row):
        result = {"scoring_version": f"{task.WORKER_MODULE}:{task.VERSION}"}
        if not synthetic and scorer is not None:
            return {**result, **scorer(run_dir, pair, row)}
        measured = pair.get("q_response", {}).get("valid") and row["actual_q"] != "empty"
        response = _number(row.get("response"))
        if measured and response is not None and abs(response) >= resolution:
            result["first_reliable_public_read"] = {
                "source": "after_q", "simulator_s": (pair["public_samples"].get("after_q") or {}).get("timestamp_s"),
                "value_m": response, "registered_resolution_m": resolution,
            }
        if not synthetic:
            native = pair["host_evaluation"]
            result["native_successor"] = {"endpoint_success": native["endpoint_success"], **{
                field: value for field, value in native["final"].items()
                if field.startswith(("first_", "successor", "native_events"))
                or field.endswith(("_step", "_clear", "_stable"))
            }}
        return result

    axes, roles = {}, {}
    for role, (panel, result) in panels.items():
        rows = _scheduled_rows(panel, result)
        axes[role] = [(row["seed"], row["condition"], row["repeat"]) for row in rows]
        records = {}
        for key, row in zip(axes[role], rows, strict=True):
            if not row.get("receipt_path"):
                continue
            assignment = {field: row[field] for field in ExperimentRequest.__dataclass_fields__}
            records[key] = evidence_report.endpoint(
                panel / row["receipt_path"], assignment=assignment,
                program=panel / "programs" / f'{row["slot"]}.py', score=score,
                route=routes[role], evidence_class="synthetic" if synthetic else "native",
            )
        roles[role] = records
    expected = next(iter(axes.values()))
    if any(keys != expected for keys in axes.values()):
        raise ValueError("Comparison evidence omits or rearranges frozen assignments")

    def check(_key, _left, _right, a, b):
        result = evidence_report.match_entry(a, b, before_q=before_q)
        if not result["matched"]:
            return result
        phases = {}
        stamps = []
        for item in (a, b):
            pair = read(Path(item["pair"]))
            entry = pair["public_samples"].get("before_q")
            stamps.append(None if not entry else round(entry["timestamp_s"] / evidence_report.CONTROL_STEP_S))
        if all(stamp is not None and stamp > 0 for stamp in stamps):
            phases["common_entry"] = tuple((0, stamp) for stamp in stamps)
        return {"matched": True, "actions": evidence_report.action_comparison(a, b, phases=phases)}

    return {"stage": stage, "timing_resolution": evidence_report.TIME_RESOLUTION,
            **evidence_report.compare_registered(expected, roles, check_pair=check)}


def _paired_audit(root: Path, roles: dict, *, before_q: bool = False) -> list[dict]:
    import numpy as np

    assignments = [rows for _, rows in roles.values()]
    keys = lambda rows: [(row["seed"], row["sampling"]["group"]) for row in rows]
    if any(keys(rows) != keys(assignments[0]) for rows in assignments[1:]):
        raise ValueError("Different initial states or denominator in paired evaluation")
    result = []
    for matched in zip(*assignments, strict=True):
        reset = {}
        before = {}
        traces = {}
        details = {}
        reset_samples, before_samples = {}, {}
        for (role, (directory, _)), row in zip(roles.items(), matched, strict=True):
            data = {
                key: row.get(key) for key in (
                    "case_id", "run_id", "verified", "task_success", "program_ok", "constraints",
                    "steps_executed", "simulator_duration_s", "tool_calls", "wall_s",
                    "actual_q", "actual_u", "response", "failed_phase", "status",
                )
            }
            if row.get("receipt_path"):
                receipt = directory / row["receipt_path"]
                data["receipt"] = str(receipt.relative_to(root))
            details[role] = data
            if not row["verified"]:
                continue
            run_dir = directory / row["run_dir"]
            pair = read(run_dir / "pair.json")
            frames = run_dir / pair["public_entry_frames"]
            with np.load(frames) as capture:
                reset[role] = {key: capture[key] for key in capture if key.startswith("reset")}
                before[role] = {key: capture[key] for key in capture if key.startswith("before_q")}
            reset_samples[role] = pair["public_samples"].get("reset")
            before_samples[role] = pair["public_samples"].get("before_q")
            action_path = run_dir / "episode/steps.jsonl"
            traces[role] = _native_action_trace(action_path, row["steps_executed"])
            data.update(
                actions=str(action_path.relative_to(root)),
                public_frames=str(frames.relative_to(root)),
                public_samples=pair["public_samples"],
            )
        first = next(iter(roles))
        def same(arrays: dict) -> bool:
            expected = arrays.get(first) or {}
            return (
                len(arrays) == len(roles) and bool(expected)
                and all(set(expected) == set(candidate) and all(
                    np.array_equal(expected[key], candidate[key]) for key in expected
                ) for candidate in arrays.values())
            )
        result.append({
            "seed": matched[0]["seed"], "group": matched[0]["sampling"]["group"],
            "matched_public_reset": same(reset) and all(
                sample == reset_samples[first] for sample in reset_samples.values()
            ),
            "matched_public_pretrial": (
                same(before) and all(sample == before_samples[first] for sample in before_samples.values())
                if before_q else None
            ),
            "identical_actions": len(traces) == len(roles) and all(
                value == traces[first] for value in traces.values()
            ),
            "roles": details,
        })
    return result


def _control_plan(panel: Path, role: str, source: str, route: dict, plans: dict) -> dict:
    """Register a complete control or share the same frozen program on the same panel."""
    shared = next((name for name, (code, path) in plans.items() if (code, path) == (source, route)), None)
    registered = {"role": role, "route": route, "shared_role": shared, "expected": 4}
    _exact(panel / "program.py", source)
    _freeze_json(panel / "control.json", registered)
    return registered


def _add_control(root, config, task, block, partition, directory, control, panels):
    """Use the frozen path match or admit only the additional control panel."""
    role, shared = control["role"], control["shared_role"]
    if shared:
        panels[role] = panels[shared]
    else:
        panel = directory / "attempts"
        source = (directory / "program.py").read_text(encoding="utf-8")
        items = _full_cases(config, task, block, partition, role, source, control["route"])
        if len(items) != control["expected"]:
            raise ValueError(f"Changed registered control denominator: {role}")
        panels[role] = (panel, _panel(root, config, task, panel, ALLOCATIONS[role], items))


def _confirmation_block(root: Path, config: dict, task, name: str) -> dict:
    directory, block = root / "blocks" / name, config["blocks"][name]
    arms, panels, plans, manifests = {}, {}, {}, {}
    for arm in ARMS:
        frozen = directory / arm / "frozen"
        manifest = read(frozen / "manifest.json")
        source = (frozen / "program.py").read_text(encoding="utf-8")
        if (root / manifest["tested_source"]).read_text(encoding="utf-8") != source:
            raise ValueError(f"Frozen {name}/{arm} does not match independently tested source")
        plans[arm] = (source, manifest["route"])
        manifests[arm] = manifest
    control_dir = directory / "shared" / "initial-complete"
    control = None
    if config.get("completion_controls"):
        ranked = directory / "shared/development/initial-complete-ranking.json"
        if not ranked.is_file():
            raise ValueError("Source-only complete-path ranking must precede confirmation")
        leading = read(ranked)["best_complete"]
        if leading is not None:
            initial_source = ranked.with_name("initial-complete.py").read_text(encoding="utf-8")
            control = _control_plan(control_dir, "initial_complete", initial_source, leading, plans)
        else:
            _freeze_json(control_dir / "control.json", {"expected": 4, "reason": "no supported source path"})
    for arm in ARMS:
        manifest = manifests[arm]
        source = plans[arm][0]
        panel = directory / arm / "confirmation"
        result = _panel(
            root, config, task, panel, ALLOCATIONS["confirmation"],
            _full_cases(config, task, block, "confirmation", manifest["version"], source, manifest["route"]),
        )
        arms[arm] = _panel_stats(result)
        panels[arm] = (panel, result)
    if control is not None:
        _add_control(root, config, task, block, "confirmation", control_dir, control, panels)
        plans["initial_complete"] = (initial_source, control["route"])
    roles = {role: (panel, _scheduled_rows(panel, result))
             for role, (panel, result) in panels.items() if role in ARMS}
    paired = _paired_audit(root, roles)
    evidence = _matched_evidence(
        root, task, panels, stage="frozen_confirmation",
        routes={role: route for role, (_, route) in plans.items()},
    )
    if config.get("completion_controls") and control is None:
        evidence["missing_control"] = {"role": "initial_complete", "expected": 4, "observed": 0,
                                       "reason": "no supported complete source path"}
    if any(values["unverified"] for values in arms.values()):
        return {"state": "incomplete_confirmation", "arms": arms, "paired": paired, "evidence": evidence}
    deltas = {comparison: arms["A"]["successes"] - arms[comparison]["successes"] for comparison in "BC"}
    main_matched = all(evidence["comparisons"][key]["unmatched"] == 0 for key in ("A_vs_B", "A_vs_C"))
    status = "completed" if main_matched else "unmatched_confirmation"
    return {
        "state": status, "arms": arms, "paired": paired, "evidence": evidence,
        "A_net_complete_successes": deltas,
        "meets_progress": status == "completed" and all(value >= 1 for value in deltas.values())
        and arms["A"]["violations"] == 0,
    }


def _recorded_panel(directory: Path) -> list[dict]:
    slots = read(directory / "progress.json")["slots"]
    records = []
    for assignment in read(directory / "schedule.json"):
        slot = assignment["slot"]
        receipt = slots[slot].get("receipt")
        if receipt:
            source = (directory / "programs" / f"{slot}.py").read_text(encoding="utf-8")
            records.append(_read_attempt(
                directory, (directory / receipt).parent, ExperimentRequest(**assignment), source,
            ))
    return records


def _diagnosis_block(root: Path, config: dict, task, name: str) -> dict:
    directory, block = root / "blocks" / name, config["blocks"][name]
    arm = directory / "A"
    diagnostic = arm / "diagnosis"
    q1, u1 = (f"{name}-A-{stage}" for stage in ("Q1", "U1"))
    qs, baseline_us = _initial_pools(config, task)
    candidate = root / "actors" / u1 / "candidate.py"
    if not candidate.is_file():
        result = {
            "state": "mechanism_evidence_insufficient", "reason": "no executable new U1 in A",
            "denominator": 8, "requests": 0,
        }
        _freeze_json(diagnostic / "manifest.json", result)
        return result
    new_u = candidate.read_text(encoding="utf-8")
    q_source = root / "actors" / q1 / "candidate.py"
    if q_source.is_file():
        qs[q1] = q_source.read_text(encoding="utf-8")
    dirs = [
        directory / "shared" / "development",
        arm / "development" / "Q1",
        arm / "development" / "U1",
    ]
    data = [_recorded_panel(panel) for panel in dirs]
    fold = [row for rows in data for row in rows]
    resolution = config["response_resolution_m"]
    before = _supported_routes(fold, qs, baseline_us, resolution)
    after = _supported_routes(fold, qs, {u1: new_u}, resolution)
    if not before or not after or before[0].route.q not in {score.route.q for score in after}:
        result = {
            "state": "mechanism_evidence_insufficient", "reason": "missing measured same-U support",
            "denominator": 8, "requests": 0,
        }
        _freeze_json(diagnostic / "manifest.json", result)
        return result
    old, updated = before[0].route, after[0].route
    old_branch = old.high is not None
    source_before = task.compile_route(
        qs[old.q], new_u, new_u if old_branch else None,
        q_name=old.q, low_name=u1, high_name=u1 if old_branch else None,
        threshold=old.threshold,
    )
    source_after = _route_source(task, qs, {u1: new_u}, updated)
    sources = {"before": source_before, "after": source_after}
    frozen_routes = {
        "before": {"q": old.q, "low": u1, "high": u1 if old_branch else None, "threshold": old.threshold},
        "after": asdict(updated),
    }
    item_manifest = {
        "state": "registered", "scope": "A, retained Q structure with all leaves fixed to A U1",
        "original_structure": asdict(old), "structures": frozen_routes, "same_new_u": u1,
        "new_u_source": str(candidate.relative_to(root)), "response_resolution_m": resolution,
        "same_cross_table": _source_record(root, list(zip(("common", "Q1", "U1"), dirs, data, strict=True))),
        "after_supported": [asdict(item) for item in after],
        "denominator": 8,
    }
    _freeze_json(diagnostic / "manifest.json", item_manifest)
    empty_control = None
    empty_dir = diagnostic / "always-empty"
    if config.get("completion_controls"):
        empty = Route("empty", u1)
        empty_source = _route_source(task, qs, {u1: new_u}, empty)
        empty_control = _control_plan(empty_dir, "always_empty", empty_source, asdict(empty), {
            role: (source, frozen_routes[role]) for role, source in sources.items()
        })
    roles, results, panels = {}, {}, {}
    for role, source in sources.items():
        panel = diagnostic / role
        _exact(diagnostic / f"{role}.py", source)
        results[role] = _panel(
            root, config, task, panel, ALLOCATIONS["diagnosis"],
            _full_cases(config, task, block, "diagnosis", role, source, frozen_routes[role]),
        )
        roles[role] = (panel, _scheduled_rows(panel, results[role]))
        panels[role] = (panel, results[role])
    pairs = _paired_audit(root, roles, before_q=True)
    for pair in pairs:
        for row in pair["roles"].values():
            row["new_u_reached"] = row["actual_u"] == u1 if row["verified"] else None
        if not pair["matched_public_reset"] or not pair["matched_public_pretrial"]:
            pair["complete_success_delta"] = None
            pair["interpretation"] = "unverified_or_unmatched_initial_state"
        elif not all(row["new_u_reached"] for row in pair["roles"].values()):
            pair["complete_success_delta"] = None
            pair["interpretation"] = "new_u_not_reached_in_both_paths"
        else:
            delta = int(pair["roles"]["after"]["task_success"]) - int(pair["roles"]["before"]["task_success"])
            pair["complete_success_delta"] = delta
            pair["interpretation"] = "tied_complete_success" if delta == 0 else "different_complete_success"
    if empty_control is not None:
        _add_control(root, config, task, block, "diagnosis", empty_dir, empty_control, panels)
        frozen_routes = {**frozen_routes, "always_empty": empty_control["route"]}
    evidence = _matched_evidence(root, task, panels, stage="frozen_same_u", routes=frozen_routes, before_q=True)
    report = {
        "state": "incomplete_mechanism", "pairs": pairs, "denominator": 2 * len(pairs),
        "evidence": evidence,
        "results": {key: _panel_stats(value) for key, value in results.items()},
    }
    if all(result["unverified"] == 0 for result in results.values()):
        report.update(
            state="completed" if all(
                item["matched_public_reset"] and item["matched_public_pretrial"]
                and all(row["actual_u"] in {None, u1} for row in item["roles"].values())
                for item in pairs
            ) and evidence["comparisons"]["before_vs_after"]["unmatched"] == 0 else "unmatched_mechanism",
        )
    return report


def _shared_phase(root: Path, config: dict, task, name: str) -> dict:
    _, data = _shared_block(root, config, task, name)
    return _panel_stats(data)


def execute(root: Path, phase: str, blocks: list[str] | None = None, *, fixture_worker=None) -> dict:
    root = root.resolve()
    config, task = _load(root)
    if fixture_worker is not None:
        if config["actor"]["backend"] != open_actor.FIXTURE or not callable(fixture_worker):
            raise ValueError("The physical fixture writer requires an explicitly synthetic comparison")
        config["_fixture_worker"] = fixture_worker
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    selected = blocks or list(config["blocks"])
    if not set(selected) <= set(config["blocks"]) or len(selected) != len(set(selected)):
        raise ValueError("Select unique registered learning blocks")
    action = {
        "shared": _shared_phase, "advance": _advance_block, "freeze": _selection_block,
        "confirm": _confirmation_block, "diagnose": _diagnosis_block,
    }[phase]

    def block_action(name: str) -> tuple[str, dict]:
        result = action(root, config, task, name)
        atomic_json(root / "blocks" / name / f"{phase}.json", result)
        return name, result

    with (root / ".comparison.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phase in {"confirm", "diagnose"} and any(
            not (root / "blocks" / name / arm / "frozen" / file).is_file()
            for name, arm, file in product(config["blocks"], ARMS, ("manifest.json", "program.py"))
        ):
            return {name: {"state": "pending_complete_freeze"} for name in selected}
        with ThreadPoolExecutor(max_workers=config["block_workers"]) as pool:
            return dict(pool.map(block_action, selected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    registration = sub.add_parser("init")
    registration.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    registration.add_argument("--actor-config", type=Path, default=open_actor.DEFAULT_CONFIG)
    registration.add_argument("--task-acceptance", type=Path, required=True)
    registration.add_argument("--output-root", type=Path, required=True)
    for phase in ("shared", "advance", "freeze", "confirm", "diagnose", "status"):
        command = sub.add_parser(phase)
        command.add_argument("--output-root", type=Path, required=True)
        command.add_argument("--block", action="append")
    for phase in ("recover", "reconcile"):
        repair = sub.add_parser(phase)
        repair.add_argument("--output-root", type=Path, required=True)
        repair.add_argument("--panel", type=Path, required=True)
        repair.add_argument("--slot", required=True)
        if phase == "recover":
            repair.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.phase not in {"init", "status"} and read(root / "task-acceptance.json").get("test_only"):
        parser.error("Synthetic qualification is restricted to the explicit offline test runner")
    if args.phase == "init":
        result = init(root, args.config, args.task_acceptance, args.actor_config)
    elif args.phase == "status":
        config, _ = _load(root)
        result = {
            name: {
                phase: read(path) for phase in ("shared", "advance", "freeze", "confirm", "diagnose")
                if (path := root / "blocks" / name / f"{phase}.json").is_file()
            }
            for name in config["blocks"]
        }
    elif args.phase in {"recover", "reconcile"}:
        with (root / ".comparison.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = (
                recover(root, args.panel, args.slot, args.evidence) if args.phase == "recover"
                else reconcile(root, args.panel, args.slot)
            )
    else:
        result = execute(root, args.phase, args.block)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
