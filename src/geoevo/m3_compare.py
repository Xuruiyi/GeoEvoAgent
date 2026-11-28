"""Run the three-arm M3 source learning, selection, and frozen comparison."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import importlib
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
from textwrap import indent
from types import ModuleType

from cap_harness.artifacts import atomic_json
from geoevo import m3_actor
from geoevo.capabilities import ProgramSpec, Route
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, run
from geoevo.learn import RouteScore, fit_router

ARMS = ("A", "B", "C")
STAGES = {"A": ("q", "u"), "B": ("q", "u"), "C": ("free-1", "free-2")}
DEFAULT_CONFIG = Path("configs/geoevo/m3-compare.json")
_PUBLIC_FIELDS = (
    "task_success",
    "program_ok",
    "steps_executed",
    "failed_phase",
    "constraints",
    "q_started",
    "u_started",
    "q_response_valid",
    "response",
    "actual_q",
    "actual_u",
)
_SAMPLE_FIELDS = (
    "timestamp_s",
    "frame",
    "end_effector_m",
    "slider_visible_median_m",
    "button_visible_median_m",
)


class PendingEpisodes(RuntimeError):
    """An episode has started but has no terminal worker receipt."""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _exact(path: Path, text: str) -> None:
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Registered artifact changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".artifact-", dir=path.parent) as temporary:
            candidate = Path(temporary) / path.name
            candidate.write_text(text, encoding="utf-8")
            candidate.replace(path)


def _validate(config: dict) -> None:
    groups, blocks = config["groups"], config["blocks"]
    if not groups or not blocks or len(set(groups.values())) != len(groups):
        raise ValueError(
            "Register distinct anonymous source groups and at least one learning block"
        )
    if type(config["workers"]) is not int or config["workers"] < 1:
        raise ValueError("Register at least one simulation worker")
    block_workers = config.get("block_workers", 1)
    if type(block_workers) is not int or block_workers < 1:
        raise ValueError("Register at least one learning block worker")
    for label in (*groups.keys(), *blocks.keys()):
        if not label or not label.isascii() or not label.isalnum():
            raise ValueError("Block and group IDs must be alphanumeric ASCII")
    seen = set()
    for block in blocks.values():
        for part in ("development", "selection", "confirmation"):
            assignments = block[part]
            if set(assignments) != set(groups):
                raise ValueError("Every partition must cover every registered group")
            for value in assignments.values():
                if part == "confirmation":
                    if not isinstance(value, list) or not value:
                        raise ValueError("Register the complete nonempty confirmation panel")
                    seeds = value
                else:
                    seeds = [value]
                for seed in seeds:
                    if type(seed) is not int or seed < 0 or seed in seen:
                        raise ValueError(
                            "Independent partitions and learning blocks need distinct seeds"
                        )
                    seen.add(seed)
        expansion = block["free_development"]
        if set(expansion) != set(groups):
            raise ValueError("Free development must cover the same registered groups")
        for group, seeds in expansion.items():
            if (
                not isinstance(seeds, list)
                or len(seeds) != 3
                or seeds[0] != block["development"][group]
            ):
                raise ValueError(
                    "Free development needs the common seed then two fresh resets per group"
                )
            for seed in seeds[1:]:
                if type(seed) is not int or seed < 0 or seed in seen:
                    raise ValueError("Free development resets must stay distinct and source-only")
                seen.add(seed)
    m3_actor.validate_config(config["actor"], 6 * len(blocks))


def _task(config: dict) -> ModuleType:
    return importlib.import_module(config["task"])


def _initial_qs(config: dict, task: ModuleType) -> dict:
    return {key: task.INITIAL_QS[key] for key in ("empty", config["initial_q"])}


def _load(root: Path) -> tuple[dict, ModuleType]:
    config = m3_actor.read_json(root / "registration.json")
    if m3_actor.read_json(root / "runtime.json") != _runtime():
        raise ValueError("The installed runtime differs from the registration")
    task = _task(config)
    for name in config["task_sources"]:
        module = importlib.import_module(name)
        if (
            Path(module.__file__).read_bytes()
            != (root / "task-sources" / f"{name}.py").read_bytes()
        ):
            raise ValueError(f"Registered task source changed: {name}")
    return config, task


def init(root: Path, config_path: Path) -> dict:
    config = m3_actor.read_json(config_path)
    _validate(config)
    task = _task(config)
    config["max_steps"] = config.get("max_steps", task.MAX_STEPS)
    config["timeout_s"] = config.get("timeout_s", task.TIMEOUT_S)
    if (
        "empty" not in task.INITIAL_QS
        or config["initial_q"] == "empty"
        or config["initial_q"] not in task.INITIAL_QS
        or len(task.INITIAL_US) != 2
        or config["strong_u"] not in task.INITIAL_US
    ):
        raise ValueError("Register one bounded initial Q, empty Q, and a named strong control")
    root.mkdir(parents=True, exist_ok=True)
    _exact(root / "registration.json", _json(config) + "\n")
    _exact(root / "runtime.json", json.dumps(_runtime(), sort_keys=True) + "\n")
    for name in config["task_sources"]:
        module = importlib.import_module(name)
        _exact(
            root / "task-sources" / f"{name}.py", Path(module.__file__).read_text(encoding="utf-8")
        )
    return config


def _case(
    config: dict,
    task: ModuleType,
    slot: str,
    partition: str,
    group: str,
    seed: int,
    *,
    q: str,
    u: str,
    version: str,
    repeat: int = 1,
    pool: tuple[int, int] | None = None,
) -> ExperimentRequest:
    # Balanced assignment is deterministic. A frequency is never presented as a propensity.
    sampling = {"group": group, "design": "balanced_fixed_panel", "p_q": None, "p_u": None}
    if pool is not None:
        sampling.update(planned_q_count=pool[0], planned_u_count=pool[1])
    return ExperimentRequest(
        slot,
        condition=config["groups"][group],
        seed=seed,
        partition=partition,
        goal=task.GOAL,
        q=q,
        u=u,
        version=version,
        repeat=repeat,
        max_steps=config["max_steps"],
        timeout_s=config["timeout_s"],
        sampling=sampling,
    )


def _episode(task: ModuleType, directory: Path, item: tuple[ExperimentRequest, str | None]) -> dict:
    request, source = item
    case = directory / request.slot
    receipt = case / "receipt.json"
    if receipt.is_file():
        row = m3_actor.read_json(receipt)
        if m3_actor.read_json(case / "request.json") != asdict(request) or (
            source is not None and (case / "program.py").read_text(encoding="utf-8") != source
        ):
            raise ValueError(f"Simulation assignment changed: {case}")
        return row
    if case.exists():
        raise PendingEpisodes(f"Simulation slot has reserved state without receipt: {case}")
    if source is not None:
        return run(request, source, directory, worker_module=task.WORKER_MODULE)
    atomic_json(case / "request.json", asdict(request))
    row = {
        **asdict(request),
        "case_id": request.slot,
        "status": "actor_candidate_unavailable",
        "task_success": False,
        "program_ok": False,
        "constraints": [],
        "steps_executed": None,
        "u_started": None,
        "q_started": None,
        "run_dir": None,
    }
    atomic_json(receipt, row)
    return row


def _panel(task: ModuleType, directory: Path, items: list[tuple], workers: int) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = [executor.submit(_episode, task, directory, item) for item in items]
    return [item.result() for item in pending]


def _route_source(task: ModuleType, qs: dict, us: dict, route: Route) -> str:
    return task.compile_route(
        qs[route.q],
        us[route.low],
        None if route.high is None else us[route.high],
        q_name=route.q,
        low_name=route.low,
        high_name=route.high,
        threshold=route.threshold,
    )


def _pairs(
    config: dict,
    task: ModuleType,
    block: dict,
    label: str,
    qs: dict[str, str | None],
    us: dict[str, str | None],
) -> list[tuple[ExperimentRequest, str | None]]:
    cases = []
    for q, u, (group, seed) in product(qs, us, block["development"].items()):
        request = _case(
            config,
            task,
            f"{label}-{group}-{q}-{u}",
            "development",
            group,
            seed,
            q=q,
            u=u,
            version=label,
            pool=(len(qs), len(us)),
        )
        source = None
        if qs[q] is not None and us[u] is not None:
            source = _route_source(task, qs, us, Route(q, u))
        cases.append((request, source))
    return cases


def _free_cases(
    config: dict,
    task: ModuleType,
    block: dict,
    candidate: str,
    source: str | None,
    repeats: int,
    previous: str | None = None,
) -> list[tuple[ExperimentRequest, str | None]]:
    # A/B cross different fragments at matched resets. C repeats complete policies on fresh resets.
    compiled = None if source is None else _compile_free(task, source, previous)
    return [
        (
            _case(
                config,
                task,
                f"{candidate}-{group}-r{repeat}",
                "development",
                group,
                seed,
                q="free",
                u=candidate,
                version=candidate,
                repeat=repeat,
            ),
            compiled,
        )
        for group, seeds in block["free_development"].items()
        for repeat, seed in enumerate(seeds[:repeats], start=1)
    ]


def _compile_free(task: ModuleType, source: str, previous: str | None = None) -> str:
    libraries = {"common_policy": task.SHARED_FREE_SOURCE}
    if previous is not None:
        libraries["previous_policy"] = previous
    wrapped = [
        f"def {name}(report):\n{indent(body.rstrip(), '    ')}\n    return run_policy(report)"
        for name, body in libraries.items()
    ]
    return task.compile_free("\n\n".join((*wrapped, source)))


def _public_rows(directory: Path, rows: list[dict]) -> list[dict]:
    public = []
    for row in rows:
        if row["partition"] != "development":
            raise ValueError("Only source development evidence can reach an actor")
        data = {key: row.get(key) for key in _PUBLIC_FIELDS}
        value = data["response"]
        data["q_response_valid"] = (
            data["q_started"] is True and type(value) in {int, float} and math.isfinite(value)
        )
        if not data["q_response_valid"]:
            data["response"] = None
        group = row["sampling"]["group"]
        data.update(group=group, q=row["q"], u=row["u"], repeat=row["repeat"])
        if row.get("run_dir"):
            path = directory / row["run_dir"] / "pair.json"
            if path.is_file():
                pair = m3_actor.read_json(path)
                data["observations"] = {
                    phase: {key: sample[key] for key in _SAMPLE_FIELDS if key in sample}
                    for phase, sample in pair.get("public_samples", {}).items()
                    if phase in {"before_q", "after_q", "after_stroke", "after_u"}
                }
                diagnostics = pair.get("public_policy_diagnostics") or {}
                data["public_diagnostics"] = {
                    key: diagnostics[key]
                    for key in ("button_target_m", "first_press_visible_travel_m")
                    if key in diagnostics
                }
                if diagnostics.get("tracking_residuals"):
                    data["public_diagnostics"]["tracking_residuals"] = diagnostics[
                        "tracking_residuals"
                    ][-8:]
                reason = pair.get("failure_reason")
                if (
                    isinstance(reason, str)
                    and reason.isascii()
                    and reason.replace("_", "").isalnum()
                ):
                    data["public_failure_label"] = reason
        public.append(data)
    return public


def _ok(row: dict) -> bool:
    return row.get("task_success") is True and row.get("program_ok") is True


def _cost(row: dict) -> int:
    return row["max_steps"] if row.get("steps_executed") is None else row["steps_executed"]


def _workset(rows: list[dict], qs: tuple[str, ...], us: tuple[str, ...]) -> dict:
    groups: dict[str, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["sampling"]["group"]][row["q"], row["u"]].append(row)
    matrix = {}
    common = {}
    by_group = {}
    missing = []
    for q in qs:
        feasible = {}
        matrix[q] = {}
        for group, cells in groups.items():
            matrix[q][group] = {}
            feasible[group] = set()
            for u in us:
                observed = [row for row in cells[q, u] if row["status"] == "completed"]
                if not observed:
                    matrix[q][group][u] = None
                    missing.append({"group": group, "q": q, "u": u})
                    continue
                successes = sum(_ok(row) for row in observed)
                violations = sum(bool(row["constraints"]) for row in observed)
                matrix[q][group][u] = {
                    "n": len(observed),
                    "successes": successes,
                    "violations": violations,
                    "mean_steps": sum(_cost(row) for row in observed) / len(observed),
                }
                if successes == len(observed) and not violations:
                    feasible[group].add(u)
        common[q] = sorted(set.intersection(*feasible.values())) if feasible else []
        by_group[q] = {group: sorted(controls) for group, controls in feasible.items()}
    shortfalls = {}
    for u in us:
        entries = {group: cells.get(u) for group, cells in matrix.get("empty", {}).items()}
        known = [cell["successes"] / cell["n"] for cell in entries.values() if cell is not None]
        shortfalls[u] = {
            "empty_known_shortfall": sum(1 - p for p in known),
            "worst_known_success": min(known, default=None),
            "unknown_groups": [group for group, cell in entries.items() if cell is None],
        }
    return {
        "counts": matrix,
        "observed_feasible_controls_by_group": by_group,
        "common_observed_controls": common,
        "untested_or_missing_cells": missing,
        "empty_coverage_shortfall": shortfalls,
    }


def _prompt(
    task: ModuleType,
    arm: str,
    stage: int,
    public: list[dict],
    qs: dict,
    us: dict,
    previous: str | None,
    targets: dict | None,
    max_steps: int,
) -> str:
    kind = STAGES[arm][stage]
    if arm == "C":
        directive = """Search for one strong, freely written complete policy. You can preserve,
modify, add, inline, or omit active probes, implement any bounded route or normal closed-loop
feedback, change continuation and successor control, extract common functions, retain structured
experience in the source, or reuse frozen code using common_policy(report). When supplied,
the previous source can also be called as previous_policy(report), copied, or amended in the
returned source. Use the public goal and observed complete-request results when deciding how
to adapt. Define run_policy(report) and return a bool for program execution."""
    elif kind == "q":
        directive = """Propose one bounded trial as def q(report), returning a bool.
Include concrete motion or observation, a finite budget, a numerical public readout
in report["response"], and clean failure handling. The same compiler will evaluate the actual
consequences of this trial with both candidate continuation controls."""
        if arm == "A":
            directive += """
Use the shared control-result workset. Target differences where current continuations
have incompatible advantages, prioritizing usable feedback and the complete successor result."""
    else:
        directive = """Propose one continuation as def u(report), returning a bool.
Use legitimate feedback, adjust actions and any successor behavior needed for complete success.
Think of this as a continuation design usable on its own; the coordinator will test it under
the same preceding trial choices and route using real complete-request evidence."""
        if arm == "A":
            directive += """
Use the shared control-result workset and observed failures after the proposed trial
to revise the continuation repair target. Try to enlarge common coverage, including after
the empty trial. Treat missing evidence as unknown."""
    common = {
        "q_source_fragments": qs,
        "u_source_fragments": us,
        "starting_free_policy": task.SHARED_FREE_SOURCE,
    }
    if previous is not None:
        common["previous_free_policy"] = previous
    parts = [
        "You are the ASPIRE CaP actor. Return one JSON object with a single nonempty string field",
        '"source" containing executable Python for one candidate. Use only the supplied public',
        "packet. Do not call tools, access the workspace or other files, inspect the simulator,",
        "or access external material. The coordinator executes, records, and validates candidates.",
        "CaP accepts bounded loops and regular Python functions. Use import math when needed. "
        "Avoid import-from statements, private names or attributes, file operations, and "
        "libraries outside this public packet.",
        f"The entire physical request has a {max_steps}-step control budget.",
        directive,
        "Public task and API",
        task.PUBLIC_API,
        "Exact common public helper implementation",
        task.public_helpers(),
        "Reusable common program sources",
        _json(common),
        "Measured source evidence. Group identifiers are anonymous learning aggregates and",
        "are unavailable at runtime. Each row is one observed complete-request attempt.",
        _json(public),
    ]
    if targets is not None:
        parts.extend(("Observed shared workset and proposal targets", _json(targets)))
    return "\n".join(parts) + "\n"


def _candidate(path: Path, kind: str) -> str | None:
    source = m3_actor.source(path)
    if source is None:
        atomic_json(path / "candidate.json", {"status": "actor_response_failed", "kind": kind})
        return None
    try:
        tree = ast.parse(source)
        if kind in {"q", "u"}:
            # CaP permits an explicit math import alongside the single Q/U entry.
            # Keep the actor's full source for compilation and raw evidence.
            body = [
                node
                for node in tree.body
                if not (
                    isinstance(node, ast.Import)
                    and len(node.names) == 1
                    and node.names[0].name == "math"
                    and node.names[0].asname is None
                )
            ]
            entry_source = ast.unparse(ast.Module(body=body, type_ignores=[]))
            ProgramSpec(path.name, kind, kind, entry_source, "ASPIRE actor")
        else:
            entry = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "run_policy"
            ]
            if len(entry) != 1 or ast.unparse(entry[0].args) != "report":
                raise ValueError("Free policy must define run_policy(report)")
    except (SyntaxError, ValueError) as exc:
        atomic_json(
            path / "candidate.json",
            {"status": "invalid", "kind": kind, "error": str(exc)},
        )
        return None
    _exact(path / "candidate.py", source)
    atomic_json(path / "candidate.json", {"status": "accepted_for_development", "kind": kind})
    return source


def _proposal(
    root: Path,
    config: dict,
    task: ModuleType,
    block_name: str,
    arm: str,
    stage: int,
    public: list[dict],
    rows: list[dict],
    qs: dict,
    us: dict,
    previous: str | None = None,
) -> tuple[Path, str | None]:
    kind = STAGES[arm][stage]
    slot = f"{block_name}-{arm}-{kind}"
    targets = None
    if arm == "A":
        preceding_failures = []
        if stage == 1:
            q = f"{block_name}-{arm}-q"
            relevant = [
                {
                    key: row[key]
                    for key in ("group", "q", "u", "failed_phase", "constraints", "response")
                }
                for row in public
                if row["q"] == q and row["u_started"] is True and row["task_success"] is not True
            ]
            preceding_failures = [
                {key: row[key] for key in ("group", "q", "u", "failed_phase", "constraints")}
                for row in public
                if row["q"] == q and row["u_started"] is False
            ]
        else:
            relevant = []
        targets = {
            **_workset(rows, tuple(qs), tuple(us)),
            "latest_q_continuation_failures": relevant,
            "latest_q_failures_before_continuation": preceding_failures,
        }
    path = m3_actor.register(
        root,
        slot,
        _prompt(task, arm, stage, public, qs, us, previous, targets, config["max_steps"]),
        block=block_name,
        arm=arm,
        kind=kind,
    )
    return path, _candidate(path, kind) if (path / "receipt.json").is_file() else None


def _score_key(score: RouteScore) -> tuple:
    route = score.route
    return (
        score.violations,
        -score.successes,
        score.mean_steps,
        route.high is not None,
        route.q != "empty",
        route.q,
        route.low,
        route.high or "",
        route.threshold or 0.0,
    )


def _optimized(rows: list[dict], qs: dict, us: dict) -> tuple[RouteScore, ...]:
    # Unknown execution remains absent, but measured policy/physical failure stays in the table.
    expected = len({(row["condition"], row["goal"], row["seed"], row["repeat"]) for row in rows})
    observed = []
    for row in rows:
        if row["status"] in {"completed", "wall_timeout"}:
            value = row.get("response")
            valid = (
                row.get("q_started") is True
                and type(value) in {int, float}
                and math.isfinite(value)
            )
            observed.append({**row, "q_response_valid": valid})
    fit = fit_router(observed, trials=tuple(qs), controls=tuple(us))
    return tuple(score for score in fit.scores if score.complete and score.groups == expected)


def _score_change(before: tuple[RouteScore, ...], after: tuple[RouteScore, ...]) -> dict:
    def by_trial(scores: tuple[RouteScore, ...]) -> dict:
        best = {}
        for score in scores:
            best.setdefault(score.route.q, asdict(score))
        return best

    return {"before_new_u": by_trial(before), "after_new_u": by_trial(after)}


def _fixed_diagnostic(directory: Path, rows: list[dict], qs: dict, us: dict) -> None:
    scores = _optimized(rows, qs, us)
    result = {
        "source": "common development crossing",
        "additional_simulator_requests": 0,
        "additional_actor_calls": 0,
        "workset": _workset(rows, tuple(qs), tuple(us)),
        "routes_supported": [asdict(score) for score in scores],
        "best_route": asdict(scores[0]) if scores else None,
        "best_empty_route": next(
            (asdict(score) for score in scores if score.route.q == "empty"),
            None,
        ),
    }
    atomic_json(directory / "route-diagnostic.json", result)


def _structured_choice(
    directory: Path,
    config: dict,
    task: ModuleType,
    shared: list[dict],
    q_rows: list[dict],
    u_rows: list[dict],
    q_id: str,
    q_source: str | None,
    u_id: str,
    u_source: str | None,
) -> dict:
    qs, us = _initial_qs(config, task), dict(task.INITIAL_US)
    if q_source is not None:
        qs[q_id] = q_source
    if u_source is not None:
        us[u_id] = u_source
    rows = shared + q_rows + u_rows
    original = _optimized(rows, qs, task.INITIAL_US)
    updated_us = {config["strong_u"]: us[config["strong_u"]]}
    if u_source is not None:
        updated_us[u_id] = u_source
    updated = _optimized(rows, qs, updated_us)
    best = min((*original, *updated), key=_score_key, default=None)
    if best is None:
        route = Route("empty", config["strong_u"])
        development = None
    else:
        route, development = best.route, asdict(best)
    source = _route_source(task, qs, us, route)
    _exact(directory / "finalist.py", source)
    result = {
        "version": f"routed-{route.q}-{route.low}",
        "route": asdict(route),
        "development": development,
        "table": _workset(rows, tuple(qs), tuple(us)),
        "q_value_reassessment": _score_change(original, updated),
        "development_slots": [row["case_id"] for row in q_rows + u_rows],
    }
    atomic_json(directory / "finalist.json", result)
    return result


def _aggregate(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sampling"]["group"]].append(row)
    groups = {
        group: {
            "requests": len(cases),
            "successes": sum(_ok(row) for row in cases),
            "violations": sum(bool(row["constraints"]) for row in cases),
            "mean_steps": sum(_cost(row) for row in cases) / len(cases),
        }
        for group, cases in grouped.items()
    }
    return {
        "requests": len(rows),
        "successes": sum(item["successes"] for item in groups.values()),
        "mean_group_success": sum(item["successes"] / item["requests"] for item in groups.values())
        / len(groups),
        "mean_group_violation": sum(
            item["violations"] / item["requests"] for item in groups.values()
        )
        / len(groups),
        "mean_group_steps": sum(item["mean_steps"] for item in groups.values()) / len(groups),
        "groups": groups,
    }


def _aggregate_key(score: dict) -> tuple:
    return score["mean_group_violation"], -score["mean_group_success"], score["mean_group_steps"]


def _free_choice(
    directory: Path,
    config: dict,
    task: ModuleType,
    shared: list[dict],
    first_rows: list[dict],
    second_rows: list[dict],
    first: str | None,
    second: str | None,
) -> dict:
    strong = config["strong_u"]
    common = [row for row in shared if row["q"] == "empty" and row["u"] == strong]
    contenders = [("common-free", task.compile_free(task.SHARED_FREE_SOURCE), _aggregate(common))]
    for rows, candidate, previous in ((first_rows, first, None), (second_rows, second, first)):
        if candidate is not None:
            contenders.append(
                (rows[0]["version"], _compile_free(task, candidate, previous), _aggregate(rows))
            )
    version, selected, score = min(contenders, key=lambda item: _aggregate_key(item[2]))
    _exact(directory / "finalist.py", selected)
    result = {
        "version": version,
        "development": score,
        "alternatives": {version: evidence for version, _, evidence in contenders},
        "development_slots": [row["case_id"] for row in first_rows + second_rows],
    }
    atomic_json(directory / "finalist.json", result)
    return result


def _advance_block(root: Path, config: dict, task: ModuleType, name: str) -> dict:
    block, directory = config["blocks"][name], root / "blocks" / name
    shared_dir = directory / "shared" / "development"
    qs, us = _initial_qs(config, task), task.INITIAL_US
    shared = _panel(
        task,
        shared_dir,
        _pairs(config, task, block, "common", qs, us),
        config["workers"],
    )
    _fixed_diagnostic(shared_dir.parent, shared, qs, us)
    if not all(_verified(row) for row in shared):
        return {"state": "pending_valid_shared_source"}
    public = _public_rows(shared_dir, shared)
    stage_one = {
        arm: _proposal(root, config, task, name, arm, 0, public, shared, qs, us) for arm in ARMS
    }
    # The independent control is committed against the same starting table as its independent Q.
    independent_u = _proposal(root, config, task, name, "B", 1, public, shared, qs, us)
    states = {}
    for arm in ARMS:
        arm_dir = directory / arm
        development = arm_dir / "development"
        path, first = stage_one[arm]
        if not (path / "receipt.json").is_file():
            states[arm] = {"state": "awaiting_actor", "slot": path.name}
            continue
        first_items = (
            _free_cases(config, task, block, path.name, first, len(us))
            if arm == "C"
            else _pairs(config, task, block, "new-q", {path.name: first}, us)
        )
        try:
            first_rows = _panel(task, development, first_items, config["workers"])
        except PendingEpisodes as exc:
            states[arm] = {"state": "pending_episode", "reason": str(exc)}
            continue
        q_pool = {**qs, path.name: first} if arm != "C" else qs
        if arm == "B":
            next_path, second = independent_u
        else:
            ahead_public = public + _public_rows(development, first_rows)
            next_path, second = _proposal(
                root,
                config,
                task,
                name,
                arm,
                1,
                ahead_public,
                shared + first_rows,
                q_pool,
                us,
                previous=first if arm == "C" else None,
            )
        if not (next_path / "receipt.json").is_file():
            states[arm] = {"state": "awaiting_actor", "slot": next_path.name}
            continue
        second_items = (
            _free_cases(config, task, block, next_path.name, second, len(qs) + 1, previous=first)
            if arm == "C"
            else _pairs(config, task, block, "new-u", q_pool, {next_path.name: second})
        )
        try:
            second_rows = _panel(task, development, second_items, config["workers"])
        except PendingEpisodes as exc:
            states[arm] = {"state": "pending_episode", "reason": str(exc)}
            continue
        if arm == "C":
            finalist = _free_choice(
                arm_dir,
                config,
                task,
                shared,
                first_rows,
                second_rows,
                first,
                second,
            )
        else:
            finalist = _structured_choice(
                arm_dir,
                config,
                task,
                shared,
                first_rows,
                second_rows,
                path.name,
                first,
                next_path.name,
                second,
            )
        states[arm] = {"state": "development_complete", "finalist": finalist["version"]}
    return states


def _full_cases(
    config: dict,
    task: ModuleType,
    block: dict,
    partition: str,
    version: str,
    source: str,
    route: dict | None,
) -> list[tuple[ExperimentRequest, str]]:
    cases = []
    for group, value in block[partition].items():
        seeds = value if isinstance(value, list) else [value]
        for repeat, seed in enumerate(seeds, start=1):
            q = "free" if route is None else route["q"]
            u = version if route is None else route["low"] if route["high"] is None else "routed"
            cases.append(
                (
                    _case(
                        config,
                        task,
                        f"{group}-r{repeat}",
                        partition,
                        group,
                        seed,
                        q=q,
                        u=u,
                        version=version,
                        repeat=repeat,
                    ),
                    source,
                )
            )
    return cases


def _verified(row: dict) -> bool:
    return (
        row["status"] == "completed"
        and row.get("environment_closed") is True
        and bool(row.get("run_id"))
        and not row.get("finalization_errors")
    )


def _freeze_block(root: Path, config: dict, task: ModuleType, name: str) -> dict:
    directory, block = root / "blocks" / name, config["blocks"][name]
    if any(not (directory / arm / "finalist.json").is_file() for arm in ARMS):
        return {"state": "pending_development"}
    parent_route = asdict(Route("empty", config["strong_u"]))
    parent_source = _route_source(task, task.INITIAL_QS, task.INITIAL_US, Route(**parent_route))
    parent = _panel(
        task,
        directory / "shared" / "selection",
        _full_cases(config, task, block, "selection", "common-parent", parent_source, parent_route),
        config["workers"],
    )
    parent_score = _aggregate(parent)
    if not all(_verified(row) for row in parent):
        return {"state": "pending_valid_common_parent_selection"}
    choices = {}
    for arm in ARMS:
        arm_dir = directory / arm
        finalist = m3_actor.read_json(arm_dir / "finalist.json")
        source = (arm_dir / "finalist.py").read_text(encoding="utf-8")
        chosen = _panel(
            task,
            arm_dir / "selection",
            _full_cases(
                config,
                task,
                block,
                "selection",
                finalist["version"],
                source,
                finalist.get("route"),
            ),
            config["workers"],
        )
        score = _aggregate(chosen)
        accepted = (
            all(_verified(row) for row in chosen)
            and all(not _ok(old) or _ok(new) for old, new in zip(parent, chosen, strict=True))
            and all(
                bool(new["constraints"]) <= bool(old["constraints"])
                for old, new in zip(parent, chosen, strict=True)
            )
            and _aggregate_key(score) < _aggregate_key(parent_score)
        )
        manifest = {
            "accepted_finalist": accepted,
            "version": finalist["version"] if accepted else "common-parent",
            "route": finalist.get("route") if accepted else parent_route,
            "selection": {"common_parent": parent_score, "finalist": score},
            "selection_receipts": {
                "common_parent": [
                    str(
                        directory.joinpath(
                            "shared", "selection", row["case_id"], "receipt.json"
                        ).relative_to(root)
                    )
                    for row in parent
                ],
                "finalist": [
                    str(
                        arm_dir.joinpath("selection", row["case_id"], "receipt.json").relative_to(
                            root
                        )
                    )
                    for row in chosen
                ],
            },
        }
        freeze_dir = arm_dir / "frozen"
        _exact(freeze_dir / "program.py", source if accepted else parent_source)
        _exact(freeze_dir / "manifest.json", _json(manifest) + "\n")
        choices[arm] = manifest
    return {"state": "frozen", "arms": choices}


def _confirm_block(root: Path, config: dict, task: ModuleType, name: str) -> dict:
    directory, block = root / "blocks" / name, config["blocks"][name]
    result = {}
    for arm in ARMS:
        arm_dir = directory / arm
        frozen = arm_dir / "frozen"
        manifest = m3_actor.read_json(frozen / "manifest.json")
        source = (frozen / "program.py").read_text(encoding="utf-8")
        prior = "finalist" if manifest["accepted_finalist"] else "common_parent"
        validated = root / manifest["selection_receipts"][prior][0]
        if source != validated.with_name("program.py").read_text(encoding="utf-8"):
            raise ValueError(f"Frozen program does not match its tested selection source: {frozen}")
        rows = _panel(
            task,
            arm_dir / "confirmation",
            _full_cases(
                config,
                task,
                block,
                "confirmation",
                manifest["version"],
                source,
                manifest["route"],
            ),
            config["workers"],
        )
        result[arm] = {
            **_aggregate(rows),
            "version": manifest["version"],
            "verified": sum(_verified(row) for row in rows),
            "receipts": [
                str(
                    arm_dir.joinpath("confirmation", row["case_id"], "receipt.json").relative_to(
                        root
                    )
                )
                for row in rows
            ],
        }
    return {"state": "completed", "arms": result}


def execute(root: Path, phase: str, blocks: list[str] | None = None) -> dict:
    config, task = _load(root)
    os.environ.pop("EGL_PLATFORM", None)
    os.environ.update(config["backend_environment"])
    selected = blocks or list(config["blocks"])
    if not set(selected) <= set(config["blocks"]):
        raise ValueError("Choose a registered learning block")
    action = {
        "advance": _advance_block,
        "freeze": _freeze_block,
        "confirm": _confirm_block,
    }[phase]

    def execute_block(name: str) -> dict:
        try:
            result = action(root, config, task, name)
        except PendingEpisodes as exc:
            result = {"state": "pending_episode", "reason": str(exc)}
        atomic_json(root / "blocks" / name / f"{phase}.json", result)
        return result

    # Preserve per-arm progress and avoid two coordinators opening the same experiment slot.
    with (root / ".comparison.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if phase == "confirm" and any(
            not (root / "blocks" / name / arm / "frozen" / artifact).is_file()
            for name, arm, artifact in product(
                config["blocks"], ARMS, ("manifest.json", "program.py")
            )
        ):
            return {name: {"state": "pending_freeze"} for name in selected}
        with ThreadPoolExecutor(max_workers=config.get("block_workers", 1)) as executor:
            return dict(zip(selected, executor.map(execute_block, selected), strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="phase", required=True)
    registration = subcommands.add_parser("init")
    registration.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    registration.add_argument("--output-root", type=Path, required=True)
    for phase in ("advance", "freeze", "confirm"):
        command = subcommands.add_parser(phase)
        command.add_argument("--output-root", type=Path, required=True)
        command.add_argument("--block", action="append")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.phase == "init":
        result = init(root, args.config)
    else:
        result = execute(root, args.phase, args.block)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
