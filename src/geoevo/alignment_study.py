"""Prepare, execute, freeze and report registered contact-alignment studies."""

from __future__ import annotations

import argparse
import ast
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

from cap_harness.artifacts import atomic_json
from cap_harness.runtime import _ProgramValidator
from geoevo import alignment_schedule as schedule
from geoevo import open_budget
from geoevo.comparison_evidence import endpoint
from geoevo.evaluation import _runtime
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.frozen_request import _reconcile
from geoevo.frozen_run import snapshot_sources
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock

REPO = Path(__file__).resolve().parents[2]
KIND = "geoevo-alignment-study-v1"
WORKER = "geoevo.alignment_task"
SCORER = "geoevo.alignment_score"
MODULES = (
    "geoevo.alignment_study", "geoevo.alignment_schedule", "geoevo.alignment_report",
    "geoevo.alignment_task", "geoevo.alignment_policy", "geoevo.alignment_observations",
    "geoevo.alignment_score", "geoevo.alignment_learning", "geoevo.experiments",
    "geoevo.robosuite_bridge", "geoevo.comparison_evidence", "geoevo.open_budget", "geoevo.m3_task_policy",
    "geoevo.workorder", "geoevo.workorder_events",
)
SCOPED_ZERO = ("probes", "facility_recovery", "real_robot_runs", "new_paid_services")
PHYSICAL_MODULES = (WORKER, SCORER, "geoevo.alignment_policy", "geoevo.alignment_observations",
                    "geoevo.experiments", "geoevo.robosuite_bridge")


def freeze_json(path: Path, value) -> None:
    write_frozen(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _path(root: Path, value: str) -> Path:
    return (root / value).resolve()


def _budget_state(config: dict, launches: int, reservations: int, unresolved: int, status: str) -> dict:
    initial = config["project_remaining_at_start"]
    current = {**initial, "physical_launches": initial["physical_launches"] - launches}
    return {
        "id": config["id"], "status": status, "parent_budget": config["parent_budget"],
        "evidence_class": config["evidence_class"], "limits": {**config["limits"], **dict.fromkeys(SCOPED_ZERO, 0)},
        "new_usage": {**dict.fromkeys(config["limits"] | dict.fromkeys(SCOPED_ZERO), 0),
                      "physical_launches": launches},
        "project_remaining_at_start": initial, "project_remaining": current,
        "project_remaining_uncommitted": {**current, "physical_launches": current["physical_launches"] - reservations},
        "inflight_attempts": unresolved, "unresolved_attempts": unresolved,
        "facility_recovery_pending": 0,
    }


def _program(source: str, path: Path) -> None:
    tree = ast.parse(source, filename=str(path))
    _ProgramValidator().visit(tree)
    compile(tree, str(path), "exec")
    write_frozen(path, source.encode())


def prepare(config_path: Path, root: Path, *, fixture: bool = False) -> dict:
    """Freeze code, backend, plans, and the inherited resource allocation."""
    from geoevo import alignment_observations, alignment_policy, alignment_score, alignment_task

    config = read(config_path)
    seeds = schedule.layout_rows(config)
    parent = read(_path(REPO, config["parent_budget"]))
    initial = parent["project_remaining_uncommitted"]
    allocations = schedule.allocations(config)
    expected_limits = {"physical_launches": sum(allocations.values()), "experiment_actor_entries": 0,
                       "input": 0, "output": 0}
    if (config["kind"] != KIND or config["limits"] != expected_limits
            or config["slot_limits"] != {"max_steps": 800, "timeout_s": 180}
            or not 1 <= config["workers"] <= 18
            or parent["status"] != "closed" or parent["unresolved_attempts"] or parent["inflight_attempts"]
            or parent["facility_recovery_pending"] or initial["physical_launches"] < expected_limits["physical_launches"]):
        raise ValueError("Registration conflicts with its predecessor, zero-use categories or slot limits")
    excluded = read(_path(REPO, config["exclusion_registration"]))["formal_excluded_seeds"]
    p0 = None
    p0_prior = None
    if config["phase"] == "p1":
        p0_root = _path(REPO, config["p0_archive"])
        decision = read(p0_root / "p0-decision.json")
        if (decision["qualified"] is not True or decision["evidence_class"] != ("synthetic" if fixture else "native")
                or _path(REPO, config["parent_budget"]) != p0_root / "budget.json"):
            raise ValueError("P1 requires an independently qualified, settled P0 archive")
        original = read(p0_root / "registration.json")
        if (original["version"], original["scoring"]) != (alignment_task.VERSION, alignment_score.SCORING_VERSION):
            raise ValueError("P1 physical and scoring versions must be qualified by its P0")
        for name in PHYSICAL_MODULES:
            if Path(import_module(name).__file__).read_bytes() != (
                p0_root / "frozen-source" / f"{name}.py"
            ).read_bytes():
                raise ValueError(f"Physical dependency differs from qualified P0: {name}")
        for action in (*schedule.ACTIONS, schedule.CONTROL):
            if alignment_policy.source_for(action).encode() != (p0_root / "programs" / f"{action}.py").read_bytes():
                raise ValueError(f"Public compiled controller differs from qualified P0: {action}")
        p0 = {key: decision[key] for key in ("qualified", "gates", "all_layouts")}
        p0_prior = read(p0_root / "p0-development" / "freeze.json")["eligible_prior"]
        excluded = sorted(set(excluded) | set(original["layouts_excluded"]) | set(p0["all_layouts"]))
    prior = config.get("predecessor")
    if prior:
        prior_root = _path(REPO, prior)
        original = read(prior_root / "registration.json")
        if prior_root / "budget.json" != _path(REPO, config["parent_budget"]):
            raise ValueError("A revised version must inherit its immediate predecessor's closed accounting")
        excluded = sorted(set(excluded) | set(original["layouts_excluded"]) | set(original["all_layouts"]))
    if set(excluded).intersection(seeds):
        raise ValueError("Proposed layouts intersect a sealed or already used panel")
    if (tuple(alignment_policy.ACTIONS) != schedule.ACTIONS
            or alignment_task.SCORING_VERSION != alignment_score.SCORING_VERSION
            or tuple(alignment_task.GOALS) != (schedule.SOURCE, *schedule.TARGETS)):
        raise ValueError("The registered actions, public work orders or host scoring differ from the worker")
    config = {
        **config, "evidence_class": "synthetic" if fixture else "native", "modules": list(MODULES),
        "version": alignment_task.VERSION, "scoring": alignment_score.SCORING_VERSION,
        "workorders": alignment_observations.WORKORDERS,
        "readout": {
            "position_margin_m": alignment_observations.POSITION_READOUT_MARGIN_M,
            "yaw_margin_rad": alignment_observations.YAW_READOUT_MARGIN_RAD,
            "position_difference_m": alignment_observations.POSITION_EFFECT_FLOOR_M,
            "yaw_difference_rad": alignment_observations.YAW_EFFECT_FLOOR_RAD,
        },
        "all_layouts": seeds, "layouts_excluded": excluded, "project_remaining_at_start": initial,
        "physical_allocation": allocations, "p0_decision": p0, "worker": WORKER,
        "zero_usage": list(SCOPED_ZERO),
    }
    with _stage_lock(root):
        for name in MODULES:
            path = Path(import_module(name).__file__)
            write_frozen(root / "frozen-source" / f"{name}.py", path.read_bytes())
        for action in (*schedule.ACTIONS, schedule.CONTROL):
            _program(alignment_policy.source_for(action), root / "programs" / f"{action}.py")
        freeze_json(root / "runtime.json", _runtime())
        freeze_json(root / open_budget.CONFIG, {**config, "formal_excluded_seeds": excluded})
        freeze_json(root / "registration.json", config)
        if config["phase"] == "p0":
            for stage in allocations:
                _freeze_schedule(root / stage, schedule.p0_requests(config, stage), allocations[stage])
        elif p0:
            freeze_json(root / "p0-development-prior.json", p0_prior)
            for block in config["layouts"]:
                for stage in ("initialize", "selection", "confirmation", "target"):
                    _freeze_schedule(root / f"{block}-{stage}", schedule.p1_requests(config, block, stage),
                                     allocations[f"{block}-{stage}"])
        if not (root / "budget.json").is_file():
            held = 0 if fixture else sum(allocations.values())
            atomic_json(root / "budget.json", _budget_state(config, 0, held, 0, "active"))
    return {"id": config["id"], "registered": allocations, "evidence_class": config["evidence_class"],
            "registration": str(root / "registration.json")}


def _freeze_schedule(directory: Path, requests: list[ExperimentRequest], limit: int) -> None:
    freeze_json(directory / "schedule.json", schedule.schedule_rows(requests, limit))


def _registered(root: Path, identity: str) -> tuple[dict, str | None, str, Path]:
    config = read(root / "registration.json")
    for block, stage, name in schedule.physical_stages(config):
        if name == identity and identity in config["physical_allocation"]:
            return config, block, stage, root / identity
    raise ValueError(f"Stage is outside the registered study: {identity}")


def _program_path(root: Path, request: ExperimentRequest) -> Path:
    if request.u != "frozen":
        return root / "programs" / f"{request.u}.py"
    arm, block = (request.sampling[key] for key in ("arm", "block"))
    if arm == "DEC-ENT":
        arm = f"{arm}-{request.condition}"
    return root / "frozen" / block / arm / "program.py"


def records(root: Path, identity: str) -> list[dict]:
    """Left join original native terminals to the scheduled denominator."""
    config, _, _, directory = _registered(root, identity)
    path = directory / "schedule.json"
    if not path.exists():
        return []
    scorer = import_module(SCORER).score
    rows = []
    dispatch = open_budget._entries(root)
    for assignment in read(path):
        program = _program_path(root, ExperimentRequest(**assignment))
        receipt = directory / assignment["slot"] / "receipt.json"
        case = receipt.parent
        binding = dispatch.get(case.relative_to(root).as_posix())
        if not receipt.is_file():
            state = "not_started"
            if case.exists():
                state = "awaiting_native_receipt"
            elif binding and binding["state"] == "admitted":
                state = "reserved_without_proof"
            rows.append({"assignment": assignment, "verified": False, "state": state,
                         "receipt": str(receipt)})
            continue
        try:
            if config["evidence_class"] == "native" and (not binding or binding["state"] != "admitted"):
                raise ValueError(f"Native terminal has no matching physical reservation: {receipt}")
            record = endpoint(receipt, assignment=assignment, program=program, score=scorer,
                              evidence_class=config["evidence_class"])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            record = {"verified": False, "state": "unresolved", "evidence_error": str(exc),
                      "receipt": str(receipt)}
        rows.append({**record, "assignment": assignment})
    return rows


def _verify_recovery(path: Path, candidate: dict) -> dict:
    from geoevo.m3_report import verified_rollout

    if not verified_rollout(path, candidate):
        raise ValueError(f"Cannot bind recovered native outcome to the original request: {path}")
    return candidate


def _run_stage(root: Path, identity: str) -> dict:
    from geoevo import alignment_report

    config, block, stage, directory = _registered(root, identity)
    if config["evidence_class"] != "native":
        raise ValueError("Synthetic registrations have zero physical launch authority")
    with _stage_lock(directory):
        alignment_report.stage_ready(root, config, block, stage)
        open_budget.require_open(root)
        if config["phase"] == "p1":
            selection_path = directory / "selection.json"
            selected = (read(selection_path) if selection_path.is_file()
                        else alignment_report.p1_selected(root, config, block, stage))
            if selected is not None:
                freeze_json(selection_path, selected)
                _freeze_schedule(directory, schedule.p1_requests(config, block, stage, selected),
                                 config["physical_allocation"][identity])
        assignments = [ExperimentRequest(**row) for row in read(directory / "schedule.json")]
        open_budget.check_seeds(root, (request.seed for request in assignments))
        pending = []
        dispatch = open_budget._entries(root)
        for request in assignments:
            case = directory / request.slot
            key = case.relative_to(root).as_posix()
            binding = dispatch.get(key)
            receipt = case / "receipt.json"
            source = _program_path(root, request).read_text(encoding="utf-8")
            if case.exists():
                if not binding or binding["state"] != "admitted":
                    raise ValueError(f"Unregistered physical attempt: {case}")
                if _live_worker(case):
                    continue
                runs = list(case.glob(f"{request.seed:04d}/run-*"))
                if len(runs) > 1:
                    raise ValueError(f"Multiple native runs on the same registered attempt: {case}")
                if runs and (not receipt.is_file() or read(receipt)["status"] != "completed"):
                    _reconcile(case, runs[0], request, WORKER, _verify_recovery)
                continue
            if binding and binding["state"] == "admitted":
                open_budget.release_unsubmitted(root, case)
            pending.append((request, source))
        open_budget.admit(root, identity, [directory / request.slot for request, _ in pending])
        if pending:
            os.environ.pop("EGL_PLATFORM", None)
            os.environ.update(config["backend_environment"])
            collect_pairs(pending, directory, config["workers"], worker_module=WORKER)
        result = alignment_report.stage_report(root, identity, records(root, identity))
        atomic_json(directory / "report.json", result)
    return {"stage": identity, **{key: result[key] for key in ("expected", "verified", "states", "cost")}}


def settle(root: Path, *, close: bool = False) -> dict:
    """Account for actual launches and outstanding exposure once per native run."""
    config = read(root / "registration.json")
    with _stage_lock(root):
        previous = read(root / "budget.json")
        if previous["status"] == "closed":
            return previous
        inspected = open_budget.inspect(root)
        launched = inspected["physical_launches"]
        unresolved = inspected["unresolved_attempts"]
        if close and unresolved:
            raise ValueError("Resolve original native attempts before closing their allocation")
        if close and config["evidence_class"] == "native" and not (root / "settlement-decision.json").is_file():
            raise ValueError("Record the verified stage decision before closing remaining reservation")
        reserved = config["limits"]["physical_launches"] - launched if not close else 0
        if config["evidence_class"] == "synthetic":
            reserved = 0
        result = _budget_state(config, launched, reserved, unresolved, "closed" if close else "active")
        result.update(physical_native_resets=inspected["resets_with_receipt"], physical=inspected,
                      sealed=["formal-v6-eight", "formal-M3/M4", "D0"])
        atomic_json(root / "budget.json", result)
        return result


def snapshot_action(root: Path, arguments: list[str]) -> int:
    """Consume registered code in a clean process, shared with frozen-run restore."""
    root = root.resolve()
    config = read(root / "registration.json")
    if config["kind"] != KIND:
        raise ValueError("Expected a registered alignment archive")
    if _runtime() != read(root / "runtime.json"):
        raise ValueError("Installed runtime differs from the registered study")
    with snapshot_sources(REPO, root / "frozen-source", config["modules"]) as scratch:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(scratch), str(REPO / "src"))),
               "PYTHONDONTWRITEBYTECODE": "1", "GEOEVO_ALIGNMENT_REPOSITORY": str(REPO)}
        return subprocess.run([sys.executable, "-P", "-m", __spec__.name, "--archive", str(root),
                               "--restored", *arguments], cwd=REPO, env=env, check=False).returncode


def main() -> int:
    global REPO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--restored", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--config", type=Path, required=True)
    setup.add_argument("--fixture", action="store_true")
    for command in ("run", "freeze", "report"):
        subparser = commands.add_parser(command)
        subparser.add_argument("stage", nargs="?" if command != "run" else None)
        if command == "freeze":
            subparser.add_argument("--stop-evidence", type=Path)
    balance = commands.add_parser("settle")
    balance.add_argument("--close", action="store_true")
    args = parser.parse_args()
    root = args.archive.resolve()
    if args.command == "prepare":
        result = prepare(args.config, root, fixture=args.fixture)
    elif not args.restored:
        remaining = [args.command]
        if getattr(args, "stage", None):
            remaining.append(args.stage)
        if getattr(args, "close", False):
            remaining.append("--close")
        if getattr(args, "stop_evidence", None):
            remaining.extend(("--stop-evidence", str(args.stop_evidence.resolve())))
        return snapshot_action(root, remaining)
    else:
        REPO = Path(os.environ["GEOEVO_ALIGNMENT_REPOSITORY"])
        from geoevo import alignment_report, evaluation

        evaluation._REPO = REPO
        if args.command == "run":
            try:
                result = _run_stage(root, args.stage)
            finally:
                settle(root)
        elif args.command == "freeze":
            result = alignment_report.freeze(root, args.stage, stop_evidence=args.stop_evidence)
        elif args.command == "settle":
            result = settle(root, close=args.close)
        else:
            result = alignment_report.report(root, args.stage)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
