"""Register, dispatch, verify and settle the 8 + 8 + 24 directional retainer panel."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from cap_harness.artifacts import atomic_json
from geoevo import experiments, frozen_run, open_budget
from geoevo import retainer_qualification_report as gates
from geoevo.alignment_study import _program, _verify_recovery, freeze_json
from geoevo.comparison_evidence import endpoint
from geoevo.frozen_request import _reconcile
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import CONDITIONS, WORKER_MODULE
from geoevo.retainer_directional_policy import (
    CANDIDATES,
    LIFTED_CONTACT,
    PROGRAMS,
    PUBLIC_FEEDBACK,
    SCORING_VERSION,
    TRACKED_CONTACT,
    VERSION,
    source_for,
)
from geoevo.retainer_directional_score import score
from geoevo.retainer_directional_study import (
    DEFAULT_CONFIG,
    FIXTURE_WORKER,
    LIMITS,
    REPO,
    SLOTS,
    _runtime,
    _schedule,
    registration_design,
)
from geoevo.retainer_directional_study import (
    MODULES as DIRECTIONAL_MODULES,
)
from geoevo.retainer_effects import EFFECT_METRICS

KIND = "geoevo-retainer-qualification-staged-v1"
MODULES = (*DIRECTIONAL_MODULES, "geoevo.retainer_qualification", "geoevo.retainer_qualification_report",
           "geoevo.retainer_effects", "geoevo.alignment_learning", "geoevo.open_budget")
DEVELOPMENT, SOURCE, TARGET = SLOTS
DEVELOPMENT_SLOTS = {DEVELOPMENT: SLOTS[DEVELOPMENT]}
DEVELOPMENT_LIMITS = {**LIMITS, "physical_launches": 8, "control_steps": 8800, "worker_seconds": 1680}
PHYSICAL_ENVIRONMENT = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
DEFAULT_GATES = {
    "max_readout_error": {"opening_m": .004, "clearance_m": .012},
    "effect_resolution": {"opening_m": .004, "clearance_m": .005},
    "discriminating_effects": {"returning": "opening_m"},
    "attributable_c_failures": [
        "opening_lost_before_lift", "stable_delivery_incomplete", "process_violation",
    ],
}


def _settings(settings):
    if set(settings) != set(DEFAULT_GATES):
        raise ValueError("Register the readout, effect, contrast and attributable C failure criteria")
    for field in ("max_readout_error", "effect_resolution"):
        by_metric = settings[field]
        if set(by_metric) != set(EFFECT_METRICS) or any(
            type(value) not in (float, int) or not math.isfinite(value) or value <= 0
            for value in by_metric.values()
        ):
            raise ValueError(f"Invalid registered effect thresholds: {field}")
    contrasts = settings["discriminating_effects"]
    if not contrasts or set(contrasts) - set(CONDITIONS) or set(contrasts.values()) - set(EFFECT_METRICS):
        raise ValueError("Register the tested condition and its task-relevant effect before execution")
    if not settings["attributable_c_failures"] or (
        set(settings["attributable_c_failures"]) - set(DEFAULT_GATES["attributable_c_failures"])
    ):
        raise ValueError("Register physically attributable C failure reasons")
    return settings


def _assignments(config):
    assignments = _schedule({**config, "evidence_class": "registration_draft"})
    if config["evidence_class"] == "synthetic":
        for row in assignments:
            row["sampling"] = {"qualification_rehearsal": True}
    elif config.get("retainer_side_view") is True:
        for row in assignments:
            row["sampling"] = {"retainer_side_view": True}
    return assignments


def _partitions(development_only):
    return (DEVELOPMENT_SLOTS, DEVELOPMENT_LIMITS) if development_only else (SLOTS, LIMITS)


def _backend_environment(config):
    if "renderer_threads" not in config:
        return PHYSICAL_ENVIRONMENT
    threads = config["renderer_threads"]
    if type(threads) is not int or not 1 <= threads <= 4:
        raise ValueError("Register one to four software renderer threads per worker")
    return {**PHYSICAL_ENVIRONMENT, "LP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}


def _source(program, config):
    return source_for(program, c_profile=config.get("c_profile"), control_profile=config.get("control_profile"))


def prepare(path: Path, root: Path, *, fixture=False, registration_id=None) -> dict:
    design = read(path)
    partitions, limits = _partitions(design.get("development_only"))
    config, balance, excluded = registration_design(path, partitions=partitions, limits=limits)
    independent = registration_id is not None and registration_id != config["id"]
    if registration_id is not None and (not independent or not registration_id.strip()):
        raise ValueError("Use an independent registration identity distinct from the draft")
    if independent and not fixture and "stage_criteria" not in config:
        raise ValueError("The independent physical registration requires explicit stage criteria")
    if config.get("c_profile") and (not independent or fixture or config["c_profile"] != PUBLIC_FEEDBACK):
        raise ValueError("Register the public feedback control in an independent physical panel")
    if "retainer_side_view" in config and (not independent or fixture or config["retainer_side_view"] is not True):
        raise ValueError("Bind the additional public camera to an independent native panel")
    if config.get("development_only") and (
        not independent or fixture or not config.get("control_profile")
        or not isinstance(config.get("technical_hypothesis"), str) or not config["technical_hypothesis"].strip()
        or not config.get("physical_review")
    ):
        raise ValueError("An independent development panel needs a registered controller, hypothesis and stop criteria")
    if type(config.get("workers", 1)) is not int or not 1 <= config.get("workers", 1) <= 4:
        raise ValueError("Register one to four independent native workers")
    settings = _settings(config.get("stage_criteria", DEFAULT_GATES))
    config = {
        **config, "kind": KIND, "id": registration_id or config["id"], "independent_registration": independent,
        "evidence_class": "synthetic" if fixture else "native",
        "worker": FIXTURE_WORKER if fixture else WORKER_MODULE,
        "task_version": VERSION, "scoring_version": SCORING_VERSION, "modules": list(MODULES),
        "stage_criteria": settings, "partition_slots": partitions, "formal_excluded_seeds": excluded,
        "project_remaining_at_start": balance, "backend_environment": _backend_environment(config),
    }
    schedule = _assignments(config)
    with _stage_lock(root):
        freeze_json(root / "registration.json", config)
        freeze_json(root / "schedule.json", schedule)
        freeze_json(root / "runtime.json", _runtime())
        for name in MODULES:
            module = import_module(name)
            write_frozen(root / "frozen-source" / f"{name}.py", Path(module.__file__).read_bytes())
        for program in PROGRAMS:
            _program(_source(program, config), root / "programs" / f"{program}.py")
        for stage in partitions:
            freeze_json(root / stage / "schedule.json", [row for row in schedule if row["partition"] == stage])
        if fixture:
            _freeze_budget(root, config)
    return {"id": config["id"], "registered": len(schedule), "partition_slots": partitions,
            "evidence_class": config["evidence_class"], "physical_authority": 0,
            "independent_registration": independent, "registration": str(root / "registration.json")}


def _load(root):
    config = read(root / "registration.json")
    partitions, limits = _partitions(config.get("development_only"))
    if (
        config["kind"] != KIND or config["evidence_class"] not in ("synthetic", "native")
        or config["worker"] != (FIXTURE_WORKER if config["evidence_class"] == "synthetic" else WORKER_MODULE)
        or config["task_version"] != VERSION or config["scoring_version"] != SCORING_VERSION
        or tuple(config["modules"]) != MODULES or config["partition_slots"] != partitions
        or config["proposed_limits"] != limits or config["backend_environment"] != _backend_environment(config)
        or read(root / "runtime.json") != _runtime()
    ):
        raise ValueError("Use a compatible independent staged registration and its frozen runtime")
    _settings(config["stage_criteria"])
    schedule = _assignments(config)
    if read(root / "schedule.json") != schedule:
        raise ValueError("Original registered denominator differs from the schedule")
    for stage in partitions:
        if read(root / stage / "schedule.json") != [row for row in schedule if row["partition"] == stage]:
            raise ValueError(f"Registered stage schedule differs: {stage}")
    for program in PROGRAMS:
        source = _source(program, config)
        if (root / "programs" / f"{program}.py").read_text(encoding="utf-8") != source:
            raise ValueError(f"Directional compiled program differs: {program}")
    return config, schedule


def _budget_binding(config):
    fixture = config["evidence_class"] == "synthetic"
    partitions, limits = config["partition_slots"], config["proposed_limits"]
    return {
        "id": config["id"], "evidence_class": config["evidence_class"], "physical_allocation": partitions,
        "limits": limits if not fixture else dict.fromkeys(limits, 0),
        "formal_excluded_seeds": config["formal_excluded_seeds"],
        "project_remaining_at_start": config["project_remaining_at_start"],
        **({"fixture_launches": sum(partitions.values())} if fixture else {}),
    }


def _freeze_budget(root, config):
    freeze_json(root / open_budget.CONFIG, _budget_binding(config))


def _approval_binding(root, config):
    root = root.resolve()
    terms = {
        "kind": "geoevo-retainer-qualification-approval-v1",
        "registration": str(root / "registration.json"), "registration_id": config["id"],
        "task_version": VERSION, "scoring_version": SCORING_VERSION, "limits": config["proposed_limits"],
        "stage_slots": config["partition_slots"], "layouts": config["layouts"], "stage_criteria": config["stage_criteria"],
        "runtime": read(root / "runtime.json"),
    }
    if "physical_review" in config:
        terms.update({
            "slot_limits": config["slot_limits"], "worker": config["worker"], "c_profile": config.get("c_profile"),
            "parent_settlement": config["parent_settlement"], "parent_balance": config["project_remaining_at_start"],
            "historical_layout_exclusions": config["historical_layout_exclusions"],
            "physical_review": config["physical_review"],
        })
    for field in ("development_only", "technical_hypothesis", "control_profile", "development_parent", "workers",
                  "retainer_side_view"):
        if field in config:
            terms[field] = config[field]
    if "renderer_threads" in config:
        terms["backend_environment"] = config["backend_environment"]
    return terms


def _verify_approval(root, config, approval):
    if (
        config["evidence_class"] != "native" or not config["independent_registration"]
        or any(approval.get(key) != value for key, value in _approval_binding(root, config).items())
        or any(not isinstance(approval.get(key), str) or not approval[key].strip()
               for key in ("approved_by", "approval_ref"))
    ):
        raise ValueError("Physical dispatch requires an independent registration with matching approval")
    parent = read(REPO / config["parent_settlement"])
    if open_budget.closed_project_balance(parent) != config["project_remaining_at_start"]:
        raise ValueError("The approved parent balance must match a closed project settlement")
    if config.get("control_profile") and not config.get("development_only"):
        _verify_development_parent(config)


def _verify_development_parent(config):
    if "development_parent" not in config:
        raise ValueError("New control qualification requires a passed independent development panel")
    parent = (REPO / config["development_parent"]).resolve()
    registration = read(parent / "registration.json")
    closed = read(parent / "budget.json")
    open_budget.closed_project_balance(closed)
    if (
        closed.get("decisions", {}).get(DEVELOPMENT) != "passed" or not registration.get("development_only")
        or closed.get("evidence_class") != "native" or closed.get("registration_id") != registration.get("id")
        or any(registration.get(field) != config.get(field)
               for field in ("control_profile", "c_profile", "stage_criteria", "task_version", "scoring_version",
                             "retainer_side_view"))
        or set(registration["layouts"][DEVELOPMENT]).intersection(seed for group in config["layouts"].values() for seed in group)
    ):
        raise ValueError("New control qualification requires a passed and isolated development panel with the same versions")
    witness = read_frozen(parent, ["report", DEVELOPMENT])
    if (
        witness.get("decision", {}).get("status") != "passed"
        or witness["states"] != {"compliant": DEVELOPMENT_SLOTS[DEVELOPMENT]}
        or any((parent / "programs" / f"{role}.py").read_text(encoding="utf-8") != _source(role, config)
               for role in PROGRAMS)
    ):
        raise ValueError("The development admission must reproduce the native decision and frozen control")


def authorize(root: Path, approval_path: Path) -> dict:
    with _stage_lock(root):
        config, _ = _load(root)
        open_budget.require_open(root)
        approval = read(approval_path)
        _verify_approval(root, config, approval)
        freeze_json(root / "authorization.json", approval)
        _freeze_budget(root, config)
        return {"registration_id": config["id"], "authority": config["proposed_limits"]["physical_launches"],
                "approval_ref": approval["approval_ref"]}


def _require_dispatch(root, config, fixture):
    if fixture:
        if config["evidence_class"] != "synthetic":
            raise ValueError("Fixture dispatch requires a synthetic registration")
    else:
        path = root / "authorization.json"
        if not path.is_file():
            raise ValueError("Physical dispatch requires an independent registration with matching approval")
        _verify_approval(root, config, read(path))
    if read(root / open_budget.CONFIG) != _budget_binding(config):
        raise ValueError("Dispatch budget is not bound to the authorized registration")
    open_budget.require_open(root)


def _program_path(root, row):
    return root / "programs" / f"{row['u']}.py"


def _case(root, row):
    return root / row["partition"] / row["slot"]


def _native(case, assignment):
    runs = list(case.glob(f"{assignment['seed']:04d}/run-*"))
    if len(runs) > 1:
        raise ValueError(f"Multiple native identities for the registered attempt: {case}")
    return runs[0] if runs else None


def _records(root, config, assignments, *, scorer=score):
    dispatch = open_budget._entries(root)
    rows = []
    for assignment in assignments:
        case = _case(root, assignment)
        binding = dispatch.get(case.relative_to(root).as_posix(), {})
        receipt = case / "receipt.json"
        original = _native(case, assignment)
        registered = binding.get("state") == "admitted" and binding.get("allocation") == assignment["partition"]
        record = {"assignment": assignment, "receipt": str(receipt), "verified": False, "state": "not_started"}
        if receipt.is_file() and registered:
            try:
                attempt = read(receipt)
                if (attempt["worker_module"] != config["worker"]
                        or attempt["run_id"] != (original.name if original else None)):
                    raise ValueError("Receipt differs from the registered worker or original native identity")
                record.update(endpoint(receipt, assignment=assignment, program=_program_path(root, assignment),
                                       score=scorer, evidence_class=config["evidence_class"]))
                if original is None:
                    record["state"] = "unresolved"
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                record.update(state="unresolved", evidence_error=str(exc))
        elif case.exists():
            record.update(state="awaiting_native_receipt" if registered else "unregistered_attempt")
        elif registered:
            record["state"] = "reserved_without_proof"
        if original is not None and not record["verified"]:
            costs = open_budget.partial_cost(original)
            record.update(run_id=original.name, run=str(original),
                          steps=costs.get("steps_executed"), simulator_s=costs.get("simulator_duration_s"))
        rows.append(record)
    return rows


def _stage_report(root, config, schedule, stage):
    rows = _records(root, config, [row for row in schedule if row["partition"] == stage])
    report = gates.stage_report(stage, rows, PROGRAMS if stage == TARGET else tuple(CANDIDATES))
    report.update(evidence_class=config["evidence_class"], registration_id=config["id"],
                  task_version=VERSION, scoring_version=SCORING_VERSION)
    return report


def _review_decision(root, config, stage, result):
    criteria = config["stage_criteria"]
    if stage == DEVELOPMENT:
        gate = gates.development_gate(result, criteria)
        if config.get("control_profile") in (TRACKED_CONTACT, LIFTED_CONTACT) and gate["status"] == "passed":
            gate["calibration_max_abs_error"] = gate["readout_error"]
            gate["readout_error"] = criteria["max_readout_error"]
        if config.get("control_profile") and gate["status"] != "pending":
            contrast = gates.source_gate(result, gate, criteria) if all(
                error is not None for error in gate["readout_error"].values()
            ) else None
            gate["physical_contrast"] = contrast
            gate["status"] = "passed" if gate["status"] == "passed" and contrast and contrast["status"] == "passed" else "failed"
        return gate
    if stage == SOURCE:
        development = root / DEVELOPMENT / "decision.json"
        if development.is_file():
            return gates.source_gate(result, read(development), criteria)
        return {"status": "pending"}
    return gates.target_gate(result, criteria)


def _read_decision(root, config, stage, result):
    path = root / stage / "decision.json"
    if not path.is_file():
        return None
    recorded = read(path)
    rebuilt = _review_decision(root, config, stage, result)
    if rebuilt["status"] == "pending":
        return {"status": "pending", "recorded_status": recorded["status"],
                "reason": "Original stage evidence needs reconciliation"}
    if recorded != json.loads(json.dumps(rebuilt)):
        raise ValueError(f"Frozen stage decision differs from the original evidence: {stage}")
    return recorded


def report(root: Path, stage: str | None = None) -> dict:
    # Evidence paths are part of the frozen decision. Use the same archive
    # identity as the CLI before constructing and comparing those references.
    root = root.resolve()
    config, schedule = _load(root)
    if stage is not None:
        result = _stage_report(root, config, schedule, stage)
        if (decision := _read_decision(root, config, stage, result)) is not None:
            result["decision"] = decision
        return result
    reports = {stage: _stage_report(root, config, schedule, stage) for stage in config["partition_slots"]}
    costs = {}
    for result in reports.values():
        for run, record in result["pairing"]["cost_by_native_run"].items():
            if costs.setdefault(run, record) != record:
                raise ValueError(f"Original run crosses independently registered stages: {run}")
    decisions = {}
    for name, result in reports.items():
        if (decision := _read_decision(root, config, name, result)) is not None:
            decisions[name] = decision
    authorized = (root / "authorization.json").is_file()
    if authorized:
        _verify_approval(root, config, read(root / "authorization.json"))
    closed = (root / "budget.json").is_file() and read(root / "budget.json")["status"] == "closed"
    return {
        "stages": reports, "decisions": decisions, "registered": len(schedule), "native_runs": len(costs),
        "not_started": sum(row["states"].get("not_started", 0) for row in reports.values()),
        "unresolved": sum(row["states"].get("unresolved", 0) for row in reports.values()),
        "cost_by_native_run": costs, "evidence_class": config["evidence_class"], "registration_id": config["id"],
        "registration_status": ("synthetic" if config["evidence_class"] == "synthetic"
                                else "authorized" if authorized
                                else "awaiting_approval" if config["independent_registration"] else "draft"),
        "physical_authority": config["proposed_limits"]["physical_launches"] if authorized else 0,
        "ready_stage": _ready_stage(decisions, config["partition_slots"]) if (authorized or config["evidence_class"] == "synthetic")
        and not closed else None,
        "real_usage": {
            "physical_launches": len(costs) if authorized else 0,
            "control_steps": sum(row["steps"] or 0 for row in costs.values()) if authorized else 0,
            "worker_seconds": sum(row["wall_s"] or 0 for row in costs.values()) if authorized else 0,
            "experiment_actor_entries": 0, "probes": 0, "real_robot_runs": 0,
            "facility_recovery": 0, "new_paid_services": 0,
        },
        "fixture_cost": {key: sum(row[key] or 0 for row in costs.values())
                         for key in ("steps", "tool_calls", "simulator_s", "wall_s")}
        if config["evidence_class"] == "synthetic" else None,
    }


def _ready_stage(decisions, partitions=SLOTS):
    for stage in partitions:
        if stage not in decisions:
            return stage
        if decisions[stage]["status"] != "passed":
            return None
    return None


def _require_stage(root, config, schedule, stage):
    for prior in config["partition_slots"]:
        if prior == stage:
            return
        result = _stage_report(root, config, schedule, prior)
        decision = _read_decision(root, config, prior, result)
        if decision is None or decision["status"] != "passed":
            raise ValueError(f"{stage} is not ready until {prior} has a passed frozen decision")
    raise ValueError(f"Unknown registered stage: {stage}")


def _reconcile_originals(root, config, assignments):
    dispatch = open_budget._entries(root)
    for assignment in assignments:
        case = _case(root, assignment)
        binding = dispatch.get(case.relative_to(root).as_posix(), {})
        if binding.get("state") != "admitted" or binding["allocation"] != assignment["partition"]:
            continue
        if not case.exists():
            if open_budget._start_time(binding["pid"]) != binding["pid_start"]:
                open_budget.release_unsubmitted(root, case)
            continue
        receipt = case / "receipt.json"
        if _live_worker(case) or (receipt.is_file() and read(receipt)["status"] in ("completed", "wall_timeout")):
            continue
        native = _native(case, assignment)
        if native is not None:
            request = experiments.ExperimentRequest.from_dict(assignment)
            _reconcile(case, native, request, config["worker"], _verify_recovery)


def _freeze_gate(root, stage, decision):
    if decision["status"] != "pending":
        freeze_json(root / stage / "decision.json", decision)
    return decision


def freeze_development(root: Path) -> dict:
    root = root.resolve()
    with _stage_lock(root):
        config, schedule = _load(root)
        open_budget.require_open(root)
        original = _stage_report(root, config, schedule, DEVELOPMENT)
        decision = _review_decision(root, config, DEVELOPMENT, original)
        if decision["status"] == "pending":
            raise ValueError("Development settlement needs all original terminal receipts")
        return _freeze_gate(root, DEVELOPMENT, decision)


def dispatch(root: Path, stage: str, *, fixture=False) -> dict:
    root = root.resolve()
    with _stage_lock(root):
        config, schedule = _load(root)
        _require_dispatch(root, config, fixture)
        _require_stage(root, config, schedule, stage)
        assignments = [row for row in schedule if row["partition"] == stage]
        _reconcile_originals(root, config, assignments)
        previous = _stage_report(root, config, schedule, stage)
        if previous["states"].get("unresolved"):
            raise ValueError("Reconcile the original admitted attempts before starting additional slots")
        pending = [row["assignment"] for row in previous["rows"] if row["state"] == "not_started"]
        open_budget.check_seeds(root, (row["seed"] for row in pending))
        open_budget.admit(root, stage, [_case(root, row) for row in pending])
        jobs = [(experiments.ExperimentRequest.from_dict(row),
                 _program_path(root, row).read_text(encoding="utf-8")) for row in pending]
        if jobs:
            if not fixture:
                os.environ.pop("EGL_PLATFORM", None)
                os.environ.update(config["backend_environment"])
            experiments.collect_pairs(jobs, root / stage, workers=2 if fixture else config.get("workers", 1),
                                      worker_module=config["worker"])
        result = _stage_report(root, config, schedule, stage)
        if stage != DEVELOPMENT:
            result["decision"] = _freeze_gate(root, stage, _review_decision(root, config, stage, result))
        atomic_json(root / stage / "report.json", result)
        return result


def settle(root: Path, *, close=False, reason=None) -> dict:
    with _stage_lock(root):
        budget_path = root / "budget.json"
        if budget_path.is_file():
            return read(budget_path)
        summary = report(root)
        if close and summary["unresolved"]:
            raise ValueError("Resolve original attempts before closing the registration")
        if close and summary["not_started"] and not (reason or any(
            decision["status"] == "failed" for decision in summary["decisions"].values()
        )):
            raise ValueError("Record the stage outcome or reason for closing with unstarted slots")
        config = read(root / "registration.json")
        if close and not reason and len(summary["decisions"]) < len(config["partition_slots"]) and not any(
            decision["status"] == "failed" for decision in summary["decisions"].values()
        ):
            raise ValueError("Record the frozen stage decisions before closing the registration")
        result = {key: summary[key] for key in (
            "registration_id", "evidence_class", "registered", "native_runs", "not_started", "unresolved",
            "real_usage", "fixture_cost",
        )}
        parent = config["project_remaining_at_start"]
        if config.get("control_profile"):
            usage = result["real_usage"]
            if any(usage[key] > limit for key, limit in config["proposed_limits"].items()):
                raise ValueError("Observed directional usage exceeds the registration")
            result["inflight"] = open_budget.inspect(root)["states"].get("launched_no_terminal", 0)
            result["released_physical_allocation"] = (
                summary["physical_authority"] - usage["physical_launches"] if close else 0
            )
        result.update(status="closed" if close else "active", close_reason=reason,
                      decisions={stage: value["status"] for stage, value in summary["decisions"].items()},
                      project_remaining={**parent, "physical_launches": (
                          parent["physical_launches"] - result["real_usage"]["physical_launches"])},
                      unspent_physical_allocation=(
                          summary["physical_authority"] - result["real_usage"]["physical_launches"]),
                      outstanding_reservation=0 if close else (
                          summary["physical_authority"] - result["real_usage"]["physical_launches"]))
        if close:
            freeze_json(budget_path, result)
        return result


def read_frozen(root: Path, arguments: list[str]) -> dict:
    """Restore the registered worker and host decisions in an independent process."""
    try:
        config = read(root / "registration.json")
        if config["kind"] != KIND or tuple(config["modules"]) != MODULES:
            raise ValueError("Use the independently registered staged archive")
    except KeyError as exc:
        raise ValueError("Use the independently registered staged archive") from exc
    with frozen_run.snapshot_sources(REPO, root / "frozen-source", MODULES) as snapshot:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(snapshot), str(REPO / "src"))),
                   PYTHONDONTWRITEBYTECODE="1", GEOEVO_DIRECTIONAL_REPOSITORY=str(REPO))
        command = [sys.executable, "-m", "geoevo.retainer_qualification",
                   "--archive", str(root), "--snapshot", *arguments]
        process = subprocess.run(command, env=env, text=True, capture_output=True, check=False)
    if process.returncode:
        raise ValueError(process.stderr.strip().splitlines()[-1])
    return json.loads(process.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--snapshot", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    setup.add_argument("--fixture", action="store_true")
    setup.add_argument("--registration-id")
    approve = commands.add_parser("authorize")
    approve.add_argument("approval", type=Path)
    commands.add_parser("approval-template")
    for name in ("run", "run-fixture"):
        commands.add_parser(name).add_argument("stage", choices=SLOTS)
    commands.add_parser("freeze-development")
    commands.add_parser("report").add_argument("stage", nargs="?", choices=SLOTS)
    account = commands.add_parser("settle")
    account.add_argument("--close", action="store_true")
    account.add_argument("--reason")
    args = parser.parse_args()
    root = args.archive.resolve()
    if args.action == "prepare":
        result = prepare(args.config, root, fixture=args.fixture, registration_id=args.registration_id)
    elif not args.snapshot:
        result = read_frozen(root, sys.argv[sys.argv.index(args.action):])
    elif args.action == "authorize":
        result = authorize(root, args.approval)
    elif args.action == "approval-template":
        config, _ = _load(root)
        if not config["independent_registration"] or config["evidence_class"] != "native":
            raise ValueError("Prepare an independent physical registration before seeking approval")
        result = {**_approval_binding(root, config), "approved_by": "", "approval_ref": ""}
    elif args.action in ("run", "run-fixture"):
        result = dispatch(root, args.stage, fixture=args.action == "run-fixture")
    elif args.action == "freeze-development":
        result = freeze_development(root)
    elif args.action == "settle":
        result = settle(root, close=args.close, reason=args.reason)
    else:
        result = report(root, args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
