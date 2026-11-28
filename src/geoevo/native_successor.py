"""Register, run and rescore independent native retainer successors."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from geoevo import experiments, frozen_run, open_budget, retainer_qualification
from geoevo.alignment_study import _program, freeze_json
from geoevo.d0_preflight import partition_index
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import (
    CONDITIONS,
    MAX_STEPS,
    TIMEOUT_S,
    WORKER_MODULE,
    public_workorder,
)
from geoevo.retainer_directional_policy import (
    DIRECTIONS,
    LEFT,
    PROGRAMS,
    SCORING_VERSION,
    VERSION,
    source_for,
)
from geoevo.retainer_directional_study import REPO, _runtime
from geoevo.retainer_qualification_report import _violation, disposition
from geoevo.task_intake import workorder_request

KIND = "geoevo-native-retainer-successor-v1"
REFERENCE = "d1-independent-reference"
PROMOTION = "native-promotion-confirmation"
FULL_DEVELOPMENT = "retainer-full-development"
SHORT_CONFIRMATION = "retainer-full-short-confirmation"
FULL_PARTITIONS = (FULL_DEVELOPMENT, SHORT_CONFIRMATION)
REFERENCE_LAYOUTS = (65501, 65502)
TARGET_LAYOUTS = (65601, 65602)
BATCH6_REFERENCE_LAYOUTS = (66501, 66502)
BATCH6_TARGET_LAYOUTS = (66611, 66612)
PROMOTION_LAYOUTS = (75001, 75002)
REFERENCE_ORDER = ("B", "A", "C")
MODULES = retainer_qualification.MODULES
FULL_MODULES = (*MODULES, "geoevo.native_successor")
FULL_PROMOTION_MODULES = (*FULL_MODULES, "geoevo.native_promotion")
SUPPORTED_MODULES = (MODULES, FULL_MODULES, FULL_PROMOTION_MODULES)
RENDERER = {**retainer_qualification.PHYSICAL_ENVIRONMENT, "LP_NUM_THREADS": "2"}
ZERO_LIMITS = dict.fromkeys(("experiment_actor_entries", "input", "output", "probes", "facility_recovery",
                            "real_robot_runs", "new_paid_services"), 0)


def request(goal, condition, seed, program, partition, *, side_view=False):
    if partition == REFERENCE:
        slot = f"{seed}-reference-{program}"
    elif partition == PROMOTION:
        slot = f"{seed}-promotion-{program}"
    else:
        slot = f"{seed}-{condition}-{goal}-{program}"
    return workorder_request(
        WORKER_MODULE, public_workorder(goal), slot=slot, seed=seed, condition=condition,
        partition=partition, q="closed_entry", u=program,
        sampling={"retainer_side_view": True} if side_view else None,
    ).to_dict()


def reference_design(parent, seed, goal, condition, control, excluded=(), *, batch=5, side_view=False, support=None):
    layouts, targets = {
        5: (REFERENCE_LAYOUTS, TARGET_LAYOUTS),
        6: (BATCH6_REFERENCE_LAYOUTS, BATCH6_TARGET_LAYOUTS),
    }[batch]
    if seed not in layouts:
        raise ValueError("Use one of the batch's independent D1 reference layouts")
    if batch == 6 and (goal, condition) != (LEFT, "returning"):
        raise ValueError("Batch 6 D1 references bind the left returning full work order")
    return {"parent": parent, "registration_id": f"v3-batch{batch}-d1-reference-{seed}", "partition": REFERENCE,
            "requests": [request(goal, condition, seed, action, REFERENCE, side_view=side_view)
                         for action in REFERENCE_ORDER],
            "control": control,
            "excluded": sorted((set(layouts) - {seed}) | set(targets) | set(excluded)),
            **({"reference_support": str(support)} if support is not None else {})}


def _validate_design(partition, requests, excluded):
    cells = {(row["goal"], row["condition"]) for row in requests}
    seeds = {row["seed"] for row in requests}
    if not requests or seeds.intersection(excluded) or len({row["slot"] for row in requests}) != len(requests):
        raise ValueError("Use distinct registered slots on independent layouts")
    if any(row["goal"] not in DIRECTIONS or row["u"] not in PROGRAMS
           or row != request(row["goal"], row["condition"], row["seed"], row["u"], partition,
                             side_view=row["sampling"] is not None) for row in requests):
        raise ValueError("Freeze the normal closed-entry, complete directional work order and slot limits")
    if any(row["sampling"] != requests[0]["sampling"] for row in requests):
        raise ValueError("Use the same public camera configuration across the registered attempts")
    if len(cells) != 1 and partition not in FULL_PARTITIONS:
        raise ValueError("Use one scoped work order on independent layouts")
    if partition == REFERENCE:
        if len(seeds) != 1 or tuple(row["u"] for row in requests) != REFERENCE_ORDER:
            raise ValueError("Register one D1 reference layout with its fixed B/A/C order")
    elif partition == PROMOTION:
        if not 2 <= len(seeds) == len(requests) <= 8 or len({row["u"] for row in requests}) != 1:
            raise ValueError("Register one promotion candidate on two to eight distinct layouts")
    elif partition == FULL_DEVELOPMENT:
        if len(requests) != 8:
            raise ValueError("Register eight full successor development slots for this hypothesis")
    elif partition == SHORT_CONFIRMATION:
        actual = {(row["seed"], row["condition"], row["goal"], row["u"]) for row in requests}
        if len(seeds) != 2 or actual != set(product(seeds, CONDITIONS, DIRECTIONS, ("C",))):
            raise ValueError("Register ordinary C on both directions and conditions across two fresh layouts")
    else:
        raise ValueError(f"Unknown independent successor partition: {partition}")


def _limits(requests):
    size = len(requests)
    return {**ZERO_LIMITS, "physical_launches": size, "control_steps": size * MAX_STEPS,
            "worker_seconds": size * TIMEOUT_S}


def _settings(partition, workers, renderer_threads, technical_review):
    if type(workers) is not int or not 1 <= workers <= 4 or (partition == REFERENCE and workers != 1):
        raise ValueError("Register one to four workers, and use sequential references for per-layout early stop")
    if type(renderer_threads) is not int or not 1 <= renderer_threads <= 4:
        raise ValueError("Register one to four renderer threads per worker")
    if partition not in FULL_PARTITIONS:
        if technical_review is not None:
            raise ValueError("The reference and promotion protocols already define their complete successor criteria")
        return
    if (not isinstance(technical_review, dict)
            or set(technical_review) != {"hypothesis", "criteria", "minimum_compliant"}
            or not isinstance(technical_review["hypothesis"], str) or not technical_review["hypothesis"].strip()
            or not isinstance(technical_review["criteria"], list) or not technical_review["criteria"]
            or any(not isinstance(item, str) or not item.strip() for item in technical_review["criteria"])
            or type(technical_review["minimum_compliant"]) is not int
            or not 1 <= technical_review["minimum_compliant"] <= 8
            or (partition == SHORT_CONFIRMATION and technical_review["minimum_compliant"] != 8)):
        raise ValueError("Register one full successor hypothesis, native criteria and its minimum compliant count")


def _renderer(threads):
    return {**RENDERER, "LP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}


def complete_support(archive, *, goal, condition, role=None):
    """Read closed complete development or short-confirmation evidence in its original scope."""
    archive = archive.resolve()
    config = read(archive / "registration.json")
    partition = config["partition"]
    if partition not in FULL_PARTITIONS:
        raise ValueError("Use a closed full successor development or short confirmation registration")
    rows = closed_rows(archive, partition)
    matched = []
    for row in rows:
        assignment, score = row["assignment"], row.get("native_score") or {}
        if ((assignment["goal"], assignment["condition"]) != (goal, condition)
                or (role is not None and assignment["u"] != role)):
            continue
        if role is not None and row["disposition"] == "violation":
            raise ValueError("The candidate has a documented process violation in its proposed scope")
        if (row["disposition"] != "compliant"
                or not all(score.get(key) for key in ("predecessor_met", "native_ready", "opening_continued",
                                                      "successor_success", "final_clear"))
                or not all(type(score.get(key)) is int for key in ("entry_step", "lift_step", "place_step"))):
            continue
        matched.append({**{key: row[key] for key in ("seed", "run_id", "receipt", "scoring_version")},
                        "program": assignment["u"], "sampling": assignment["sampling"],
                        **{key: score[key] for key in ("entry_step", "lift_step", "place_step")}})
    if not matched:
        raise ValueError("The scoped control lacks a complete compliant native successor")
    return config, matched


def _reference_support(archive, requests, control):
    assignment = requests[0]
    if (assignment["goal"], assignment["condition"]) != (LEFT, "returning"):
        raise ValueError("Batch 6 D1 references bind the left returning full work order")
    config, rows = complete_support(archive, goal=assignment["goal"], condition=assignment["condition"])
    eligible = [row for row in rows if row["sampling"] == assignment["sampling"]]
    if config["control"] != control or not eligible:
        raise ValueError("D1 reference must preserve the proven controller and public input configuration")
    return config, {"archive": str(archive), "native_complete_successors": eligible, "role": "host_reference_admission"}


def _derived_sources(origin, roles, control):
    if read(origin / "runtime.json") != _runtime():
        raise ValueError("A successor confirmation requires the supported candidate runtime")
    frozen = origin / "frozen-source"
    with frozen_run.snapshot_sources(REPO, frozen, MODULES) as snapshot:
        compiled = subprocess.run([sys.executable, "-P", "-c", """
import json, sys
from geoevo.retainer_directional_policy import source_for
roles, control = json.load(sys.stdin)
print(json.dumps({role: source_for(role, **control) for role in roles}))
"""], input=json.dumps((roles, control)), env=_snapshot_environment(snapshot), text=True, capture_output=True,
                                  check=False)
    if compiled.returncode:
        raise ValueError(compiled.stderr.strip() or "Could not compile the supported candidate policy")
    programs = json.loads(compiled.stdout)
    if any((path := origin / "programs" / f"{role}.py").is_file()
           and path.read_text(encoding="utf-8") != source for role, source in programs.items()):
        raise ValueError("Restored controller differs from the complete native support")
    return programs


def _support_archive(config):
    if reference := config.get("reference_support"):
        return Path(reference["archive"])
    promotion = config.get("promotion")
    if promotion and promotion.get("candidate_support") == "full_native_successor":
        return Path(promotion["candidate_archive"])
    return None


def _verify_derived_sources(root, config):
    if (origin := _support_archive(config)) is None:
        return
    if read(root / "runtime.json") != read(origin / "runtime.json") or any(
        (root / "frozen-source" / f"{name}.py").read_bytes() != (origin / "frozen-source" / f"{name}.py").read_bytes()
        for name in MODULES
    ):
        raise ValueError("Derived reference or confirmation differs from the original candidate runtime")


def prepare(root, *, parent, registration_id, partition, requests, control, excluded=(), promotion=None,
            workers=1, renderer_threads=2, technical_review=None, reference_support=None):
    """Freeze the work order, ordered slots, source and parent balance before approval."""
    root, parent = root.resolve(), parent.resolve()
    excluded = sorted(set().union(*partition_index().values(), excluded))
    _validate_design(partition, requests, excluded)
    if (promotion is not None) != (partition == PROMOTION):
        raise ValueError("Promotion needs an explicit parent, candidate and affected old grid")
    _settings(partition, workers, renderer_threads, technical_review)
    if not registration_id.strip():
        raise ValueError("An independent registration identity is required")
    balance = open_budget.closed_project_balance(read(parent))
    limits = _limits(requests)
    if balance["physical_launches"] < limits["physical_launches"]:
        raise ValueError("Opening balance cannot cover this registration")
    batch6_reference = partition == REFERENCE and requests[0]["seed"] in BATCH6_REFERENCE_LAYOUTS
    if (reference_support is not None) != batch6_reference:
        raise ValueError("Batch 6 D1 references require same-workorder complete native development evidence")
    if batch6_reference:
        support_config, support = _reference_support(Path(reference_support).resolve(), requests, control)
        excluded = sorted(set(excluded) | {row["seed"] for row in support_config["requests"]}
                          | set(BATCH6_TARGET_LAYOUTS) | (set(BATCH6_REFERENCE_LAYOUTS) - {requests[0]["seed"]}))
        _validate_design(partition, requests, excluded)
    else:
        support = None
    full_promotion = partition == PROMOTION and promotion.get("candidate_support") == "full_native_successor"
    extended = (partition in FULL_PARTITIONS or workers != 1 or renderer_threads != 2 or batch6_reference or full_promotion
                or any(row["sampling"] is not None for row in requests))
    modules = FULL_PROMOTION_MODULES if full_promotion else FULL_MODULES if extended else MODULES
    config = {"kind": KIND, "id": registration_id, "partition": partition, "evidence_class": "native",
              "requests": requests, "worker": WORKER_MODULE, "task_version": VERSION,
              "scoring_version": SCORING_VERSION, "backend_environment": RENDERER, "control": control,
              "parent_settlement": str(parent), "project_remaining_at_start": balance,
              "formal_excluded_seeds": excluded, "limits": limits, "modules": list(modules),
              "promotion": promotion,
              "stop_rule": "first_compliant_reference" if partition == REFERENCE else "all_confirmations"}
    if extended:
        config.update(workers=workers, renderer_threads=renderer_threads, backend_environment=_renderer(renderer_threads),
                      technical_review=technical_review)
    if support is not None:
        config["reference_support"] = support
    roles = list(dict.fromkeys(row["u"] for row in requests))
    origin = _support_archive(config)
    programs = {role: source_for(role, **control) for role in roles} if origin is None else (
        _derived_sources(origin, roles, control)
    )
    with _stage_lock(root):
        for role, source in programs.items():
            _program(source, root / "programs" / f"{role}.py")
        freeze_json(root / "runtime.json", _runtime())
        for name in modules:
            source = (origin / "frozen-source" / f"{name}.py" if origin is not None and name in MODULES
                      else Path(import_module(name).__file__))
            write_frozen(root / "frozen-source" / f"{name}.py", source.read_bytes())
        freeze_json(root / "registration.json", config)
    return {"registration_id": registration_id, "registration": str(root / "registration.json"),
            "registered": len(requests), "physical_authority": 0}


def _load(root):
    config = read(root / "registration.json")
    modules = tuple(config["modules"])
    if (config["kind"] != KIND or config["evidence_class"] != "native" or config["worker"] != WORKER_MODULE
            or config["task_version"] != VERSION or config["scoring_version"] != SCORING_VERSION
            or config["limits"] != _limits(config["requests"]) or modules not in SUPPORTED_MODULES
            or read(root / "runtime.json") != _runtime()):
        raise ValueError("Use the registered native worker, scoring and runtime")
    _validate_design(config["partition"], config["requests"], config["formal_excluded_seeds"])
    workers, threads = config.get("workers", 1), config.get("renderer_threads", 2)
    _settings(config["partition"], workers, threads, config.get("technical_review"))
    if config["backend_environment"] != (RENDERER if modules == MODULES else _renderer(threads)):
        raise ValueError("Renderer differs from the frozen native registration")
    for role in dict.fromkeys(row["u"] for row in config["requests"]):
        program = root / "programs" / f"{role}.py"
        if program.read_text(encoding="utf-8") != source_for(role, **config["control"]):
            raise ValueError(f"Frozen program differs from the registered controller: {program}")
    return config


def _approval(root, config):
    return {"registration_path": str(root / "registration.json"), "registration": config,
            "runtime": read(root / "runtime.json")}


def _verify_approval(root, config, approval):
    if (any(approval.get(key) != value for key, value in _approval(root, config).items())
            or any(not isinstance(approval.get(key), str) or not approval[key].strip()
                   for key in ("approved_by", "approval_ref"))):
        raise ValueError("A matching approval with the operator delegation reference is required")
    if open_budget.closed_project_balance(read(Path(config["parent_settlement"]))) != config["project_remaining_at_start"]:
        raise ValueError("The authorized opening balance differs from the closed parent")
    _verify_derived_sources(root, config)


def _budget(config):
    return {"id": config["id"], "evidence_class": "native", "limits": config["limits"],
            "physical_allocation": {config["partition"]: len(config["requests"])},
            "formal_excluded_seeds": config["formal_excluded_seeds"],
            "project_remaining_at_start": config["project_remaining_at_start"]}


def authorize(root, approval):
    with _stage_lock(root):
        config = _load(root)
        open_budget.require_open(root)
        _verify_approval(root, config, approval)
        if config["partition"] == PROMOTION:
            from geoevo import native_promotion

            native_promotion.verify_registration(config)
            native_promotion.verify_program(root, config["promotion"])
        if config["partition"] == REFERENCE and config["requests"][0]["seed"] in BATCH6_REFERENCE_LAYOUTS:
            support = config["reference_support"]
            if _reference_support(Path(support["archive"]), config["requests"], config["control"])[1] != support:
                raise ValueError("D1 reference admission differs from the original complete successor")
        freeze_json(root / "authorization.json", approval)
        freeze_json(root / open_budget.CONFIG, _budget(config))
    return {"registration_id": config["id"], "approval_ref": approval["approval_ref"],
            "physical_authority": len(config["requests"])}


def _authorized(root, config):
    if not (root / "authorization.json").is_file():
        return False
    _verify_approval(root, config, read(root / "authorization.json"))
    if read(root / open_budget.CONFIG) != _budget(config):
        raise ValueError("The launch journal differs from its authorized budget")
    return True


def _state(row, root):
    if _violation(row):
        return "violation"
    state = disposition(row)
    if state == "valid_failure":
        return "failed"
    if state == "unresolved" and _live_worker(retainer_qualification._case(root, row["assignment"])):
        return "inflight"
    return state


def report(root):
    config = _load(root)
    authorized = _authorized(root, config)
    physical = open_budget.inspect(root) if authorized else None
    rows = retainer_qualification._records(root, config, config["requests"])
    for row in rows:
        row["disposition"] = _state(row, root)
    states = dict.fromkeys(("compliant", "failed", "violation", "not_started", "inflight", "unresolved"), 0)
    states.update(Counter(row["disposition"] for row in rows))
    if config["partition"] == REFERENCE and states["compliant"]:
        decision = "passed"
    elif any(states[key] for key in ("not_started", "inflight", "unresolved")):
        decision = "pending"
    elif (states["violation"] == 0
          and states["compliant"] >= (config.get("technical_review") or {}).get("minimum_compliant", len(rows))):
        decision = "passed"
    else:
        decision = "failed"
    return {"registration_id": config["id"], "partition": config["partition"], "registered": len(rows),
            "rows": rows, "states": states, "decision": decision, "physical": physical,
            "physical_authority": len(rows) if authorized else 0,
            **({"technical_review": config["technical_review"]} if config.get("technical_review") else {})}


def dispatch(root):
    with _stage_lock(root):
        config = _load(root)
        if not _authorized(root, config):
            raise ValueError("Authorize the independent native successor registration before execution")
        open_budget.require_open(root)
        retainer_qualification._reconcile_originals(root, config, config["requests"])
        os.environ.pop("EGL_PLATFORM", None)
        os.environ.update(config["backend_environment"])
        while True:
            current = report(root)
            if any(current["states"][key] for key in ("inflight", "unresolved")):
                raise ValueError("Resolve the original admitted attempt before another submission")
            if current["decision"] != "pending":
                return current
            workers = config.get("workers", 1)
            pending = [row["assignment"] for row in current["rows"] if row["disposition"] == "not_started"][:workers]
            open_budget.check_seeds(root, [row["seed"] for row in pending])
            open_budget.admit(root, config["partition"], [retainer_qualification._case(root, row) for row in pending])
            jobs = [(experiments.ExperimentRequest.from_dict(row),
                     retainer_qualification._program_path(root, row).read_text(encoding="utf-8")) for row in pending]
            experiments.collect_pairs(jobs, root / config["partition"], workers=workers, worker_module=config["worker"])


def worker_time(root, result):
    """Split the worker deadline from the supervisor tail of bound timeout receipts."""
    root = root.resolve()
    physical = result.get("physical") or {}
    wall = physical.get("observed_cost", {}).get("wall_s", 0)
    terminal_receipts = {
        row["receipt"] for row in physical.get("cases", {}).values() if row["state"] == "terminal"
    }
    timeouts = []
    for row in result["rows"]:
        if row["state"] != "terminal_failure" or row.get("termination") != "wall_timeout":
            continue
        path = Path(row["receipt"])
        deadline = row["assignment"]["timeout_s"]
        raw = read(path)
        if (path.relative_to(root).as_posix() not in terminal_receipts
                or raw["status"] != "wall_timeout" or raw["termination_reason"] != "wall_timeout"
                or raw["exit_code"] is not None or raw["timeout_s"] != deadline
                or raw["run_id"] != row["run_id"] or raw["wall_s"] != row["wall_s"]):
            raise ValueError(f"Timeout accounting disagrees with the original native receipt: {path}")
        tail = round(raw["wall_s"] - deadline, 6)
        if tail > 0:
            timeouts.append({"slot": row["assignment"]["slot"], "run_id": row["run_id"], "receipt": str(path),
                             "receipt_wall_s": raw["wall_s"], "worker_seconds": deadline,
                             "supervisor_overhead_s": tail})
    overhead = round(sum(row["supervisor_overhead_s"] for row in timeouts), 6)
    return {"worker_seconds": round(wall - overhead, 6) if timeouts else wall, "supervisor_overhead_s": overhead,
            "receipt_wall_s": wall, "wall_timeout_receipts": timeouts}


def _closure(root, config, result, *, legacy_wall=False):
    physical = result["physical"]
    if (physical is None or result["decision"] == "pending" or result["states"]["inflight"]
            or result["states"]["unresolved"] or physical["unresolved_attempts"]):
        raise ValueError("Close only after the reference stop rule or full denominator reaches terminal state")
    launched = physical["physical_launches"]
    cost = physical["observed_cost"]
    timing = worker_time(root, result) if not legacy_wall else None
    usage = {**ZERO_LIMITS, "physical_launches": launched, "control_steps": cost["steps_executed"],
             "worker_seconds": timing["worker_seconds"] if timing is not None else cost["wall_s"]}
    if any(usage[key] > limit for key, limit in config["limits"].items()):
        raise ValueError("Observed native successor cost exceeds its registration")
    start = config["project_remaining_at_start"]
    return {"registration_id": config["id"], "partition": config["partition"], "registered": result["registered"],
            "evidence_class": "native", "status": "closed", "decision": result["decision"],
            "states": result["states"], "inflight": 0, "unresolved": 0, "outstanding_reservation": 0,
            "native_runs": physical["native_run_ids_unique"], "real_usage": usage,
            "parent_settlement": config["parent_settlement"], "project_remaining_at_start": start,
            "released_physical_allocation": config["limits"]["physical_launches"] - launched,
            "released_allocation": {key: limit - usage[key] for key, limit in config["limits"].items()},
            "project_remaining": {**start, "physical_launches": start["physical_launches"] - launched},
            **({"worker_time": timing} if timing and timing["wall_timeout_receipts"] else {})}


def _same_closure(root, config, result, closed):
    rebuilt = _closure(root, config, result)
    if closed == rebuilt:
        return True
    if "worker_time" in rebuilt and "worker_time" not in closed:
        try:
            return closed == _closure(root, config, result, legacy_wall=True)
        except ValueError:
            return False
    return False


def settle(root, *, verify_frozen=False):
    with _stage_lock(root):
        config = read(root / "registration.json") if verify_frozen else _load(root)
        result = read_frozen(root) if verify_frozen else report(root)
        budget = root / "budget.json"
        if budget.is_file():
            recorded = read(budget)
            if read(root / "report.json") != result or not _same_closure(root, config, result, recorded):
                raise ValueError("The closed registration and its independently recomputed result disagree")
            return recorded
        closed = _closure(root, config, result)
        freeze_json(root / "report.json", result)
        freeze_json(budget, closed)
        return closed


def read_frozen(root, action="report", *arguments):
    """Run the registered worker or rescore its original run in an independent process."""
    root = root.resolve()
    if action == "settle":
        # The archived worker and scorer produce evidence. The host owns accounting.
        return settle(root, verify_frozen=True)
    config = read(root / "registration.json")
    modules = tuple(config["modules"])
    if config["kind"] != KIND or modules not in SUPPORTED_MODULES:
        raise ValueError("Use a native successor registration with its archived worker and scorer")
    with frozen_run.snapshot_sources(REPO, root / "frozen-source", modules) as snapshot:
        env = _snapshot_environment(snapshot)
        process = subprocess.run([sys.executable, "-P", "-m", "geoevo.native_successor", "--archive", str(root),
                                  "--snapshot", action, *arguments], env=env, text=True, capture_output=True, check=False)
    if process.returncode:
        raise ValueError(process.stderr.strip() or process.stdout.strip())
    return json.loads(process.stdout)


def _snapshot_environment(snapshot):
    return dict(os.environ, PYTHONPATH=os.pathsep.join((str(snapshot), str(REPO / "src"))),
                PYTHONDONTWRITEBYTECODE="1", GEOEVO_DIRECTIONAL_REPOSITORY=str(REPO))


def closed_rows(root, partition):
    """Return independently recomputed rows from a closed, bound evidence role."""
    result = read_frozen(root)
    config = read(root / "registration.json")
    if (result["partition"] != partition or not _same_closure(root, config, result, read(root / "budget.json"))
            or read(root / "report.json") != result):
        raise ValueError("The closed registration and its independently recomputed result disagree")
    if any(row.get("verified") and Path(row["program"]).read_bytes() != Path(row["frozen_program"]).read_bytes()
           for row in result["rows"]):
        raise ValueError("The program archived inside a native run differs from the registered candidate")
    return result["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--snapshot", action="store_true", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="action", required=True)
    draft = sub.add_parser("prepare")
    draft.add_argument("--design", required=True, type=Path)
    sub.add_parser("approval-template")
    auth = sub.add_parser("authorize")
    auth.add_argument("--approval", required=True, type=Path)
    for action in ("run", "report", "settle"):
        sub.add_parser(action)
    args = parser.parse_args()
    root = args.archive.resolve()
    action = args.action
    try:
        if action == "prepare":
            design = read(args.design)
            design["parent"] = Path(design["parent"])
            result = prepare(root, **design)
        elif action == "approval-template":
            result = _approval(root, _load(root)) if args.snapshot else read_frozen(root, action)
        elif action == "authorize":
            result = read_frozen(root, action, "--approval", str(args.approval.resolve())) if not args.snapshot else (
                authorize(root, read(args.approval)))
        else:
            operation = {"run": dispatch, "report": report, "settle": settle}[action]
            result = operation(root) if args.snapshot else read_frozen(root, action)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
