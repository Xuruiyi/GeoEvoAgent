"""Freeze and run the bounded native eccentric docking development face."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np

from geoevo import eccentric_directional as task
from geoevo import eccentric_directional_policy as policy
from geoevo import eccentric_directional_policy_v2 as revised_policy
from geoevo import experiments, native_successor, open_budget, retainer_qualification
from geoevo.alignment_study import freeze_json
from geoevo.comparison_evidence import action_comparison
from geoevo.eccentric_directional_score import (
    EFFECT_MIN_M,
    GOAL_SIDES,
    LEFT,
    READOUT_ERROR_M,
    RIGHT,
    SCORING_VERSION,
    score_receipt,
)
from geoevo.evaluation import _runtime
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.task_intake import workorder_request

PARTITION = "eccentric-docking-development"
STATES = ("compliant", "failed", "violation", "not_started", "inflight", "unresolved")
MODULES = (
    "geoevo.eccentric_directional_study", task.WORKER_MODULE, policy.__name__,
    "geoevo.eccentric_directional_score", "geoevo.eccentric_task", "geoevo.eccentric_policy",
    *(f"geoevo.eccentric_policy_v{i}" for i in range(2, 6)),
    "geoevo.retainer_policy", "geoevo.m3_task_policy", "geoevo.robosuite_bridge",
    "geoevo.experiments", "geoevo.workorder", "geoevo.open_budget", "geoevo.comparison_evidence",
    "cap_harness.api", "cap_harness.runtime", "cap_harness.robosuite.adapter",
)


def _schedule(layouts, version=task.VERSION):
    if len(layouts) != 2 or len(set(layouts)) != 2:
        raise ValueError("A development face needs two independent layouts")
    trials = (
        (layouts[0], task.CONDITIONS[0], LEFT, "A"),
        (layouts[0], task.CONDITIONS[0], RIGHT, "B"),
        (layouts[0], task.CONDITIONS[0], LEFT, "B"),
        (layouts[0], task.CONDITIONS[0], RIGHT, "A"),
        (layouts[0], task.CONDITIONS[0], LEFT, "C"),
        (layouts[0], task.CONDITIONS[0], RIGHT, "C"),
        (layouts[1], task.CONDITIONS[1], LEFT, "C"),
        (layouts[1], task.CONDITIONS[1], RIGHT, "C"),
    )
    return [workorder_request(
        task.WORKER_MODULE, task.public_workorder(goal), slot=f"{seed}-{goal}-{role}",
        seed=seed, condition=condition, partition=PARTITION, q="empty", u=role, version=version,
    ).to_dict() for seed, condition, goal, role in trials]


def prepare(root, *, parent, delegation, exclusion, layouts, preregistration, face=1):
    parent = parent.resolve()
    authority = read(delegation)
    balance = open_budget.closed_project_balance(read(parent))
    partition_record = read(exclusion)
    source = policy if face == 1 else revised_policy
    version = task.VERSION if face == 1 else task.REVISED_VERSION
    modules = MODULES if face == 1 else (
        *MODULES, revised_policy.__name__, "geoevo.m3_report", "geoevo.workorder_events",
    )
    if face == 1:
        if Path(authority["parent_settlement"]).resolve() != parent or authority["project_remaining_at_start"] != balance:
            raise ValueError("The initial face must bind the verified opening balance")
    else:
        origin = root.parent / "docking-development-1"
        first = report(origin)
        if (parent != origin / "budget.json" or first["decision"] != "development_inconclusive"
                or not any(row.get("docking", {}).get("first_pad_contact_step") is not None
                           and row.get("failed_phase") == "carry_docking_side" for row in first["rows"])):
            raise ValueError("The second face requires original native evidence of the corrected loaded transition")
    if layouts != partition_record["panels"][f"docking-development-{face}"]:
        raise ValueError("Use the independent layouts allocated to this development face")
    excluded = sorted(set(partition_record["excluded_seeds"]) | set(partition_record["batch9_seen_seeds"]))
    if set(layouts).intersection(excluded):
        raise ValueError("Previously exposed and protected layouts are excluded")
    requests = _schedule(layouts, version)
    limits = native_successor._limits(requests)
    if (len(requests) * face > authority["branch_limits"]["mechanism_development"]
            or any(limits[key] > authority["batch_limits"][key] for key in limits)
            or len(requests) > balance["physical_launches"]):
        raise ValueError("Development face exceeds its approved budget")
    config = {
        "id": f"v3-batch9-eccentric-docking-development-{face}", "evidence_class": "native",
        "partition": PARTITION, "requests": requests, "layouts": layouts, "worker": task.WORKER_MODULE,
        "task_version": version, "scoring_version": SCORING_VERSION, "policy_version": source.VERSION,
        "parent_settlement": str(parent), "project_remaining_at_start": balance,
        "formal_excluded_seeds": excluded, "limits": limits, "modules": list(modules),
        "backend_environment": native_successor._renderer(2), "workers": 4,
        "data_permission": "public work order and same-episode RGB-D only; native scoring host only",
        "thresholds_m": {"public_stage_readout_error": READOUT_ERROR_M, "source_effect_min": EFFECT_MIN_M},
        "stop_rule": "complete the frozen face; pause if original accounting or evidence remains unresolved",
        "preregistration": str(preregistration.resolve()),
    }
    with _stage_lock(root):
        freeze_json(root / "registration.json", config)
        freeze_json(root / "runtime.json", _runtime())
        write_frozen(root / "preregistration.md", preregistration.read_bytes())
        for module in modules:
            module_path = Path(import_module(module).__file__)
            write_frozen(root / "frozen-source" / f"{module}.py", module_path.read_bytes())
        for role in source.ROLES:
            program = source.source_for(role)
            compile(program, f"{role}.py", "exec")
            write_frozen(retainer_qualification._program_path(root, {"u": role}), program.encode())
        freeze_json(root / "approval-template.json", native_successor._approval(root, config))
    return {"registered": len(requests), "physical_authority": 0}


def _configuration(root):
    config = read(root / "registration.json")
    if config["requests"] != _schedule(config["layouts"], config["task_version"]):
        raise ValueError("The ordered docking cells differ from the frozen schedule")
    return config


def authorize(root, approval):
    with _stage_lock(root):
        config = _configuration(root)
        open_budget.require_open(root)
        native_successor._verify_approval(root, config, approval)
        freeze_json(root / "authorization.json", approval)
        freeze_json(root / open_budget.CONFIG, native_successor._budget(config))
    return {"physical_authority": len(config["requests"]), "approval_ref": approval["approval_ref"]}


def _authorized(root, config):
    if not native_successor._authorized(root, config):
        raise ValueError("Bind the operator's delegation before running this face")


def _live_binding(root, config):
    if read(root / "runtime.json") != _runtime():
        raise ValueError("Runtime differs from the frozen development face")
    if (root / "preregistration.md").read_bytes() != Path(config["preregistration"]).read_bytes():
        raise ValueError("The approved preregistration differs from this archive")
    for name in config["modules"]:
        live = Path(import_module(name).__file__)
        if live.read_bytes() != (root / "frozen-source" / f"{name}.py").read_bytes():
            raise ValueError(f"Dispatch requires the original frozen module {name}")
    source = policy if config["task_version"] == task.VERSION else revised_policy
    for role in source.ROLES:
        if retainer_qualification._program_path(root, {"u": role}).read_text() != source.source_for(role):
            raise ValueError(f"Dispatch program differs from the approved route {role}")


def _paired(first, second):
    def evidence(row):
        pair = read(Path(row["pair"]))
        reset = read(Path(row["run"]) / "episode/reset.json")["observation"]
        # The public work order is the assigned intervention. Compare the engine state and sensor frame.
        initial = {key: value for key, value in reset.items() if key != "task_context"}
        with np.load(Path(row["run"]) / pair["public_entry_frames"], allow_pickle=False) as frames:
            entry = {key: frames[key] for key in frames if key.startswith(("reset_", "before_q_"))}
        return initial, pair["host_evaluation"]["initial"], entry

    left, left_native, left_frames = evidence(first)
    right, right_native, right_frames = evidence(second)
    matched = (left == right and left_native == right_native and left_frames and left_frames.keys() == right_frames.keys()
               and all(np.array_equal(frame, right_frames[key], equal_nan=True) for key, frame in left_frames.items()))
    actions = action_comparison(first, second) if matched else None
    decision_steps = [row["public_route"]["decision_step"] if row["public_route"] else None for row in (first, second)]
    timely = bool(actions and all(step is not None and route.get("pad_m") is not None
                                  and (actions["first_different_command_step"] is None
                                       or step < actions["first_different_command_step"])
                                  for step, route in zip(decision_steps, (first["public_route"], second["public_route"]))))
    return {"slots": [first["slot"], second["slot"]], "matched": bool(matched),
            "decision_steps": decision_steps, "public_route_bound_before_divergence": timely, "actions": actions}


def _disposition(root, row):
    if row["verified"]:
        if row["docking"]["violations"]:
            return "violation"
        return "compliant" if row["success"] else "failed"
    if row["state"] in ("not_started", "terminal_failure"):
        return "not_started" if row["state"] == "not_started" else "failed"
    return "inflight" if _live_worker(retainer_qualification._case(root, row["assignment"])) else "unresolved"


def report(root):
    root = root.resolve()
    config = _configuration(root)
    authorized = native_successor._authorized(root, config)
    physical = open_budget.inspect(root) if authorized else None
    rows = retainer_qualification._records(root, config, config["requests"], scorer=score_receipt)
    by_slot = {}
    for row in rows:
        row["disposition"] = _disposition(root, row)
        by_slot[row["assignment"]["seed"], row["assignment"]["goal"], row["assignment"]["u"]] = row
    states = dict.fromkeys(STATES, 0)
    states.update(Counter(row["disposition"] for row in rows))
    comparisons = [_paired(first, second) for first, second in combinations(rows, 2)
                   if first["verified"] and second["verified"] and first["seed"] == second["seed"]
                   and (first["goal"] == second["goal"] or first["planned_u"] == second["planned_u"])]
    expected = [(seed, goal, "C") for seed in config["layouts"] for goal in GOAL_SIDES]
    c_covers = all(by_slot[key]["disposition"] == "compliant" for key in expected)
    a_b = [(config["layouts"][0], goal, role) for goal, role in ((LEFT, "A"), (RIGHT, "B"))]
    complete_references = all(by_slot[key]["disposition"] == "compliant" for key in a_b)
    decision = ("pending" if any(states[key] for key in ("not_started", "inflight", "unresolved"))
                else "ordinary_control_covered" if c_covers and complete_references else "development_inconclusive")
    return {"registration_id": config["id"], "registered": len(rows), "rows": rows, "states": states,
            "comparisons": comparisons, "physical": physical, "decision": decision}


def dispatch(root):
    with _stage_lock(root):
        config = _configuration(root)
        _authorized(root, config)
        _live_binding(root, config)
        open_budget.require_open(root)
        retainer_qualification._reconcile_originals(root, config, config["requests"])
        current = report(root)
        if any(current["states"][state] for state in ("inflight", "unresolved")):
            raise ValueError("Resolve the original admitted attempt before another submission")
        pending = [row["assignment"] for row in current["rows"] if row["disposition"] == "not_started"]
        wave = pending[:config["workers"]]
        if wave:
            os.environ.pop("EGL_PLATFORM", None)
            os.environ.update(config["backend_environment"])
            open_budget.check_seeds(root, [row["seed"] for row in wave])
            open_budget.admit(root, PARTITION, [retainer_qualification._case(root, row) for row in wave])
            jobs = [(experiments.ExperimentRequest.from_dict(row),
                     retainer_qualification._program_path(root, row).read_text()) for row in wave]
            experiments.collect_pairs(jobs, root / PARTITION, workers=config["workers"], worker_module=config["worker"])
        return report(root)


def settle(root):
    with _stage_lock(root):
        config = _configuration(root)
        _authorized(root, config)
        result = report(root)
        closed = native_successor._closure(root, config, result)
        if (root / "budget.json").is_file():
            if closed != read(root / "budget.json"):
                raise ValueError("The original settlement differs from the reconciled result")
            return closed
        freeze_json(root / "report.json", result)
        freeze_json(root / "budget.json", closed)
        return closed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    register = actions.add_parser("prepare")
    for name in ("parent", "delegation", "exclusion", "preregistration"):
        register.add_argument(f"--{name}", type=Path, required=True)
    register.add_argument("--layouts", type=int, nargs=2, required=True)
    register.add_argument("--face", type=int, choices=(1, 2), default=1)
    actions.add_parser("authorize").add_argument("--approval", type=Path, required=True)
    for name in ("dispatch", "report", "settle"):
        actions.add_parser(name)
    args = vars(parser.parse_args())
    root, action = args.pop("archive").resolve(), args.pop("action")
    if action == "authorize":
        args["approval"] = read(args["approval"])
    method = {"prepare": prepare, "authorize": authorize, "dispatch": dispatch, "report": report, "settle": settle}
    print(json.dumps(method[action](root, **args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
