"""Independent registrations and original-receipt accounting for V3 batch 10."""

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

from geoevo import experiments, native_successor, open_budget, retainer_qualification
from geoevo import v3_batch10_source as source
from geoevo.alignment_study import _program, freeze_json
from geoevo.evaluation import _runtime
from geoevo.frozen_run import snapshot_sources
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_compare import _live_worker
from geoevo.open_pilot import _stage_lock
from geoevo.v3_batch10_reconciliation import reconcile_reference

REPO = Path(__file__).resolve().parents[2]
BATCH = REPO / "outputs/v3-batch10"
LAYOUTS = REPO / "configs/geoevo/v3-batch10.json"
OPENING = REPO / "outputs/v3-batch9/docking-development-2/budget.json"
KIND = "geoevo-v3-batch10-v1"
OPENING_DELEGATION = "operator-delegation.json"
SUPPLEMENT_DELEGATION = "supplement-delegation.json"
RECOVERY_DELEGATION = "reference-arbitration-delegation.json"
SOURCE_DELEGATION = "source-arbitration-delegation.json"
STATES = ("compliant", "failed", "violation", "not_started", "inflight", "unresolved")
MODULES = tuple(dict.fromkeys((*native_successor.MODULES,
    "geoevo.native_successor", "geoevo.v3_batch10_study", "geoevo.v3_batch10_source",
    "geoevo.v3_batch10_reconciliation",
    "geoevo.retainer_effects", "geoevo.retainer_source", "geoevo.comparison_evidence",
    "geoevo.workorder", "geoevo.workorder_events", "geoevo.experiments", "cap_harness.runtime",
)))


def ancestry(batch):
    """Resolve the only open registration and the last valid closed balance."""
    parent = OPENING
    usage = Counter()
    allocations = Counter()
    seen = set()
    active = None
    for archive in sorted(batch.glob("*/registration.json"), key=lambda path: read(path)["sequence"]):
        config = read(archive)
        if config["kind"] != KIND or config["parent_settlement"] != str(parent) or active:
            raise ValueError("Batch registration is outside the latest settled chain")
        if not (archive.parent / "authorization.json").is_file():
            active = archive.parent
            continue
        allocations[config["branch"]] += config["limits"]["physical_launches"]
        budget = archive.parent / "budget.json"
        if not budget.is_file():
            active = archive.parent
            continue
        closed = read(budget)
        balance = open_budget.closed_project_balance(closed)
        previous = open_budget.closed_project_balance(read(parent))
        if (closed["registration_id"] != config["id"] or closed["parent_settlement"] != str(parent)
                or any(balance[key] != previous[key] - closed["real_usage"][key] for key in previous)):
            raise ValueError("A closed registration has an invalid parent or cost reconciliation")
        usage.update(closed["real_usage"])
        seen.update(row["seed"] for row in config["requests"])
        parent = budget
    return parent, usage, allocations, seen, active


def exclusions():
    record = read(OPENING.parents[1] / "layout-exclusions.json")
    intervals = record["batch_partition_intervals"]
    return set(record["future_batches_exclude"]).union(*(range(a, b + 1) for a, b in intervals.values()))


def delegation(batch, name):
    if name not in (OPENING_DELEGATION, SUPPLEMENT_DELEGATION, RECOVERY_DELEGATION, SOURCE_DELEGATION):
        raise ValueError("Unknown batch delegation")
    authority = read(batch / name)
    if name != OPENING_DELEGATION:
        opening = read(batch / OPENING_DELEGATION)
        if authority["batch_limits"] != opening["batch_limits"]:
            raise ValueError("The supplement must use the original cumulative hard limits")
        base = Path(authority["parent_settlement"])
        if (base.parent.parent != batch or not base.is_file()
                or authority["project_remaining_at_start"] != open_budget.closed_project_balance(read(base))):
            raise ValueError("Supplement delegation must identify its closed parent balance")
    return authority


def latest_delegation(batch):
    return next(name for name in (SOURCE_DELEGATION, RECOVERY_DELEGATION, SUPPLEMENT_DELEGATION, OPENING_DELEGATION)
                if (batch / name).is_file())


def _plan(batch, stage):
    if stage.startswith("sampling-"):
        from geoevo.v3_batch10_sampling import stage_plan

        return stage_plan(batch, stage)
    layouts = read(LAYOUTS)[stage]
    if stage in ("current-d1-reference", "current-d1-reference-supplement"):
        from geoevo import v3_batch10_d1 as d1

        if stage == "current-d1-reference":
            preflight = read(batch / "d1-preflight/preflight.json")
            if preflight != json.loads(json.dumps(d1.preflight())):
                raise ValueError("Current-library D1 needs the original frozen-library gap and two feasible public routes")
            preregistration, roles = "d1-preflight/protocol.md", d1.ROLES
        else:
            prior = read(batch / "current-d1-reference/budget.json")
            if prior["status"] != "closed" or prior["decision"] != "reference_gate_failed":
                raise ValueError("The D1 supplement needs the closed failure of the original candidates")
            preflight = d1.preflight(layouts=layouts, supplement=True)
            preregistration, roles = "d1-reference-supplement-protocol.md", d1.SUPPLEMENT_ROLES
        requests = d1.schedule(layouts, stage, roles)
        if {row["seed"] for row in requests} != set(layouts):
            raise ValueError("Use the two independently allotted D1 host layouts")
        return {
            "branch": stage, "worker": d1.WORKER_MODULE, "adapter": d1.WORKER_MODULE, "role": stage,
            "requests": requests, "programs": {role: d1.source_for(role) for role in roles},
            "workers": 2, "preregistration": str(batch / preregistration),
            **({"reference_preflight": preflight} if stage != "current-d1-reference" else {}),
            "data_permission": "public work order and RGB-D only; reference source, truth and receipts host-only",
        }
    if stage.startswith("source-development-"):
        face = int(stage[-1])
        profile = source.PROFILE
        if face == 2:
            first = batch / "source-development-1"
            evidence = read(first / "report.json")
            if (read(first / "budget.json")["decision"] != "source_gate_failed"
                    or not any(pair["matched"] for pair in evidence["public_source"])
                    or not (batch / "source-revision.md").is_file()):
                raise ValueError("Face 2 needs a specific change supported by face 1 native evidence")
            profile = source.REVISED_PROFILE
        return {
            "branch": "source-development", "worker": source.task.WORKER_MODULE,
            "adapter": source.__name__, "role": "source", "profile": profile,
            "requests": source.schedule(stage, product(layouts, source.task.CONDITIONS)),
            "programs": {action: source.source_for(action, profile=profile) for action in source.ACTIONS},
            "preregistration": str(batch / ("plan.md" if face == 1 else "source-revision.md")),
            "data_permission": source.SOURCE_PERMISSION,
        }
    from geoevo.v3_batch10_protocol import stage_plan

    return stage_plan(batch, stage, layouts)


def prepare(batch, stage):
    """Freeze the next admissible phase using its latest closed parent."""
    batch = batch.resolve()
    with _stage_lock(batch):
        parent, used, allocated, seen, active = ancestry(batch)
        if active or (batch / stage / "registration.json").exists():
            raise ValueError("Resolve the current original registration before opening another")
        delegation_name = latest_delegation(batch)
        authority = delegation(batch, delegation_name)
        plan = _plan(batch, stage)
        requests, programs = plan.pop("requests"), plan.pop("programs")
        extra_modules = plan.pop("modules", ())
        limits = native_successor._limits(requests)
        balance = open_budget.closed_project_balance(read(parent))
        reserved = limits["physical_launches"]
        if (allocated[plan["branch"]] + reserved > authority["branch_limits"][plan["branch"]]
                or any(used[key] + limits[key] > authority["batch_limits"][key] for key in limits)
                or reserved > balance["physical_launches"]):
            raise ValueError("Registration would exceed available authorization")
        blocked = exclusions() | seen
        if plan.get("paired_reuse") is not None:
            previous = read(batch / plan["paired_reuse"] / "registration.json")
            blocked = exclusions() | (seen - {row["seed"] for row in previous["requests"]})
        if plan.get("sampling_reuse") is not None:
            from geoevo.v3_batch10_sampling import panels

            offers = panels(plan["sampling_reuse"])["offers"].values()
            blocked -= {seed for group in offers for seed in group} - exclusions()
        if (not requests or blocked & {row["seed"] for row in requests}
                or len(requests) != len({row["slot"] for row in requests})
                or set(programs) != {row["u"] for row in requests}
                or any(row["partition"] != stage or row["max_steps"] != 1100 or row["timeout_s"] != 210
                       for row in requests)):
            raise ValueError("Registration requires distinct bounded requests on unexposed layouts")
        root = batch / stage
        modules = tuple(dict.fromkeys((*MODULES, plan["worker"], plan["adapter"], *extra_modules)))
        config = {
            **plan, "kind": KIND, "sequence": len(list(batch.glob("*/registration.json"))) + 1,
            "id": f"v3-batch10-{stage}", "evidence_class": "native", "partition": stage,
            "requests": requests, "frozen_programs": programs, "limits": limits, "parent_settlement": str(parent),
            "project_remaining_at_start": balance, "formal_excluded_seeds": sorted(blocked),
            "modules": list(modules), "backend_environment": native_successor._renderer(2),
            "workers": plan.get("workers", 4),
        }
        if delegation_name != OPENING_DELEGATION:
            config["delegation"] = delegation_name
        for name in modules:
            path = Path(import_module(name).__file__)
            write_frozen(root / "frozen-source" / f"{name}.py", path.read_bytes())
        for action, code in programs.items():
            _program(code, root / "programs" / f"{action}.py")
        write_frozen(root / "preregistration.md", Path(plan["preregistration"]).read_bytes())
        freeze_json(root / "runtime.json", _runtime())
        freeze_json(root / "registration.json", config)
        freeze_json(root / "approval-template.json", native_successor._approval(root, config))
    return {"registered": len(requests), "parent": str(parent), "physical_authority": 0}


def authorize(root):
    """Bind the actual in-session delegation to this exact approved registration."""
    with _stage_lock(root.parent):
        _, _, _, _, active = ancestry(root.parent)
        if active != root:
            raise ValueError("Approval must bind the next registration in the authorized parent chain")
        config = read(root / "registration.json")
        authority = delegation(root.parent, config.get("delegation", OPENING_DELEGATION))
        if authority["approval_ref"].split("#", 1)[0] != f'codex-thread:{os.environ.get("CODEX_THREAD_ID")}':
            raise ValueError("Only the actual operator session may bind this approval")
        approval = {**native_successor._approval(root, config),
                    **{key: authority[key] for key in ("approval_ref", "approved_by")}}
        native_successor._verify_approval(root, config, approval)
        freeze_json(root / "authorization.json", approval)
        freeze_json(root / open_budget.CONFIG, native_successor._budget(config))
    return {"physical_authority": len(config["requests"]), "approval_ref": approval["approval_ref"]}


def _verified_config(root):
    config = read(root / "registration.json")
    if config["kind"] != KIND or config["partition"] != root.name or read(root / "runtime.json") != _runtime():
        raise ValueError("Batch/runtime binding differs from the frozen registration")
    return config


def _disposition(root, row, scorer):
    if row["verified"]:
        return "violation" if scorer(row) else "compliant" if row["success"] else "failed"
    if row["state"] == "terminal_failure":
        return "failed"
    if row["state"] == "not_started":
        return "not_started"
    return "inflight" if _live_worker(retainer_qualification._case(root, row["assignment"])) else "unresolved"


def report(root):
    """Recompute source and host results from the original native identities."""
    config = _verified_config(root)
    authorized = native_successor._authorized(root, config)
    physical = open_budget.inspect(root) if authorized else None
    adapter = import_module(config["adapter"])
    command_record = None
    if config["role"] in ("target", "sampling-target"):
        from geoevo.v3_batch10_protocol import freeze_target_actions

        command_record = freeze_target_actions(root, config)
    default_scorer = retainer_qualification.score
    scorer = (default_scorer if config["role"] in ("source", "sampling-source")
              else getattr(adapter, "score_receipt", default_scorer))
    rows = retainer_qualification._records(root, config, config["requests"],
                                          scorer=scorer)
    violation = getattr(adapter, "has_violation", lambda row: bool(row["native_score"]["process_violations"]))
    for row in rows:
        row["disposition"] = _disposition(root, row, violation)
    states = {**dict.fromkeys(STATES, 0), **Counter(row["disposition"] for row in rows)}
    pending = any(states[field] for field in ("inflight", "unresolved"))
    result = {"registration_id": config["id"], "registered": len(rows), "states": states,
              "rows": rows, "physical": physical, "decision": "pending"}
    if config["role"] == "source":
        pairs, host = source.paired_source(rows)
        result.update(public_source=pairs, host_source=host)
        if not pending and not states["not_started"]:
            if config.get("source_role"):
                from geoevo.v3_batch10_protocol import source_stage_decision

                result["decision"] = source_stage_decision(config, pairs, host)
            else:
                result["decision"] = "source_gate_passed" if source.development_gate(pairs, host) else "source_gate_failed"
    elif config["role"] == "sampling-source":
        result.update(adapter.score_source(config, rows))
        if not pending and not states["not_started"]:
            result["decision"] = adapter.source_decision(config, result)
    elif config["role"] in ("target", "sampling-target") and command_record is None:
        hidden = {"compliant", "failed", "violation"}
        result["states"] = {**{key: value for key, value in states.items() if key not in hidden},
                            "terminal": sum(states[key] for key in hidden)}
        result["rows"] = [{"assignment": row["assignment"],
                           "disposition": "terminal" if row["disposition"] in hidden else row["disposition"]}
                          for row in rows]
        result["physical"] = None
    elif not pending:
        result["decision"] = adapter.stage_decision(config, rows)
        if summary := getattr(adapter, "stage_summary", None):
            result["evaluation"] = summary(config, rows)
    return reconcile_reference(config, result)


def dispatch(root):
    """Submit the next native wave exactly once through the normal worker."""
    with _stage_lock(root.parent):
        _, _, _, _, active = ancestry(root.parent)
        config = _verified_config(root)
        if active != root or not native_successor._authorized(root, config):
            raise ValueError("Use the current authorized registration")
        for name in config["modules"]:
            if Path(import_module(name).__file__).read_bytes() != (root / "frozen-source" / f"{name}.py").read_bytes():
                raise ValueError(f"Dispatch requires the original frozen source for {name}")
        for role, code in config.get("frozen_programs", {}).items():
            if (root / "programs" / f"{role}.py").read_text(encoding="utf-8") != code:
                raise ValueError(f"The executable program differs from the approved source for {role}")
        retainer_qualification._reconcile_originals(root, config, config["requests"])
        current = report(root)
        if any(current["states"][key] for key in ("inflight", "unresolved")):
            raise ValueError("Reconcile original identities before more dispatch")
        if current["decision"] != "pending":
            return current
        adapter = import_module(config["adapter"])
        pending = [row["assignment"] for row in current["rows"] if row["disposition"] == "not_started"]
        next_wave = getattr(adapter, "next_wave", lambda _config, _rows, unstarted: unstarted)
        wave = next_wave(config, current["rows"], pending)[:config["workers"]]
        if wave:
            os.environ.pop("EGL_PLATFORM", None)
            os.environ.update(config["backend_environment"])
            open_budget.check_seeds(root, [row["seed"] for row in wave])
            open_budget.admit(root, config["partition"], [retainer_qualification._case(root, row) for row in wave])
            jobs = [(experiments.ExperimentRequest.from_dict(row),
                     retainer_qualification._program_path(root, row).read_text()) for row in wave]
            experiments.collect_pairs(jobs, root / config["partition"], workers=config["workers"],
                                      worker_module=config["worker"])
        return report(root)


def settle(root):
    """Close a terminal registration and release its unused reservation."""
    with _stage_lock(root.parent):
        config = _verified_config(root)
        result = report(root)
        closed = native_successor._closure(root, config, result)
        freeze_json(root / "report.json", result)
        freeze_json(root / "budget.json", closed)
    return closed


def frozen_report(root):
    """Independently reproduce the registered report using its archived dependency bytes."""
    config = read(root / "registration.json")
    child = """
import json
import sys
from pathlib import Path
from geoevo import evaluation
evaluation._REPO = Path(sys.argv[1])
from geoevo.v3_batch10_study import report
print(json.dumps(report(Path(sys.argv[2])), ensure_ascii=False))
"""
    with snapshot_sources(REPO, root / "frozen-source", config["modules"]) as snapshot:
        env = native_successor._snapshot_environment(snapshot)
        proc = subprocess.run(
            [sys.executable, "-P", "-c", child, str(REPO), str(root)],
            env=env, capture_output=True, text=True, check=False,
        )
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or proc.stdout.strip())
    result = reconcile_reference(config, json.loads(proc.stdout))
    if (root / "budget.json").is_file() and (result != read(root / "report.json")
            or native_successor._closure(root, config, result) != read(root / "budget.json")):
        raise ValueError("Independent native readback differs from the closed report or budget")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "authorize", "dispatch", "report", "settle", "frozen-report"))
    args = parser.parse_args()
    root = args.archive.resolve()
    functions = {"authorize": authorize, "dispatch": dispatch, "report": report,
                 "settle": settle, "frozen-report": frozen_report}
    result = prepare(root.parent, root.name) if args.action == "prepare" else functions[args.action](root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
