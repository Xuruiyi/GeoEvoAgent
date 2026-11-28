"""Read and recompute learning-donor evidence without dispatching requests."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from geoevo import frozen_capability, frozen_retainer, frozen_selection, gate_access_f
from geoevo.frozen_run import snapshot_sources
from geoevo.h3_archive_evidence import CONTEXT, EVIDENCE_ERRORS, Native, compare_actions
from geoevo.m3_report import read
from geoevo.task_intake import verify_native_result

REPO = frozen_capability.REPO
BATCH = REPO / "outputs/d0-donor-admission"
PARENT = "outputs/retainer-capability-delivery/budget.json"
V6 = frozen_capability.V6
M2 = frozen_capability.M2
RETAINER = frozen_capability.RETAINER_SELECTION / "retainer"
GRADE = "historical_native_archive"
_CATALOG = {
    ("B1", "A", "routed-B1-A-q-B1-A-u"): (
        "slider-button",
        "open_press",
        "slider-spring-button-v6",
        "outputs/frozen-capability-delivery/physical/v6_known",
        None,
    ),
    ("M2", "initial", "parent-1"): (
        "slider",
        "open_clear",
        "slider-rgbd-v1",
        "outputs/frozen-capability-delivery/physical/m2_known",
        None,
    ),
    ("H3-retainer", "handwritten", "retainer-public-v4-empty-feedback"): (
        "retainer",
        "unload_carrier_pick_place",
        "sliding-retainer-pick-place-v1",
        "outputs/retainer-capability-delivery",
        "known-retained",
    ),
}


def relative(path: Path) -> str:
    return str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def settle(registration=None):
    """Read the last closed parent and reconcile every zero-consumption resource."""
    registration = registration or read(BATCH / "candidates.json")
    parent = read(REPO / PARENT)
    remain = registration["opening_balance"]
    if (
        registration["parent_budget"] != PARENT
        or parent["status"] != "closed"
        or parent["project_remaining"] != remain
        or parent["project_remaining_uncommitted"] != remain
        or any(
            parent[key]
            for key in (
                "inflight_attempts",
                "unresolved_attempts",
                "facility_recovery_pending",
                "closure_blockers",
            )
        )
        or any(parent["unresolved_upper"].values())
    ):
        raise ValueError("Opening balance or pending exposure differs from the registered parent")
    usage = dict.fromkeys((*remain, "probes", "real_robot_runs", "new_paid_services"), 0)
    return {
        "id": "d0-donor-admission",
        "status": "closed",
        "parent_budget": PARENT,
        "checkpoint": "checkpoint.md",
        "limits": usage,
        "new_usage": usage,
        "project_remaining_at_start": remain,
        "project_remaining": remain,
        "project_remaining_uncommitted": remain,
        "inflight_attempts": 0,
        "unresolved_attempts": 0,
        "facility_recovery_pending": 0,
        "unresolved_upper": dict.fromkeys(remain, 0),
        "physical_launches": 0,
        "physical_native_resets": 0,
        "experiment_actor_entries": 0,
        "experimental_usage": {"input": 0, "output": 0},
        "probes": 0,
        "real_robot_runs": 0,
        "new_paid_services": 0,
        "sealed": ["formal-v6-eight", "formal-M3/M4", "D0"],
    }


def counts(cells):
    """Count planned cells and unique native cost through repeated archive indices."""
    by_id = {}
    for cell in cells:
        if run_id := cell.get("run_id"):
            if run_id in by_id and by_id[run_id]["run"] != cell["run"]:
                raise ValueError(f"Conflicting native paths for {run_id}")
            by_id.setdefault(run_id, cell)
    return {
        "planned": len(cells),
        "states": dict(Counter(cell["state"] for cell in cells)),
        "unique_native_runs": len(by_id),
        "unique_native_states": dict(Counter(cell["state"] for cell in by_id.values())),
        "repeated_native_indexes": sum(bool(cell.get("run_id")) for cell in cells) - len(by_id),
        "unique_native_cost": {
            key: round(sum(cell.get(key, 0) for cell in by_id.values()), 6)
            for key in ("steps", "public_calls", "simulator_s", "wall_s")
        },
    }


def _restore_v6():
    config = read(V6 / "registration.json")
    with snapshot_sources(REPO, V6 / "task-sources", config["task_sources"]) as snapshot:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(snapshot), str(REPO / "src")))}
        child = """import json
from geoevo.donor_v6 import rebuild
print(json.dumps(rebuild(("B1", "B2", "B3"))))
"""
        result = subprocess.run(
            [sys.executable, "-P", "-B", "-c", child],
            cwd=REPO,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(result.stdout)


def _public(key):
    task, goal, api, host, request = _CATALOG[key]
    loaded = frozen_capability.load(frozen_capability.lookup(task, goal, api, version=key[2]))
    result = frozen_capability.read_result(loaded, REPO / host, request_id=request)
    receipt = Path(result["receipt_path"])
    row = read(receipt)
    return {
        "program_bytes_verified": True,
        "program": relative(loaded.source_path),
        "api": api,
        "goal": goal,
        "successor": loaded.capability.successor,
        "scoring": loaded.capability.scoring,
        "request_id": request or result["slot"],
        "request": relative(receipt.with_name("request.json")),
        "receipt": relative(receipt),
        "run": relative(Path(result["native_run"])),
        "run_id": row["run_id"],
        "task_success": row["task_success"],
        "steps": row["steps_executed"],
        "public_calls": row["tool_calls"],
        "host_score": relative(Path(result["host_evaluation_file"])),
        "original_request": relative(loaded.original_request),
        "original_host_budget": (
            PARENT if request else "outputs/frozen-capability-delivery/budget.json"
        ),
    }


def _cell(receipt: Path):
    row = read(receipt)
    native = verify_native_result(receipt, row)
    return {
        "slot": row["slot"],
        "partition": row["partition"],
        "seed": row["seed"],
        "condition": row["condition"],
        "state": (
            "success"
            if row["task_success"] and row["program_ok"] and not row["constraints"]
            else "valid_failure"
        ),
        "request": relative(receipt.with_name("request.json")),
        "receipt": relative(receipt),
        "program": relative(receipt.with_name("program.py")),
        "run": relative(Path(native["native_run"])),
        "run_id": row["run_id"],
        "host_terminal": relative(Path(native["host_evaluation_file"])),
        "actual_q_u": [row["actual_q"], row["actual_u"]],
        "steps": row["steps_executed"],
        "public_calls": row["tool_calls"],
        "simulator_s": row["simulator_duration_s"],
        "wall_s": row["wall_s"],
        "failure_reason": row["failure_reason"],
        "constraints": row["constraints"],
    }


def _m2_native(cell):
    # This archived worker predates the NPZ entry format. Use its public
    # reset and pre-Q readbacks and the actual pre-Q action prefix.
    run, receipt = REPO / cell["run"], REPO / cell["receipt"]
    pair = read(run / "pair.json")
    steps = [json.loads(line) for line in (run / "episode/steps.jsonl").read_text().splitlines()]
    before = pair["public_samples"]["before_q"]
    prefix = [step["action"] for step in steps if step["simulator_time_s"] <= before["timestamp_s"]]
    entry = {"reset": read(run / "episode/reset.json"), "before_q": before, "prefix": prefix}
    return Native(
        read(receipt), pair, run, receipt, (REPO / cell["program"]).read_bytes(), steps, entry
    )


def _m2():
    with tempfile.TemporaryDirectory(prefix="geoevo-donor-m2-") as folder:
        rebuilt = frozen_selection.rebuild_m2(Path(folder))
    common = [_cell(REPO / item["required_files"][2]) for item in rebuilt["development"][:4]]
    development = [_cell(REPO / item["required_files"][2]) for item in rebuilt["development"][4:]]
    independent = [_cell(REPO / item["required_files"][2]) for item in rebuilt["independent"]]
    first = sorted(
        common,
        key=lambda item: (bool(item["constraints"]), item["state"] != "success", item["steps"]),
    )
    if first[0]["actual_q_u"] != ["empty", "full"]:
        raise ValueError("M2 strongest initial path differs from the admitted parent")
    comparisons = {}
    proposal = {
        "origin": relative(M2 / "actor-dispatch/origin.json"),
        "dispatch_receipt": relative(M2 / "actor-delegation/receipt.json"),
        "prompt": relative(M2 / "actor-prompt.txt"),
        "response": relative(M2 / "actor-dispatch/response.json"),
        "source": relative(M2 / "actor-candidates/candidate.py"),
        "previously_visible_receipts": [cell["receipt"] for cell in common],
        "metered_usage": read(M2 / "actor-dispatch/origin.json")["usage_tokens"],
    }
    for stage in ("selection", "regression"):
        old, new = [
            next(cell for cell in independent if cell["slot"] == f"{stage}-{version}")
            for version in ("parent-1", "candidate-1")
        ]
        try:
            left, right = map(_m2_native, (old, new))
            checks = {
                "assignment_and_limits": all(left.row[name] == right.row[name] for name in CONTEXT),
                "public_reset_and_before_q_summary": left.entry == right.entry,
                "actual_source_controls": old["actual_q_u"] == ["empty", "full"]
                and new["actual_q_u"] == ["empty", "actor-1"],
                "public_api_and_goal": left.pair["public_task_context"]
                == right.pair["public_task_context"],
                "native_initial": left.pair["host_evaluation"]["initial"]
                == right.pair["host_evaluation"]["initial"],
                "independent_resets": old["run_id"] != new["run_id"],
            }
            matched = all(checks.values())
            reason = None if matched else "Entry or request mismatch"
        except EVIDENCE_ERRORS as error:
            checks, matched, reason = {}, False, str(error)
        comparisons[stage] = {
            "planned": 1,
            "matched": int(matched),
            "initial_receipt": old["receipt"],
            "candidate_receipt": new["receipt"],
            "checks": checks,
            "reason": reason,
            "delta_candidate_minus_initial": new["steps"] - old["steps"] if matched else None,
            "actions": compare_actions(left, right) if matched else None,
            "entry_evidence_scope": "archived public summaries, calibration and prefix actions",
        }
    comparisons["frozen_evaluation"] = {
        "planned": 1,
        "matched": 0,
        "required_complete_path": ["empty", "actor-1"],
        "reason": "Original evaluation assigned exclusively to parent-1",
    }
    final = _cell(M2 / "final-test/fresh-instance/receipt.json")
    alias = REPO / "outputs/m2/pilot-v1"
    aliases = []
    for cell in [*common, *development, *independent, final]:
        original = alias / (REPO / cell["receipt"]).relative_to(M2)
        if original.is_file() and read(original)["run_id"] == cell["run_id"]:
            aliases.append(
                {
                    "receipt": relative(original),
                    "run_id": cell["run_id"],
                    "canonical_receipt": cell["receipt"],
                }
            )
    return {
        "source_ranking": first,
        "development": {"initial": common, "actor": development},
        "independent": independent,
        "frozen_evaluation": [final],
        "original_index_aliases": aliases,
        "proposal": proposal,
        "decisions": rebuilt["decision"],
        "decision": relative(M2 / "decision.json"),
        "runtime": relative(M2 / "frozen/runtime.json"),
        "initial_complete": comparisons,
    }


def _retainer():
    with tempfile.TemporaryDirectory(prefix="geoevo-donor-retainer-") as folder:
        scratch = Path(folder)
        frozen_retainer.rebuild(scratch)
        decision = read(scratch / "decision.json")
        frozen_retainer.verify_confirmation(scratch)
        confirmation = read(scratch / "confirmation.json")
    if decision != read(RETAINER / "decision.json") or confirmation != read(
        RETAINER / "confirmation.json"
    ):
        raise ValueError("Rebuilt retainer choice or independent confirmation differs")
    source = decision["source_selection"]
    root = REPO / source["source_root"]
    development = [_cell(root / cell["raw_receipt"]) for cell in source["cells"]]
    deployments = [
        _cell(REPO / value["receipt"])
        for pair in confirmation["pairs"]
        for value in pair["members"].values()
    ]
    host = REPO / "outputs/retainer-capability-delivery"
    requests = read(host / "host-requests.json")["requests"]
    host_cells = [_cell(host / "physical" / key / "receipt.json") for key in requests]
    return {
        "proposals": [],
        "provenance": decision["provenance"],
        "program": decision["archive_program"],
        "decision": relative(RETAINER / "decision.json"),
        "runtime": decision["runtime_manifest"],
        "scoring": decision["scorer"],
        "source_registration": source["source_registration"],
        "source_ranking": source["rankings"],
        "partitions": {
            "development": development,
            "confirmation": deployments,
            "host_requests": host_cells,
        },
        "initial_complete": {
            "route": ["empty", "feedback"],
            "scope": "fixed handwritten feedback",
            "same_frozen_program": True,
            "shared_confirmation_paths": 16,
            "historical_development_reference": "outputs/framework-integration-pilot/task-intake/retainer.json",
            "fixed_feedback_diagnostic": relative(RETAINER / "confirmation.json"),
            "mean_saved_against_short_release_same_u": confirmation["mean_saved_steps"],
        },
    }


def historical_f():
    """Recompute all twelve F pairs from the native score, entry and action streams."""
    archive = REPO / gate_access_f.DEFAULT_ROOT
    registration = read(archive / "registration.json")
    gate_access_f._assert_worker_dependencies(REPO / registration["same_layouts_as"], V6)
    result = gate_access_f.review(archive)
    if (registration["q"], registration["u"]) != ("nudge", "waypoints"):
        raise ValueError("F does not use the registered strongest initial complete path")
    for pair in result["new_and_archive_pairs"]:
        pair["kind"] = "initial_complete" if pair["ref_q"] == "nudge" else "fixed_u_diagnostic"
    result["registration"] = relative(archive / "registration.json")
    result["score_inputs"] = {
        "legacy": relative(V6 / "task-sources/geoevo.m3_task.py"),
        "physical_constraint": relative(archive / "frozen-source/decision_window_b3_score.py"),
    }
    result["parent_budget"] = "outputs/gate-access-program/budget.json"
    old_program = V6 / "blocks/B3/A/frozen/program.py"
    seen_program = REPO / registration["same_layouts_as"] / "frozen-source/nudge.py"
    result["donor_source_matches_frozen"] = old_program.read_bytes() == seen_program.read_bytes()
    return result


def _v6_candidate(record, archive):
    block, arm, version = (record[key] for key in ("block", "arm", "version"))
    block_data = archive[block]
    arm_data = block_data["arms"][arm]
    if "missing" in arm_data:
        return {**arm_data, "program_check": "missing", "learning_source": "unverified"}
    if record["family"] == "v6":
        if arm_data["decision_value"]["version"] != version:
            raise ValueError(f"Version differs from the locked registry: {block}/{arm}/{version}")
        return {
            **arm_data,
            "program_check": "verified_frozen_program",
            "learning_source": "real_actor_free_program" if arm == "C" else "real_actor_components",
            "strongest_initial": block_data["opening"],
            "fixed_u_index": f"{block}/fixed_u" if arm == "A" else None,
            "method_comparison": f"{block}/three_arm",
            "f_seen_pair_index": "f" if (block, arm) == ("B3", "A") else None,
        }
    proposal = next(item for item in arm_data["proposals"] if item["slot"] == version)
    slots = set(proposal["development_slots"])
    development = [
        cell
        for cell in arm_data["partitions"]["development"]
        if cell["slot"] in slots or version in cell["planned_q_u"]
    ]
    check = "verified_complete_proposal" if arm == "C" else "verified_fragment"
    if development and all(
        cell["state"] == "valid_failure" and cell["steps"] == 0 for cell in development
    ):
        check = "source_verified_rejected_by_host"
    return {
        "program": proposal["source"],
        "proposals": [proposal],
        "decision": arm_data["decision"],
        "program_check": check,
        "learning_source": "real_actor",
        "partitions": {"development": development},
        "used_in_finalist": version in arm_data["used"].values() and arm != "C",
        "initial_complete": {
            "state": "development_only",
            "pairs": [
                pair
                for pair in arm_data["initial_complete"]["development"]["pairs"]
                if pair["slot"] in {cell["slot"] for cell in development}
            ],
        },
    }


def _m2_candidate(record, archive):
    v = record["version"]
    independent = [
        cell
        for cell in archive["independent"]
        if cell["slot"].endswith("parent-1" if v == "parent-1" else "candidate-1")
    ]
    partitions = {c["partition"]: [c] for c in independent}
    if v == "parent-1":
        partitions.update(
            development=archive["development"]["initial"], final_test=archive["frozen_evaluation"]
        )
        program = relative(M2 / "frozen/program.py")
        check, learning = "verified_frozen_program", "initial_pool"
        proposals = []
    else:
        partitions["development"] = archive["development"]["actor"]
        program = (
            archive["proposal"]["source"]
            if v == "actor-1"
            else partitions["selection"][0]["program"]
        )
        check = "verified_fragment" if v == "actor-1" else "verified_complete_unpromoted"
        learning, proposals = "real_actor", [archive["proposal"]]
    return {
        "partitions": partitions,
        "program": program,
        "program_check": check,
        "learning_source": learning,
        "proposals": proposals,
        "initial_complete": archive["initial_complete"],
        "runtime": archive["runtime"],
        "decision": archive["decision"],
        "decision_value": archive["decisions"],
    }


def audit():
    """Rebuild the candidate index from the original sources, assignments and receipts."""
    registration = read(BATCH / "candidates.json")
    settle(registration)
    v6 = _restore_v6()
    families = {}
    for name, reader in (("m2", _m2), ("retainer", _retainer)):
        try:
            families[name] = reader()
        except EVIDENCE_ERRORS as error:
            families[name] = {"missing": str(error)}
    records = []
    for record in registration["candidates"]:
        block, arm, version, family = (record[key] for key in ("block", "arm", "version", "family"))
        key = (block, arm, version)
        try:
            if family.startswith("v6"):
                evidence = _v6_candidate(record, v6)
            elif family in families and "missing" in families[family]:
                evidence = {
                    "program_check": "missing",
                    "learning_source": "unverified",
                    **families[family],
                }
            elif family == "m2":
                evidence = _m2_candidate(record, families["m2"])
            elif family == "retainer":
                evidence = {
                    **families["retainer"],
                    "program_check": "verified_frozen_program",
                    "learning_source": "handwritten_feedback",
                }
            else:
                disposition = "outputs/framework-integration-pilot/disposition.json"
                evidence = {
                    "program_check": "unstarted",
                    "learning_source": "no_actor_entry",
                    "decision": disposition,
                    "partitions": {},
                    "decision_value": read(REPO / disposition),
                }
            if key in _CATALOG:
                evidence["accepted_host"] = _public(key)
        except EVIDENCE_ERRORS as error:
            evidence = {
                "program_check": "missing",
                "learning_source": "unverified",
                "missing": str(error),
            }
        records.append({**record, **evidence, "parent_budget": PARENT})
    cells = [
        cell
        for record in records
        if record["family"] != "v6_proposal"
        for rows in record.get("partitions", {}).values()
        for cell in rows
    ]
    v6_cells = [cell for block in v6.values() for cell in block["common"]]
    v6_cells += [
        cell
        for record in records
        if record["family"] == "v6"
        for rows in record.get("partitions", {}).values()
        for cell in rows
    ]
    return {
        "evidence_grade": GRADE,
        "registration": relative(BATCH / "candidates.json"),
        "parent_budget": PARENT,
        "candidates": records,
        "historical_slot_index": counts(cells),
        "v6": {k: {n: v for n, v in value.items() if n != "arms"} for k, value in v6.items()},
        "v6_unique_accounting": counts(v6_cells),
        "other_archives": families,
        "f": historical_f(),
    }


def candidate(block, arm, version, *, partition=None, index=None):
    """Select a candidate by its historical identity, optionally projecting a partition."""
    index = index if index is not None else read(BATCH / "evidence.json")
    matches = [
        row
        for row in index["candidates"]
        if (row["block"], row["arm"], row["version"]) == (block, arm, version)
    ]
    if len(matches) != 1:
        raise ValueError(f"Unregistered or ambiguous candidate identity: {block}/{arm}/{version}")
    result = matches[0].copy()
    if partition is not None:
        partitions = result.pop("partitions", {})
        exact = [
            cell for rows in partitions.values() for cell in rows if cell["partition"] == partition
        ]
        cells = partitions.get(partition, exact)
        if not cells:
            result["partition_result"] = {
                "state": "missing",
                "reason": result.get("missing")
                or f"No archived {partition} assignment for this identity",
                "available_partitions": sorted(
                    set(partitions)
                    | {cell["partition"] for rows in partitions.values() for cell in rows}
                ),
            }
        else:
            result["partition_result"] = {"state": "archived", "cells": cells, **counts(cells)}
        result["partition"] = partition
    return result


def read_artifacts(record):
    """Read the original text, actor responses and host receipts referenced by a candidate."""
    cells = record.get("partition_result", {}).get("cells")
    if cells is None:
        cells = [cell for rows in record.get("partitions", {}).values() for cell in rows]
    paths = {cell["receipt"] for cell in cells if cell["state"] != "missing"}
    if "accepted_host" in record and "partition" not in record:
        paths.add(record["accepted_host"]["receipt"])
    program = record.get("program")
    return {
        "program": (REPO / program).read_text() if program else None,
        "proposals": [
            {
                "prompt_path": p["prompt"],
                "response_path": p["response"],
                "prompt": (REPO / p["prompt"]).read_text(),
                "response": read(REPO / p["response"]),
            }
            for p in record.get("proposals", [])
        ],
        "host_receipts": {name: read(REPO / name) for name in sorted(paths)},
    }


def main():
    from geoevo import d0_preflight

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("audit", "f", "balance"):
        sub.add_parser(action)
    for action in ("show", "preflight"):
        command = sub.add_parser(action)
        command.add_argument("--block", required=True)
        command.add_argument("--arm", required=True)
        command.add_argument("--version", required=True)
        if action == "show":
            command.add_argument("--partition")
            command.add_argument("--include-artifacts", action="store_true")
        else:
            command.add_argument("--factor", choices=d0_preflight.FACTORS)
    sub.add_parser("preflight-all")
    fixture = sub.add_parser("fixture")
    fixture.add_argument("directory", type=Path)
    fixture.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "audit":
            value = audit()
        elif args.action == "f":
            value = historical_f()
        elif args.action == "balance":
            value = settle()
        elif args.action == "fixture":
            value = d0_preflight.fixture(args.directory, plan_only=args.plan_only)
        elif args.action == "preflight-all":
            value = d0_preflight.all_candidates()
        elif args.action == "preflight":
            value = d0_preflight.preflight(
                candidate(args.block, args.arm, args.version),
                factor=args.factor,
            )
        else:
            value = candidate(args.block, args.arm, args.version, partition=args.partition)
            if args.include_artifacts:
                value["original_artifacts"] = read_artifacts(value)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        parser.exit(2, detail.rstrip() + "\n")
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
