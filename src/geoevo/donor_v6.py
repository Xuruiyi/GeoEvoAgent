"""Read the v6 source and selection panels under their original coordinator."""

from __future__ import annotations

import ast
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

from geoevo import evaluation, m3_compare
from geoevo.capabilities import Route
from geoevo.frozen_selection import REPOSITORY, V6_ARCHIVE
from geoevo.h3_archive_evidence import (
    EVIDENCE_ERRORS,
    compare_actions,
    load_native,
    matching_fields,
)
from geoevo.h3_archive_v6 import _endpoint, _frozen_policy, _logical_runtime, analyze
from geoevo.m3_report import read
from geoevo.task_intake import verify_native_result

ARCHIVE = REPOSITORY / V6_ARCHIVE
COMPARISON = Path("outputs/h3-archive-comparison")


def path(item: Path) -> str:
    return str(item.relative_to(REPOSITORY) if item.is_relative_to(REPOSITORY) else item)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def _actual_execution(native):
    row = native.row
    if row["q"] != "free":
        return _logical_runtime(native)
    result = read(native.run / "source/program-result.json")["result"]
    return all(
        result.get(f"{phase}_started") is row[f"{phase}_started"]
        and row[f"actual_{phase}"] == (row[phase] if row[f"{phase}_started"] else None)
        for phase in ("q", "u")
    )


def panel(directory, cases, minimum, nominal):
    """Keep the original assignments, including static and effective failures."""
    rows, cells, native = [], [], {}
    for item, source in cases:
        folder = directory / item.slot
        receipt = folder / "receipt.json"
        base = {
            "slot": item.slot,
            "seed": item.seed,
            "condition": item.condition,
            "partition": item.partition,
            "planned_q_u": [item.q, item.u],
            "request": path(folder / "request.json"),
            "receipt": path(receipt),
        }
        try:
            row = read(receipt)
            require(read(folder / "request.json") == asdict(item), f"Assignment differs: {folder}")
            if source is None:
                require(
                    row["status"] == "actor_candidate_unavailable" and not row["run_dir"],
                    f"Unexpected execution of unavailable source: {folder}",
                )
                cell = {**base, "state": "unstarted", "reason": row["status"]}
            else:
                require(
                    (folder / "program.py").read_bytes() == source.encode(),
                    f"Submitted source differs: {folder}",
                )
                require(row["worker_module"] == "geoevo.m3_task", f"Wrong host worker: {folder}")
                if row["termination_reason"] == "program_error" and row["steps_executed"] == 0:
                    run_path = Path(verify_native_result(receipt, row)["native_run"])
                    outcome = read(run_path / "outcome.json")
                    result = read(run_path / "source/program-result.json")
                    require(
                        result["error"] == outcome["error"]
                        and result["result"] is None
                        and not result["ok"]
                        and not row["task_success"]
                        and not (run_path / "episode/steps.jsonl").read_bytes(),
                        f"Invalid native record of zero-step program failure: {folder}",
                    )
                    terminal = None
                else:
                    result = load_native(folder)
                    require(_actual_execution(result), f"Actual Q/U differs: {folder}")
                    terminal = _endpoint(result, minimum, nominal)
                    run_path = result.run
                    native[item.slot] = result
                run = read(run_path / "run.json")
                cell = {
                    **base,
                    "run": path(run_path),
                    "run_id": row["run_id"],
                    "program": path(folder / "program.py"),
                    "host_terminal": path(run_path / "pair.json"),
                    "state": "success"
                    if m3_compare._ok(row) and not row["constraints"]
                    else "valid_failure",
                    "actual_q_u": [row["actual_q"], row["actual_u"]],
                    "failure_reason": row["failure_reason"],
                    "constraints": row["constraints"],
                    "steps": row["steps_executed"],
                    "public_calls": row["tool_calls"],
                    "simulator_s": row["simulator_duration_s"],
                    "wall_s": row["wall_s"],
                    "legacy_endpoint": terminal,
                    "started_at": run["started_at"],
                    "finished_at": run["finished_at"],
                }
            rows.append(row)
        except EVIDENCE_ERRORS as error:
            cell = {**base, "state": "missing", "reason": str(error)}
        cells.append(cell)
    return rows, cells, native


def _time(value):
    return datetime.fromisoformat(value)


def _actor(root, scratch, config, task, block, arm, stage, public, rows, qs, us, previous=None):
    kind = m3_compare.STAGES[arm][stage]
    slot = f"{block}-{arm}-{kind}"
    original = root / "actors" / slot
    shutil.copytree(original, scratch / "actors" / slot)
    effective, source = m3_compare._proposal(
        scratch,
        config,
        task,
        block,
        arm,
        stage,
        public,
        rows,
        qs,
        us,
        previous=previous,
    )
    receipt, dispatch = (read(original / name) for name in ("receipt.json", "dispatch.json"))
    require(
        receipt["status"] == "completed"
        and receipt["backend"] == "codex exec"
        and receipt["requested_calls"]
        == receipt["entered_calls"]
        == receipt["completed_calls"]
        == 1
        and dispatch["slot"] == dispatch["submission"] == slot
        and read(original / "isolation.json")["valid"] is True
        and (effective / "prompt.txt").read_bytes()
        == (original / "submitted-prompt.txt").read_bytes()
        and read(effective / "candidate.json") == read(original / "candidate.json"),
        f"Actor provenance differs: {original}",
    )
    require(
        source is None or source.encode() == (original / "candidate.py").read_bytes(),
        f"Actor source differs: {original}",
    )
    return source, {
        "slot": slot,
        "kind": kind,
        "compiled": source is not None,
        "dispatch_id": receipt["dispatch"],
        "started_at": receipt["started_at_utc"],
        "receipt_wall_s": receipt["wall_s"],
        "usage": receipt["usage"],
        **{
            key: path(original / name)
            for key, name in {
                "prompt": "submitted-prompt.txt",
                "response": "response.json",
                "receipt": "receipt.json",
                "dispatch": "dispatch.json",
                "candidate": "candidate.json",
                "isolation": "isolation.json",
            }.items()
        },
        "source": path(original / "candidate.py") if source is not None else None,
    }


def _ordered(proposal, prior, executed):
    proposed = _time(proposal["started_at"])
    require(
        all(_time(cell["finished_at"]) < proposed for cell in prior if "run_id" in cell),
        f"Source results postdate {proposal['slot']}",
    )
    require(
        all(proposed < _time(cell["started_at"]) for cell in executed if "run_id" in cell),
        f"Execution predates {proposal['slot']}",
    )


def _pair(initial, candidate):
    checks = matching_fields(initial, candidate)
    checks["api_and_legacy_score"] = (
        initial.row["version"].startswith("common") or initial.row["partition"] != "development"
    ) and initial.row["worker_module"] == candidate.row["worker_module"] == "geoevo.m3_task"
    checks["independent_resets"] = initial.row["run_id"] != candidate.row["run_id"]
    paths = {"initial_receipt": path(initial.receipt), "candidate_receipt": path(candidate.receipt)}
    if not all(checks.values()):
        return {**paths, "state": "missing", "reason": "mismatch", "checks": checks}
    return {
        **paths,
        "state": "matched",
        "checks": checks,
        "delta_candidate_minus_initial": candidate.row["steps_executed"]
        - initial.row["steps_executed"],
        "complete_success": [m3_compare._ok(item.row) for item in (initial, candidate)],
        "constraints": [item.row["constraints"] for item in (initial, candidate)],
        **compare_actions(initial, candidate),
    }


def _initial(common, qs, us):
    ranks = []
    for q in qs:
        for u in us:
            rows = [row for row in common if (row["q"], row["u"]) == (q, u)]
            ranks.append({"q": q, "u": u, **m3_compare._aggregate(rows)})
    ranked = sorted(ranks, key=m3_compare._aggregate_key)
    return {
        "route": [ranked[0]["q"], ranked[0]["u"]],
        "source_table_rank": ranked,
        "rule": "minimize group violation rate, maximize group complete success, then minimize group-mean steps",
    }


def _against_initial(strong, index, cells):
    results = []
    for cell, candidate in cells:
        key = (cell["seed"], cell["condition"], cell["partition"], cell["slot"])
        expected = {
            "slot": cell["slot"],
            "seed": key[0],
            "condition": key[1],
            "required_complete_path": strong,
            "candidate_receipt": cell["receipt"],
        }
        if candidate is not None and key[:3] in index:
            results.append({**expected, **_pair(index[key[:3]], candidate)})
        else:
            reason = (
                (cell.get("reason") or cell.get("failure_reason")) if candidate is None else None
            )
            results.append(
                {
                    **expected,
                    "state": "missing",
                    "reason": reason or "No native initial complete path in this registered cell",
                }
            )
    observed = sum(row["state"] == "matched" for row in results)
    return {
        "planned": len(results),
        "matched": observed,
        "missing": len(results) - observed,
        "pairs": results,
    }


def _independent(
    root,
    directory,
    definition,
    finalist,
    source,
    parent,
    parent_source,
    parent_route,
    config,
    task,
    bounds,
    target,
):
    parent_rows, parent_cells, parent_native = parent
    chosen, cells, native = panel(
        directory / "selection",
        m3_compare._full_cases(
            config,
            task,
            definition,
            "selection",
            finalist["version"],
            source,
            finalist.get("route"),
        ),
        *bounds,
    )
    require(len(chosen) == len(parent_rows) == len(cells), f"Missing selection: {directory}")
    pairs = [_pair(parent_native[slot], row) for slot, row in native.items()]
    require(
        all(row["state"] == "matched" for row in pairs), f"Selection entry differs: {directory}"
    )
    parent_score, score = map(m3_compare._aggregate, (parent_rows, chosen))
    accepted = (
        all(m3_compare._verified(row) for row in chosen)
        and all(
            not m3_compare._ok(old) or m3_compare._ok(new)
            for old, new in zip(parent_rows, chosen, strict=True)
        )
        and all(
            bool(new["constraints"]) <= bool(old["constraints"])
            for old, new in zip(parent_rows, chosen, strict=True)
        )
        and m3_compare._aggregate_key(score) < m3_compare._aggregate_key(parent_score)
    )
    rebuilt = {
        "accepted_finalist": accepted,
        "version": finalist["version"] if accepted else "common-parent",
        "route": finalist.get("route") if accepted else parent_route,
        "selection": {"common_parent": parent_score, "finalist": score},
        "selection_receipts": {
            key: [str((REPOSITORY / cell["receipt"]).relative_to(root)) for cell in values]
            for key, values in (("common_parent", parent_cells), ("finalist", cells))
        },
    }
    frozen = directory / "frozen"
    require(rebuilt == read(frozen / "manifest.json"), f"Frozen decision differs: {frozen}")
    compiled = source if accepted else parent_source
    require(
        compiled.encode() == (frozen / "program.py").read_bytes(),
        f"Frozen source differs: {frozen}",
    )
    (target / "decision.json").write_text(json.dumps(rebuilt))
    (target / "program.py").write_text(compiled)
    return cells, native, pairs


def _confirm(root, directory, definition, config, task, bounds, target):
    # Read the sealed-in-scratch decision back before inspecting confirmation receipts.
    decision = read(target / "decision.json")
    source = (target / "program.py").read_text()
    rows, cells, native = panel(
        directory / "confirmation",
        m3_compare._full_cases(
            config,
            task,
            definition,
            "confirmation",
            decision["version"],
            source,
            decision["route"],
        ),
        *bounds,
    )
    require(len(rows) == len(cells), f"Missing confirmation: {directory}")
    original = read(directory.parent / "confirm.json")["arms"][directory.name]
    rebuilt = {
        **m3_compare._aggregate(rows),
        "version": decision["version"],
        "verified": sum(m3_compare._verified(row) for row in rows),
        "receipts": [str((REPOSITORY / cell["receipt"]).relative_to(root)) for cell in cells],
    }
    require(rebuilt == original, f"Confirmation differs: {directory}")
    return decision, cells, native


def _used_by(route, source, first, second):
    if route is not None:
        return {"q": route["q"], "u": route["low"], "high_u": route["high"]}
    calls = {
        node.func.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    return {
        "complete_policy": first,
        "invokes_common_policy": "common_policy" in calls,
        "invokes_previous_policy": "previous_policy" in calls,
        "alternative": second,
    }


def _rebuild_arm(
    root,
    folder,
    scratch,
    block,
    arm,
    config,
    task,
    bounds,
    common,
    parent,
    parent_source,
    parent_route,
    initial,
):
    definition = config["blocks"][block]
    shared, shared_cells, shared_native = common
    qs, us = m3_compare._initial_qs(config, task), task.INITIAL_US
    shared_public = m3_compare._public_rows(folder / "shared/development", shared)
    directory = folder / arm
    stages = m3_compare.STAGES[arm]
    first_id, second_id = [f"{block}-{arm}-{stage}" for stage in stages]
    first, prop1 = _actor(root, scratch, config, task, block, arm, 0, shared_public, shared, qs, us)
    qp = qs if arm == "C" else {**qs, first_id: first}
    first_items = (
        m3_compare._free_cases(config, task, definition, first_id, first, len(us))
        if arm == "C"
        else m3_compare._pairs(config, task, definition, "new-q", {first_id: first}, us)
    )
    first_rows, first_cells, first_native = panel(directory / "development", first_items, *bounds)
    first_public = m3_compare._public_rows(directory / "development", first_rows)
    visible = shared_cells if arm == "B" else shared_cells + first_cells
    second, prop2 = _actor(
        root,
        scratch,
        config,
        task,
        block,
        arm,
        1,
        shared_public if arm == "B" else shared_public + first_public,
        shared if arm == "B" else shared + first_rows,
        qs if arm == "B" else qp,
        us,
        previous=first if arm == "C" else None,
    )
    second_items = (
        m3_compare._free_cases(
            config, task, definition, second_id, second, len(qs) + 1, previous=first
        )
        if arm == "C"
        else m3_compare._pairs(config, task, definition, "new-u", qp, {second_id: second})
    )
    second_rows, second_cells, second_native = panel(
        directory / "development", second_items, *bounds
    )
    _ordered(prop1, shared_cells, first_cells)
    _ordered(prop2, visible, second_cells)
    if arm == "B":
        require(
            all(
                _time(prop2["started_at"]) < _time(cell["finished_at"])
                for cell in first_cells
                if "run_id" in cell
            ),
            f"Independent U postdates the measured Q: {directory}",
        )
    for proposal, seen, executions in (
        (prop1, shared_cells, first_cells),
        (prop2, visible, second_cells),
    ):
        proposal["previously_visible_receipts"] = [cell["receipt"] for cell in seen]
        proposal["development_slots"] = [cell["slot"] for cell in executions]

    target = scratch / block / arm
    target.mkdir(parents=True)
    if arm == "C":
        raw = (first, second)
        finalist = m3_compare._free_choice(
            target, config, task, shared, first_rows, second_rows, *raw
        )
    else:
        finalist = m3_compare._structured_choice(
            target,
            config,
            task,
            shared,
            first_rows,
            second_rows,
            first_id,
            first,
            second_id,
            second,
        )
    source = (target / "finalist.py").read_text()
    require(
        json.loads(json.dumps(finalist)) == read(directory / "finalist.json")
        and source.encode() == (directory / "finalist.py").read_bytes(),
        f"Source selection differs: {directory}",
    )
    selection, selection_native, parent_pairs = _independent(
        root,
        directory,
        definition,
        finalist,
        source,
        parent,
        parent_source,
        parent_route,
        config,
        task,
        bounds,
        target,
    )
    decision, confirmation, confirmation_native = _confirm(
        root,
        directory,
        definition,
        config,
        task,
        bounds,
        target,
    )
    ids = [
        c["run_id"]
        for c in [*shared_cells, *first_cells, *second_cells, *parent[1], *selection, *confirmation]
        if "run_id" in c
    ]
    require(len(ids) == len(set(ids)), f"Reused native run across original slots: {directory}")
    strong = initial["route"]
    index = {
        (item.row["seed"], item.row["condition"], item.row["partition"]): item
        for item in shared_native.values()
        if [item.row["q"], item.row["u"]] == strong
    }
    if strong == [parent_route["q"], parent_route["low"]]:
        index.update(
            {
                (item.row["seed"], item.row["condition"], item.row["partition"]): item
                for item in parent[2].values()
            }
        )
    native = {**first_native, **second_native}
    return {
        "proposals": [prop1, prop2],
        "program": path(directory / "frozen/program.py"),
        "finalist_program": path(directory / "finalist.py"),
        "decision": path(directory / "frozen/manifest.json"),
        "decision_value": decision,
        "confirmation_index": path(folder / "confirm.json"),
        "runtime": path(root / "runtime.json"),
        "used": _used_by(
            finalist.get("route"), first if arm == "C" else source, first_id, second_id
        ),
        "partitions": {
            "development": first_cells + second_cells,
            "selection_parent": parent[1],
            "selection": selection,
            "confirmation": confirmation,
        },
        "admission_parent_pairs": parent_pairs,
        "initial_complete": {
            stage: _against_initial(
                strong, index, [(cell, evidence.get(cell["slot"])) for cell in cells]
            )
            for stage, cells, evidence in (
                ("development", first_cells + second_cells, native),
                ("selection", selection, selection_native),
                ("confirmation", confirmation, confirmation_native),
            )
        },
    }


def rebuild(blocks):
    """Run inside a restored v6 snapshot. Use the original rules on archived rows only."""
    evaluation._REPO = REPOSITORY
    config, task = m3_compare._load(ARCHIVE)
    require(
        config == read(REPOSITORY / "outputs/m3-admission/registration/v6/comparison-init.json"),
        "Original common starting registration differs",
    )
    _, minimum, nominal = _frozen_policy(ARCHIVE / "task-sources")
    bounds = (minimum, nominal)
    specs = read(REPOSITORY / COMPARISON / "manifest.json")["v6"]
    result = {}
    for block in blocks:
        folder = ARCHIVE / "blocks" / block
        definition = config["blocks"][block]
        qs, us = m3_compare._initial_qs(config, task), task.INITIAL_US
        common = panel(
            folder / "shared/development",
            m3_compare._pairs(
                config,
                task,
                definition,
                "common",
                qs,
                us,
            ),
            *bounds,
        )
        parent_route = asdict(Route("empty", config["strong_u"]))
        parent_source = m3_compare._route_source(task, task.INITIAL_QS, us, Route(**parent_route))
        parent = panel(
            folder / "shared/selection",
            m3_compare._full_cases(
                config,
                task,
                definition,
                "selection",
                "common-parent",
                parent_source,
                parent_route,
            ),
            *bounds,
        )
        arms = {}
        with tempfile.TemporaryDirectory(prefix="geoevo-donor-selection-") as temp:
            scratch = Path(temp)
            shutil.copyfile(ARCHIVE / "registration.json", scratch / "registration.json")
            for arm in "ABC":
                try:
                    require(
                        len(common[0]) == len(common[1]) and len(parent[0]) == len(parent[1]),
                        f"Incomplete registered common or parent source: {block}",
                    )
                    initial = _initial(common[0], qs, us)
                    arms[arm] = _rebuild_arm(
                        ARCHIVE,
                        folder,
                        scratch,
                        block,
                        arm,
                        config,
                        task,
                        bounds,
                        common,
                        parent,
                        parent_source,
                        parent_route,
                        initial,
                    )
                except (*EVIDENCE_ERRORS, SyntaxError) as error:
                    arms[arm] = {
                        "missing": str(error),
                        "decision": path(folder / arm / "frozen/manifest.json"),
                    }
        fixed = analyze(block, specs[block])
        result[block] = {
            "opening": _initial(common[0], qs, us) if len(common[0]) == len(common[1]) else None,
            "common": common[1],
            "arms": arms,
            "fixed_u": fixed,
            "three_arm": fixed["historical_v6_primary_metric"],
        }
    return result
