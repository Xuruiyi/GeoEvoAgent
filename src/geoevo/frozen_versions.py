"""Promote a verified append-only scope and replay its original frozen receipt."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from geoevo import frozen_capability as consumer
from geoevo import frozen_retainer, retainer_directional_study
from geoevo.h3_archive_evidence import COSTS
from geoevo.m3_supplement import read
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional_policy import (
    DIRECTIONS,
    INSPECTION,
    LEFT,
    RIGHT,
    SCORING_VERSION,
    VERSION,
)

REPO = consumer.REPO
DECISION = "decision.json"
KIND = "geoevo-frozen-append-v1"
CHAIN_KIND = "geoevo-frozen-append-v2"
APPENDED_VERSION = "retainer-directional-v1-right-C"
CONDITION = "retained"
PROGRAM = "C"
SOURCE_STAGE = "source-qualification"
REFERENCE_SLOT = "0-retained-retainer_pick_from_right-C"
LEFT_REFERENCE_SLOT = "0-returning-retainer_pick_from_left-C"
DEFAULT_FIXTURE = REPO / "outputs/v3-workorders/directional-fixture"
DEFAULT_LEGACY = REPO / "outputs/retainer-capability-delivery"
DEFAULT_QUALIFICATION = REPO / "outputs/v3-batch2/qualification-fixture"
REJECTIONS = (
    ("lost_compliant_cell", {"success": False}),
    ("new_process_violation", {"success": False, "constraint": True}),
    ("unresolved_regression", {"verified": False, "success": False}),
)


def _legacy_capability(selection_root=None):
    from geoevo.retainer_task import GOAL
    from geoevo.retainer_task import VERSION as API

    return consumer.lookup("retainer", GOAL, API, selection_root=selection_root)


def _candidate(parent, order, worker):
    return consumer.Capability(
        task=parent.task, goal=order["goal"], api=VERSION,
        version=APPENDED_VERSION if order["goal"] == RIGHT else "retainer-directional-v1-left-C",
        successor=order["successor"]["kind"], language=order["instruction"],
        required_tools=parent.required_tools, worker=worker, scoring=SCORING_VERSION,
        parent=parent.version, selection=consumer.APPENDED_SELECTION,
    )


def _serialized(item):
    return {**asdict(item), "required_tools": list(item.required_tools)}


def _domain(item):
    return item.task, item.goal, item.api


def _clean(record):
    return record and record.get("verified") and record.get("success") and not record.get("constraint")


def evaluate_append(expected, parent, candidate, source):
    """Judge one fixed old grid and independently scored source evidence."""
    if not expected or len(set(expected)) != len(expected) or set(parent) != set(expected):
        raise ValueError("The parent must bind the entire nonempty regression grid")
    if set(candidate) - set(expected):
        raise ValueError("Candidate evidence is outside the registered regression grid")
    if any(not row.get("verified") for row in parent.values()):
        raise ValueError("The parent regression grid lacks verified original evidence")
    cells = []
    reasons = []
    for key in expected:
        old, new = parent[key], candidate.get(key)
        issues = []
        if not new or not new.get("verified"):
            issues.append("unresolved_regression")
        else:
            if _clean(old) and not _clean(new):
                issues.append("lost_compliant_cell")
            if new.get("constraint") and not old.get("constraint"):
                issues.append("new_process_violation")
            if any(old.get(field) != new.get(field) for field in ("run_id", "receipt", "route", "scoring_version")):
                issues.append("old_binding_changed")
        reasons.extend(issues)
        cells.append({"request_id": key, "parent": old, "candidate": new, "reasons": issues})
    if not source or not all(_clean(record) for record in source):
        reasons.append("independent_source_unqualified")
    return {
        "accepted": not reasons, "reasons": list(dict.fromkeys(reasons)),
        "registered_old_cells": len(expected), "old_regression": cells,
        "independent_source": source,
    }


def _legacy_grid(loaded, root):
    """Verify every previously registered old slot through its original binding."""
    requests = read(root / "host-requests.json")["requests"]
    rows = {}
    for request_id in requests:
        result = consumer.read_result(loaded, root, request_id=request_id)
        raw = result["receipt"] or requests[request_id]["assignment"]
        evidence = result.get("retainer_evidence", {})
        rows[request_id] = {
            "run_id": raw.get("run_id"), "receipt": result["receipt_path"], "route": loaded.route,
            "scoring_version": result["scoring_version"], "seed": raw["seed"], "condition": raw["condition"],
            "goal": raw["goal"], "verified": evidence.get("verified", False), "success": evidence.get("clean", False),
            "constraint": bool(evidence.get("physical_constraints")), "evidence_class": "historical_native",
            "run": result.get("native_run"), "program": str(loaded.source_path),
            "state": "verified" if evidence.get("verified") else "unresolved",
            "task_version": raw["version"], "actual_q": raw.get("actual_q"), "actual_u": raw.get("actual_u"),
            "steps": raw.get("steps_executed"), "tool_calls": raw.get("tool_calls"),
            "simulator_s": raw.get("simulator_duration_s"), "wall_s": raw.get("wall_s"),
        }
    return rows


def _source(archive, condition=CONDITION):
    """Use the frozen independent source stage, keeping target rows out of selection."""
    from geoevo.retainer_qualification import read_frozen

    stage = read_frozen(archive, ["report", SOURCE_STAGE])
    if stage["evidence_class"] != "synthetic" or stage.get("decision", {}).get("status") != "passed":
        raise ValueError("This append rehearsal requires the isolated fixture source stage")
    matched = {
        pair["assignment"][1]: pair["state"] == "paired"
        and (pair.get("actions") or {}).get("first_different_command_step") is not None
        for pair in stage["pairing"]["comparisons"]["A_vs_B"]["pairs"]
        if pair["assignment"][2] == condition
    }
    sources = []
    for row in stage["rows"]:
        assignment = row["assignment"]
        if assignment["condition"] != condition:
            continue
        if (assignment["partition"], assignment["goal"]) != (SOURCE_STAGE, INSPECTION):
            raise ValueError("Append selection must use independent opening-only source rows")
        sources.append({
            "slot": assignment["slot"], "seed": assignment["seed"], "condition": condition,
            "program": assignment["u"], "state": row["state"], "paired_actual_actions": matched.get(
                assignment["seed"], False
            ), **{
                key: row.get(key) for key in (
                    "run_id", "receipt", "scoring_version", "evidence_class", "success", "constraint",
                    *COSTS,
                )
            },
            "verified": row["verified"] and matched.get(assignment["seed"], False),
        })
    grid = {(row["seed"], row["program"]) for row in sources}
    seeds = {seed for seed, _ in grid}
    if len(seeds) != 2 or len(sources) != 4 or grid != {(seed, arm) for seed in seeds for arm in ("A", "B")}:
        raise ValueError("Independent source does not cover the two registered A/B pairs")
    return sorted(sources, key=lambda row: row["slot"])


def _reference(archive, slot=REFERENCE_SLOT):
    config = read(archive / "registration.json")
    if (
        config["kind"] != retainer_directional_study.KIND or config["evidence_class"] != "synthetic"
        or config["worker"] != retainer_directional_study.FIXTURE_WORKER
        or config["scoring_version"] != SCORING_VERSION or config["physical_authority"] != 0
    ):
        raise ValueError("The directional reference must be a zero-authority engineering fixture")
    condition, goal = ("returning", LEFT) if slot == LEFT_REFERENCE_SLOT else (CONDITION, RIGHT)
    request = next((row for row in read(archive / "schedule.json") if row["slot"] == slot), None)
    if request is None or (request["condition"], request["goal"], request["u"], request["version"]) != (
        condition, goal, PROGRAM, VERSION,
    ):
        raise ValueError("The appended frozen program lacks its registered fixture work order")
    return config, request


def _write_decision(root, metadata, gate):
    decision = {
        **metadata, **gate, "active_version": (
            metadata["candidate"]["version"] if gate["accepted"] else metadata["parent"]["version"]
        ),
    }
    with _stage_lock(root):
        path = root / DECISION
        if not path.is_file():
            atomic_json(path, decision)
        elif read(path) != decision:
            raise ValueError(f"Registered content changed: {path}")
    return decision


def _decision(root):
    doc = read(root.resolve() / DECISION)
    if (
        doc["kind"] not in (KIND, CHAIN_KIND)
        or doc["evidence_class"] != "synthetic" or doc["physical_authority"] != 0
        or doc["candidate"]["selection"] != consumer.APPENDED_SELECTION
        or doc["active_version"] != doc["candidate" if doc["accepted"] else "parent"]["version"]
        or doc["accepted"] != (not doc["reasons"])
    ):
        raise consumer.CapabilityError(f"Invalid append decision in {root / DECISION}")
    return doc


def _restore_item(fields):
    return consumer.Capability(**{
        **fields, "required_tools": tuple(fields["required_tools"]),
    })


def _version_chain(root, selection_root=None):
    """Read the immutable append lineage, including a rejected last increment."""
    parent = _legacy_capability(selection_root)
    history, visited = [], set()
    while True:
        root = root.resolve()
        if root in visited:
            raise consumer.CapabilityError("Append lineage contains a cycle")
        visited.add(root)
        doc = _decision(root)
        history.append((root, doc, _restore_item(doc["candidate"])))
        if doc["kind"] == KIND:
            break
        root = Path(doc["previous_version_root"])

    scopes = {_domain(parent)}
    accepted = []
    for archive, doc, candidate in reversed(history):
        if (
            _serialized(parent) != doc["parent"] or candidate.parent != parent.version
            or _domain(candidate) in scopes or candidate.goal not in DIRECTIONS
        ):
            raise consumer.CapabilityError("Append registration would change the parent's public route")
        if doc["accepted"]:
            parent = candidate
            scopes.add(_domain(candidate))
            accepted.append((archive, doc, candidate))
    return accepted


def lookup_append(root, task, goal, api, *, selection_root=None):
    """Apply an approved append only on its exact new public scope."""
    if task != "retainer":
        return None
    return next((item for _, _, item in _version_chain(root, selection_root)
                 if _domain(item) == (task, goal, api)), None)


def load_append(item, root, *, selection_root=None):
    """Restore the appended program and dependency binding from its original fixture archive."""
    binding = next((entry for entry in _version_chain(root, selection_root) if entry[2] == item), None)
    if binding is None:
        raise consumer.CapabilityError("The requested append is absent from the accepted lineage")
    root, doc, _ = binding
    archive = Path(doc["fixture_archive"])
    config, assignment = _reference(archive, doc["assignment"]["slot"])
    original = archive / assignment["slot"] / "request.json"
    program = archive / "programs" / f"{PROGRAM}.py"
    source = program.read_text(encoding="utf-8")
    if (
        assignment != doc["assignment"] or assignment != read(original)
        or item != _candidate(_restore_item(doc["parent"]), assignment["workorder"], config["worker"])
        or _serialized(item) != doc["candidate"] or config["modules"] != doc["dependencies"]
        or doc["scoring"]["version"] != item.scoring or doc["program"] != str(program)
        or original.with_name("program.py").read_bytes() != program.read_bytes()
    ):
        raise consumer.CapabilityError("The appended asset differs from its frozen binding")
    return consumer.LoadedCapability(
        item, source, program, doc["route"], tuple(config["modules"]), read(archive / "runtime.json"),
        (str(root.resolve() / DECISION), *(row["receipt"] for row in doc["independent_source"])),
        original, assignment,
    )


def _checked_reference(archive, assignment):
    checked = retainer_directional_study.read_frozen(archive)
    case = next(row for row in checked["rows"] if row["assignment"] == assignment)
    if not _clean(case) or case["evidence_class"] != "synthetic":
        raise consumer.CapabilityError("The appended route lacks a complete fixture execution")
    return case


def read_append(loaded, output_root, *, profile, request_id):
    """Recompute the fixture outcome with its archived scorer and original run identity."""
    assignment = consumer.host_request(loaded, profile)
    archive = loaded.original_request.parent.parent
    if output_root.resolve() != archive or request_id not in (None, assignment.slot):
        raise consumer.CapabilityError("The appended fixture result requires its original archive and request identity")
    case = _checked_reference(archive, assignment.to_dict())
    receipt_path = Path(case["receipt"])
    snapshot = read(Path(loaded.evidence[0]))
    if (
        str(receipt_path) != snapshot["fixture_receipt"]
        or case["run_id"] != snapshot["fixture_run_id"] or loaded.source_path.read_text(encoding="utf-8") != loaded.source
    ):
        raise consumer.CapabilityError("The appended fixture receipt differs from the original run binding")
    return {
        "request_id": assignment.slot, "slot": assignment.slot, "version": assignment.version,
        "capability_version": loaded.capability.version, "scoring_version": loaded.capability.scoring,
        "request": str(loaded.original_request), "receipt": read(receipt_path), "receipt_path": str(receipt_path),
        "state": "completed", "verified": case["verified"], "native_run": case["run"], "score": case["native_score"],
        "workorder_execution": case["workorder_execution"], "evidence_class": "synthetic",
    }


def _cost(rows):
    unique = {row["run_id"]: row for row in rows if row["run_id"]}
    return {"unique_native_runs": len(unique), **{key: sum(row[key] or 0 for row in unique.values()) for key in COSTS}}


def _metadata(parent, candidate, assignment, fixture, qualification, config, prototype):
    return {
        "kind": KIND, "evidence_class": "synthetic", "physical_authority": 0,
        "parent": _serialized(parent), "candidate": _serialized(candidate),
        "scope": {"task": candidate.task, "goal": candidate.goal, "api": candidate.api,
                  "entry": frozen_retainer.ENTRY, "qualified_condition": assignment["condition"]},
        "assignment": assignment, "fixture_archive": str(fixture), "fixture_receipt": prototype["receipt"],
        "fixture_run_id": prototype["run_id"], "qualification_archive": str(qualification),
        "route": {"opening_program": PROGRAM, "entry_from_vector": [0, DIRECTIONS[candidate.goal], 0]},
        "dependencies": config["modules"], "program": str(fixture / "programs" / f"{PROGRAM}.py"),
        "scoring": {"version": candidate.scoring, "frozen_source": str(
            fixture / "frozen-source/geoevo.retainer_directional_score.py")},
        "fallback": {"parent_version": parent.version, "policy": "original_scope_only", "new_scope": "unavailable"},
        "revision": "no_native_conflict_observed",
    }


def rehearse(root, *, qualification, fixture=DEFAULT_FIXTURE, legacy=DEFAULT_LEGACY):
    """Run the same append decision over the original grid and each fixture rejection."""
    from geoevo.retainer_qualification_report import paired_panel

    root, qualification, fixture, legacy = (path.resolve() for path in (root, qualification, fixture, legacy))
    parent = _legacy_capability()
    loaded = consumer.load(parent)
    grid = _legacy_grid(loaded, legacy)
    source = _source(qualification)
    config, assignment = _reference(fixture)
    candidate = _candidate(parent, assignment["workorder"], config["worker"])
    prototype = _checked_reference(fixture, assignment)
    metadata = _metadata(parent, candidate, assignment, fixture, qualification, config, prototype)
    if (qualification / "programs" / f"{PROGRAM}.py").read_bytes() != Path(metadata["program"]).read_bytes():
        raise ValueError("Source qualification and the original fixture must freeze the same directional program")
    accepted = _write_decision(root / "append", metadata, evaluate_append(list(grid), grid, grid, source))
    if not accepted["accepted"]:
        return {"append": accepted, "new_resource_use": {"physical_launches": 0, "model_entries": 0, "paid": 0}}

    rejection_results = {}
    first, *_ = grid
    for name, change in REJECTIONS:
        candidate_grid = {**grid, first: {**grid[first], **change, "evidence_class": "synthetic_gate_fixture"}}
        path = root / name
        outcome = _write_decision(path, metadata, evaluate_append(list(grid), grid, candidate_grid, source))
        active = consumer.lookup(*_domain(parent), version_root=path)
        if outcome["accepted"] or active != parent:
            raise ValueError("A rejection must keep the original capability")
        rejection_results[name] = {
            "active_version": outcome["active_version"], "reasons": outcome["reasons"],
            "decision": str(path / DECISION), "perturbed_request_id": first,
        }

    version_root = root / "append"
    routed_parent = consumer.lookup(*_domain(parent), version_root=version_root)
    routed_candidate = consumer.lookup(*_domain(candidate), version_root=version_root)
    if routed_parent != parent:
        raise ValueError("The append altered the legacy consumer route")
    old_readback = _legacy_grid(consumer.load(routed_parent, version_root=version_root), legacy)
    if old_readback != grid:
        raise ValueError("The appended catalogue did not preserve the original regression evidence")
    result = consumer.read_result(
        consumer.load(routed_candidate, version_root=version_root), fixture, request_id=REFERENCE_SLOT,
    )
    regression_roles = ("parent", "append")
    regression_panel = paired_panel([
        {"cell": ["legacy-regression", row["seed"], row["condition"], row["goal"]],
         "role": role, "slot": request_id}
        for request_id, row in grid.items() for role in regression_roles
    ], old_readback, roles=regression_roles)
    raw = result.pop("receipt")
    return {
        "version_root": str(version_root), "decision": str(version_root / DECISION), "append": accepted,
        "old_readback": old_readback, "old_regression_pairing": regression_panel, "rejected": rejection_results,
        "new_readback": {**result, "run_id": raw["run_id"], "steps": raw["steps_executed"]},
        "evidence_cost": {"historical_native": {"unique_native_runs": regression_panel["unique_runs"],
                                               **regression_panel["unique_cost"]}, "synthetic": _cost([
            *source, {
                "run_id": raw["run_id"], "steps": raw["steps_executed"], "tool_calls": raw["tool_calls"],
                "simulator_s": raw["simulator_duration_s"], "wall_s": raw["wall_s"],
            },
        ])},
        "new_resource_use": {"physical_launches": 0, "model_entries": 0, "probes": 0, "real_robot_runs": 0, "paid": 0},
    }


def _prepare_second_source(root):
    from geoevo import retainer_qualification as qualification
    from geoevo.alignment_study import freeze_json

    config = {
        **read(REPO / "configs/geoevo/retainer-directional-qualification.json"),
        "id": "retainer-append-second-synthetic-source",
        "layouts": {
            qualification.DEVELOPMENT: [53205, 53206],
            qualification.SOURCE: [53203, 53204],
            qualification.TARGET: [53207, 53208],
        },
    }
    design = root / "config.json"
    freeze_json(design, config)
    archive = root / "archive"
    if not (archive / "registration.json").is_file():
        qualification.prepare(design, archive, fixture=True)
    if not (archive / "budget.json").is_file():
        qualification.dispatch(archive, qualification.DEVELOPMENT, fixture=True)
        development = qualification.freeze_development(archive)
        if development["status"] != "passed":
            raise ValueError("The second independent source fixture did not pass development")
        qualification.dispatch(archive, qualification.SOURCE, fixture=True)
        qualification.settle(archive, close=True, reason="Scope update uses only the two source stages")
    return archive


def _append_cell(item, root, fixture, slot):
    loaded = consumer.load(item, version_root=root)
    result = consumer.read_result(loaded, fixture, request_id=slot)
    receipt = result["receipt"]
    score = result["score"]
    return {
        "request_id": slot, "run_id": receipt["run_id"], "run": result["native_run"],
        "receipt": result["receipt_path"], "route": loaded.route, "program": str(loaded.source_path),
        "verified": result["verified"], "success": receipt["task_success"],
        "constraint": bool(score["process_violations"] or receipt["constraints"]),
        "state": "verified", "evidence_class": result["evidence_class"],
        "capability_version": item.version, "scoring_version": result["scoring_version"],
        "seed": receipt["seed"], "goal": receipt["goal"], "condition": receipt["condition"],
        "partition": receipt["partition"], "task_version": receipt["version"],
        "actual_q": receipt["actual_q"], "actual_u": receipt["actual_u"],
        "native_score": score, "workorder_execution": result["workorder_execution"],
        "steps": receipt["steps_executed"], "wall_s": receipt["wall_s"],
        "simulator_s": receipt["simulator_duration_s"], "tool_calls": receipt["tool_calls"],
    }


def _coverage_panel(base, version_root, legacy, fixture, references):
    """Consume the same old and future work-order panel through a particular catalogue."""
    parent = consumer.lookup(*_domain(base), version_root=version_root)
    grid = _legacy_grid(consumer.load(parent, version_root=version_root), legacy)
    for slot, (_, assignment) in references.items():
        scope = base.task, assignment["goal"], assignment["version"]
        try:
            item = consumer.lookup(*scope, version_root=version_root)
        except consumer.CapabilityError as exc:
            if "incompatible goal" not in str(exc):
                raise
            grid[slot] = {
                "request_id": slot, "state": "not_started", "verified": False, "run_id": None,
                "goal": assignment["goal"], "condition": assignment["condition"], "seed": assignment["seed"],
                "evidence_class": "synthetic", "reason": "scope_pending_confirmation",
            }
        else:
            grid[slot] = _append_cell(item, version_root, fixture, slot)
    return grid


def _coverage_delta(before, after):
    confirmed = {key for key, row in after.items() if _clean(row)}
    previous = {key for key, row in before.items() if _clean(row)}
    return {
        "new": sorted(confirmed - previous), "retained": sorted(confirmed & previous),
        "lost": sorted(previous - confirmed),
        "pending": sorted(key for key, row in after.items() if not row.get("verified")),
    }


def rehearse_two(root, *, qualification, second_qualification=None, fixture=DEFAULT_FIXTURE, legacy=DEFAULT_LEGACY):
    """Compare static and append catalogues after two disjoint source increments."""
    from geoevo import retainer_qualification

    root, qualification, fixture, legacy = (path.resolve() for path in (root, qualification, fixture, legacy))
    base = _legacy_capability()
    references = {slot: _reference(fixture, slot) for slot in (REFERENCE_SLOT, LEFT_REFERENCE_SLOT)}
    first = rehearse(root / "round-1", qualification=qualification, fixture=fixture, legacy=legacy)
    if not first["append"]["accepted"]:
        raise ValueError("The second update requires the first accepted append")
    first_root = Path(first["version_root"])
    old_grid = _coverage_panel(base, first_root, legacy, fixture, references)
    right = consumer.lookup(base.task, RIGHT, VERSION, version_root=first_root)

    second_source = (
        second_qualification.resolve() if second_qualification else _prepare_second_source(root / "round-2-source")
    )
    sources = [_source(qualification), _source(second_source, "returning")]
    if any({row[key] for row in sources[0]} & {row[key] for row in sources[1]} for key in ("seed", "run_id")):
        raise ValueError("Each scope update requires independent source layouts and original runs")
    for action in ("A", "B"):
        if (second_source / f"programs/{action}.py").read_bytes() != (fixture / f"programs/{action}.py").read_bytes():
            raise ValueError(f"Second source evidence uses different directional {action} control")

    config, reference = references[LEFT_REFERENCE_SLOT]
    candidate = _candidate(right, reference["workorder"], config["worker"])
    prototype = _checked_reference(fixture, reference)
    metadata = {
        **_metadata(right, candidate, reference, fixture, second_source, config, prototype),
        "kind": CHAIN_KIND, "previous_version_root": str(first_root),
    }
    # Verify the proposed append through the ordinary catalogue before promoting it.
    old = {key: row for key, row in old_grid.items() if row["verified"]}
    provisional = root / "round-2" / "candidate"
    _write_decision(provisional, metadata, evaluate_append(list(old), old, old, sources[1]))
    replay = _coverage_panel(base, provisional, legacy, fixture, references)
    gate = evaluate_append(list(old), old, {key: replay[key] for key in old}, sources[1])
    if not _clean(replay[LEFT_REFERENCE_SLOT]):
        gate.update(accepted=False, reasons=[*gate["reasons"], "new_scope_unconfirmed"])
    second_root = root / "round-2" / "append"
    second = _write_decision(second_root, metadata, gate)
    updated_grid = _coverage_panel(base, second_root, legacy, fixture, references)

    extra = read(second_source / "budget.json")
    if extra["status"] != "closed" or extra["unresolved"]:
        raise ValueError("Close the second fixture source registration before reporting coverage")
    second_panels = {
        phase: retainer_qualification.read_frozen(second_source, ["report", phase])
        for phase in (retainer_qualification.DEVELOPMENT, SOURCE_STAGE)
    }
    prior_source = retainer_qualification.read_frozen(qualification, ["report", SOURCE_STAGE])
    native_cost = {}
    used_cost = {}
    rounds = []
    previous = {
        **first["old_readback"],
        **{key: {**value, "verified": False} for key, value in old_grid.items() if key in references},
    }
    for number, after, version_root, source, decision, source_panels in (
        (1, old_grid, first_root, sources[0], first["append"], {SOURCE_STAGE: prior_source}),
        (2, updated_grid, second_root, sources[1], second, second_panels),
    ):
        static = _coverage_panel(base, None, legacy, fixture, references)
        evidence = [row for row in after.values() if row["run_id"]]
        for row in evidence:
            costs = native_cost if row["evidence_class"] == "historical_native" else used_cost
            costs.setdefault(row["run_id"], row)
        for panel in source_panels.values():
            for row in panel["rows"]:
                if row.get("run_id"):
                    used_cost.setdefault(row["run_id"], row)
        rounds.append({
            "round": number, "version_root": str(version_root), "decision": str(version_root / DECISION),
            "active_version": decision["active_version"], "accepted": decision["accepted"],
            "regression": decision["old_regression"], "source_runs": source,
            "source_block": decision["qualification_archive"],
            "source_panels": {phase: {key: panel[key] for key in ("registered", "decision", "rows")}
                              for phase, panel in source_panels.items()},
            "static": {"cells": static, **_coverage_delta(static, static)},
            "append": {"cells": after, **_coverage_delta(previous, after)},
            "cumulative_evidence_cost": {"synthetic": _cost(used_cost.values()), "historical_native": _cost(native_cost.values())},
        })
        previous = after
    return {
        "kind": "geoevo-frozen-coverage-rehearsal-v1", "registered_cells": len(previous), "rounds": rounds,
        "native_coverage": {
            "static": sorted(key for key, row in static.items() if row["evidence_class"] == "historical_native"
                             and _clean(row)),
            "append": sorted(key for key, row in previous.items() if row["evidence_class"] == "historical_native"
                             and _clean(row)),
            "newly_confirmed": [],
        },
        "by_native_run": {**native_cost, **used_cost},
        "second_source_settlement": {
            "archive": str(second_source), "registered": extra["registered"], "not_started": extra["not_started"],
            "unresolved": extra["unresolved"], "fixture_cost": extra["fixture_cost"], "runs": extra["native_runs"],
            "prepared_by_rehearsal": second_qualification is None,
        },
        "revision": "no_native_conflict_observed",
        "new_resource_use": first["new_resource_use"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--two-rounds", action="store_true")
    parser.add_argument("--second-qualification", type=Path)
    args = parser.parse_args()
    common = {"qualification": args.qualification, "fixture": args.fixture, "legacy": args.legacy}
    if args.two_rounds:
        result = rehearse_two(args.out, second_qualification=args.second_qualification, **common)
    else:
        if args.second_qualification is not None:
            parser.error("--second-qualification requires --two-rounds")
        result = rehearse(args.out, **common)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
