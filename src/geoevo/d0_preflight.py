"""Evaluate D0 prerequisites and exercise offline paired plans with explicit fixtures."""

from __future__ import annotations

from pathlib import Path
import tempfile

from geoevo.donor_archive import BATCH, PARENT, REPO, counts
from geoevo.m3_report import read

FACTORS = ("physical_condition", "interactive_geometry", "true_successor")
FIXTURE = "synthetic_d0_fixture"
FORMAL = "outputs/m3-admission/registration/v6/m3-admission.json"
V6 = "outputs/m3-admission/comparison/registration.json"
F = "outputs/gate-access-program/f/schedule.json"
CARRIER = "outputs/retainer-capability-delivery/host-requests.json"
CONDITIONAL = "outputs/framework-integration-pilot/conditional-slots.json"
M2 = "outputs/batch2/baseline-m2-parent-1/config.json"
F_EXCLUSION = "outputs/decision-window-program/a/seed-exclusion.json"
H3_EXCLUSION = "outputs/h3-retainer/seed-exclusion.json"
H3_SOURCE = "outputs/h3-retainer/source-registration.json"
PARTITION_SOURCES = (V6, FORMAL, F, F_EXCLUSION, H3_EXCLUSION, H3_SOURCE, CARRIER, M2, CONDITIONAL)


def _ints(tree):
    if type(tree) is int:
        yield tree
    elif isinstance(tree, (list, dict)):
        values = tree.values() if isinstance(tree, dict) else tree
        for value in values:
            yield from _ints(value)


def partition_index():
    """Use host assignments and reserved identities, without reading evaluation outputs."""
    protocol = read(REPO / FORMAL)
    reserve = protocol["formal_evaluation_holdout"]
    formal = set(_ints(reserve["seeds_by_condition_and_button_center_y_sign"]))
    if len(formal) != 8:
        raise ValueError("The eight formal v6 reservations are required")
    source = read(REPO / V6)["blocks"]
    training = {
        seed
        for block in source.values()
        for name in ("development", "free_development")
        for seed in _ints(block[name])
    }
    historical = {
        seed
        for block in source.values()
        for name in ("selection", "confirmation")
        for seed in _ints(block[name])
    }
    for item in read(REPO / F):
        historical.add(item["seed"])
    historical.update(read(REPO / F_EXCLUSION)["checked"])
    historical.update(read(REPO / H3_EXCLUSION)["checked"])
    historical.update(_ints(protocol["feasibility"]["confirmation_seeds_by_condition"]))
    training.update(_ints(protocol["feasibility"]["development_seeds"]))
    h3 = read(REPO / H3_SOURCE)
    training.update(seed for seed, _ in h3["stages"][h3["active_stage"]]["cells"])
    carrier = read(REPO / CARRIER)["requests"]
    historical.update(row["assignment"]["seed"] for row in carrier.values())
    m2 = read(REPO / M2)
    training.add(m2["source_development_seed"])
    historical.update(
        m2[key]
        for key in (
            "independent_selection_seed",
            "old_capability_regression_seed",
            "frozen_evaluation_seed",
            "fault_seed",
        )
    )
    conditional = {row["seed"] for row in read(REPO / CONDITIONAL)["slots"]}
    return {
        "training": training,
        "seen": historical,
        "formal_v6": formal,
        "conditional_eccentric": conditional,
    }


def _overlaps(layouts, partitions):
    return {
        name: sorted(layouts.intersection(registered))
        for name, registered in partitions.items()
        if layouts.intersection(registered)
    }


def _factor(record, study, factor, forecasts):
    definition = study["factors"][factor]
    family = record["family"]
    missing = dict(definition["missing"])
    if record.get("missing"):
        missing["archived_program_and_source"] = record["missing"]
    elif family == "v6_proposal":
        if record["arm"] == "C":
            missing["independent_frozen_acceptance"] = "该整程序仅参加开发选择，未晋升到独立选择"
        else:
            missing["independent_frozen_acceptance"] = "此身份是组件，需冻结完整 Q/U 与真实后继"
        if not record.get("used_in_finalist"):
            missing["selection_of_this_identity"] = "原选择没有晋升此身份"
    elif family == "m2" and record["version"] != "parent-1":
        missing["independent_frozen_acceptance"] = record["decision_value"]["reason"]
    elif family == "unstarted":
        missing["independent_frozen_acceptance"] = "真实三个学习块均未启动，未生成程序"
    if record["learning_source"] in {
        "handwritten_feedback",
        "initial_pool",
        "no_actor_entry",
        "unverified",
    }:
        missing["learned_donor"] = forecasts[family]
    if family == "v6" and factor == "physical_condition":
        if (record["block"], record["arm"]) == ("B3", "A"):
            missing["differentiating_prediction"] = (
                "F 四个已看硬布局与初始强路径动作、终态和步数相同"
            )
        else:
            missing["differentiating_prediction"] = "独立选择和确认同格缺最强初始完整路径"
    return {**definition, "missing": missing, "state": "not_admitted", "planned_slots": 0}


def preflight(record, *, factor=None, design=None, partitions=None):
    """Explain the selected candidate's archived D0 evidence and per-factor gaps."""
    design = design if design is not None else read(BATCH / "factors.json")
    partitions = partitions if partitions is not None else partition_index()
    family = "v6" if record["family"] == "v6_proposal" else record["family"]
    study = design["studies"][family]
    checks = study["exclusion_examples"]
    observed = {
        label: {name: len(ids) for name, ids in _overlaps(set(seeds), partitions).items()}
        for label, seeds in checks.items()
    }
    if observed != study["expected_exclusions"]:
        raise ValueError(f"Host exclusion identities changed for {family}: {observed}")
    if factor is not None and factor not in FACTORS:
        raise ValueError(f"Unregistered D0 factor: {factor}")
    selected = (factor,) if factor else FACTORS
    return {
        "evidence_grade": "historical_native_archive",
        "candidate": {
            name: record[name]
            for name in ("block", "arm", "version", "learning_source", "program_check")
        },
        "state": "not_admitted",
        "program": record.get("program"),
        "original_decision": record.get("decision"),
        "screen_first": study["screen_first"] if record["family"] != "v6_proposal" else None,
        "factors": {
            name: _factor(record, study, name, design["provenance_gap"]) for name in selected
        },
        "excluded_layout_checks": observed,
        "partition_sources": list(PARTITION_SOURCES),
        "registered_protocol": design["protocol"],
        "next_decision": design["next_decision"],
        "parent_budget": PARENT,
        "new_usage": {
            "physical_launches": 0,
            "experiment_actor_entries": 0,
            "input": 0,
            "output": 0,
            "probes": 0,
            "real_robot_runs": 0,
            "new_paid_services": 0,
        },
    }


def all_candidates(index=None):
    index = index if index is not None else read(BATCH / "evidence.json")
    design, partitions = read(BATCH / "factors.json"), partition_index()
    return {
        "evidence_grade": index["evidence_grade"],
        "state": "closed_no_physical_nomination",
        "registered_candidates": len(index["candidates"]),
        "candidates": [
            preflight(row, design=design, partitions=partitions) for row in index["candidates"]
        ],
        "next_decision": design["next_decision"],
    }


def _fixture_plan(spec, base):
    if spec["evidence_grade"] != FIXTURE:
        raise ValueError("Explicit synthetic fixture identity is required")
    factor = spec["factor"]
    if (
        factor not in FACTORS
        or set(spec["baseline"]) != set(FACTORS)
        or set(spec["target"]) != set(FACTORS)
    ):
        raise ValueError("Fixture must register all three factors")
    changed = [key for key in FACTORS if spec["baseline"][key] != spec["target"][key]]
    if changed != [factor]:
        raise ValueError("Exactly the nominated factor must change")
    evidence = spec["qualification"]
    for key in (
        "public_input",
        "independent_reference",
        "resolution",
        "native_success_rule",
        "native_constraint_rule",
    ):
        if not evidence.get(key):
            raise ValueError(f"Missing fixture prerequisite: {key}")
    reference = evidence["independent_reference"]
    native_reference = read(base / reference["receipt"])
    if not (
        reference["layout"] == native_reference["layout"]
        and native_reference["evidence_grade"] == FIXTURE
        and native_reference["task_success"] is True
        and not native_reference["constraints"]
    ):
        raise ValueError("No independent, complete, compliant fixture reference")
    layouts = spec["layouts"]
    partitions = {name: set(items) for name, items in spec["exclusions"].items()}
    partitions["independent_reference"] = {reference["layout"]}
    if not layouts or len(set(layouts)) != len(layouts) or _overlaps(set(layouts), partitions):
        raise ValueError("Duplicate or excluded fixture layout")
    order = ("initial", "donor")
    policies = {
        role: {**program, "source": (base / program["file"]).read_text()}
        for role, program in spec["programs"].items()
    }
    limits = spec["limits"]
    if limits["steps"] <= 0 or limits["timeout_s"] <= 0 or spec["meaningful_steps"] <= 0:
        raise ValueError("Fixture needs slot limits and a positive meaningful difference")
    slots = [
        {
            "slot": f"{layout}-{role}",
            "layout": layout,
            "role": role,
            "reset_id": f"fixture-reset-{layout}-{role}",
            "program": policies[role],
        }
        for layout in layouts
        for role in order
    ]
    return {
        "evidence_grade": FIXTURE,
        "state": "fixture_plan",
        "factor": factor,
        "fixed_order": list(order),
        "qualification": evidence,
        "baseline": spec["baseline"],
        "target": spec["target"],
        "goal": spec["goal"],
        "api": spec["api"],
        "entry": spec["entry"],
        "scoring": spec["scoring"],
        "layout_count": len(layouts),
        "denominator": len(slots),
        "slots": slots,
        "limits": limits,
        "meaningful_steps": spec["meaningful_steps"],
        "stop_rule": spec["stop_rule"],
        "physical_recovery_authority": 0,
        "real_usage": {"physical_launches": 0, "model_entries": 0},
    }


def fixture(directory, *, plan_only=False):
    """Read a named synthetic fixture from a temporary directory and recompute its rollup."""
    directory = Path(directory).resolve()
    if not directory.is_relative_to(Path(tempfile.gettempdir()).resolve()) or directory == Path(
        tempfile.gettempdir()
    ):
        raise ValueError("Use a dedicated temporary directory for synthetic fixtures")
    plan = _fixture_plan(read(directory / "fixture.json"), directory)
    if plan_only:
        return plan
    if read(directory / "plan.json") != plan:
        raise ValueError("Read back the previously frozen fixture plan before indexing receipts")
    index = read(directory / "receipt-index.json")
    if index["evidence_grade"] != FIXTURE:
        raise ValueError("Only explicit fixture receipts can be counted here")
    by_slot = {item["slot"]: item for item in plan["slots"]}
    canonical, receipts = {}, []
    for name in index["receipts"]:
        receipt = read(directory / name)
        slot = receipt["slot"]
        if (
            receipt["evidence_grade"] != FIXTURE
            or slot not in by_slot
            or not all(
                receipt[key] == by_slot[slot][key]
                for key in ("layout", "role", "reset_id", "program")
            )
            or not all(
                receipt[key] == plan[key] for key in ("entry", "goal", "api", "scoring", "target")
            )
        ):
            raise ValueError(f"Fixture receipt does not match its registered slot: {name}")
        if slot in canonical and canonical[slot] != receipt:
            raise ValueError(f"Conflicting fixture receipts in slot {slot}")
        if (
            receipt["steps"] > plan["limits"]["steps"]
            or receipt["wall_s"] > plan["limits"]["timeout_s"]
        ):
            raise ValueError(f"Fixture receipt exceeds the registered limits: {slot}")
        canonical[slot] = receipt
        receipts.append({**receipt, "state": "indexed"})
    cells = []
    for slot in by_slot:
        row = canonical.get(slot)
        if row is not None:
            cells.append(
                {
                    **row,
                    "state": "success"
                    if row["task_success"] and not row["constraints"]
                    else "valid_failure",
                }
            )
        else:
            cells.append(
                {"slot": slot, "state": "missing", "reason": "No fixture terminal receipt"}
            )
    observed = counts(cells)
    run_references = counts(receipts)
    if observed["unique_native_runs"] != len(canonical):
        raise ValueError("One fixture run cannot fill distinct physical resets")
    pairs = []
    for initial, donor in zip(cells[::2], cells[1::2], strict=True):
        paired = initial["state"] != "missing" and donor["state"] != "missing"
        pairs.append(
            {
                "layout": by_slot[initial["slot"]]["layout"],
                "state": "matched" if paired else "missing",
                "initial": initial["state"],
                "donor": donor["state"],
                "delta_donor_minus_initial_steps": donor["steps"] - initial["steps"]
                if paired
                else None,
            }
        )
    return {
        **plan,
        "state": "fixture_aggregated",
        "cells": cells,
        "pairs": pairs,
        "planned_pairs": len(pairs),
        "matched_pairs": sum(p["state"] == "matched" for p in pairs),
        **observed,
        "repeated_native_indexes": run_references["repeated_native_indexes"],
    }
