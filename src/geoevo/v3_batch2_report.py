"""Read the batch's offline D0, D1/D2, version, and paired comparison receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geoevo.comparison_evidence import endpoint
from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import CANDIDATES, INSPECTION
from geoevo.retainer_directional_score import score
from geoevo.retainer_qualification_report import _match_actions, paired_panel

COSTS = ("steps", "tool_calls", "simulator_s", "wall_s")


def _endpoint(witness):
    receipt = Path(witness["receipt"])
    record = endpoint(
        receipt, assignment=read(receipt.with_name("request.json")),
        program=Path(witness["frozen_program"]) if witness.get("frozen_program") else None,
        score=score, evidence_class="synthetic",
    )
    if not record["verified"] or record["run_id"] != witness["run_id"]:
        raise ValueError(f"Comparison evidence differs from the synthetic terminal: {receipt}")
    return record


def _source_panel(ids, evidence, stage):
    rows, slots = {}, []
    for run_id in ids:
        row = evidence[run_id]
        slots.append({"cell": [stage, row["seed"], row["condition"], row["goal"]],
                      "role": row["planned_u"], "slot": run_id})
        rows[run_id] = row
    return paired_panel(slots, rows, roles=tuple(CANDIDATES), match=_match_actions)


def _sources_by_arm(arm, registered, evidence):
    plan, outcomes = [], {}
    for number in range(1, registered["registered_slots"] // 2 + 1):
        round_ = next((item for item in registered["rounds"] if item["round"] == number), None)
        rows = [evidence[run] for run in round_["run_ids"]] if round_ else []
        roles = {row["planned_u"]: row for row in rows}
        for action in CANDIDATES:
            row = roles.get(action)
            cell = ["source-sampling", arm, number, round_["chosen_layout"] if round_ else None,
                    rows[0]["condition"] if rows else None, INSPECTION]
            slot = f"{arm}-{number}-{action}"
            plan.append({"cell": cell, "role": action, "slot": slot})
            if row:
                if row["seed"] != round_["chosen_layout"]:
                    raise ValueError("Sampling receipt falls outside its registered layout")
                outcomes[slot] = row
    return paired_panel(plan, outcomes, roles=tuple(CANDIDATES), match=_match_actions)


def comparisons(effects, versions):
    """Use the same panel accounting for three designs with different source access."""
    sources = {identity: _endpoint(record["provenance"])
               for identity, record in effects["source_receipts"].items()}
    baseline, candidate = "baseline-C", "retained-evidence"
    targets = {}
    for row in effects["targets"]:
        for role in (baseline, candidate):
            if row["slot"].endswith(f"-{role}"):
                targets[role] = _endpoint(row)
    if len(targets) != 2:
        raise ValueError("Same-data comparison needs both original target executions")
    plan = [{"cell": ["target-rehearsal", row["seed"], row["condition"], row["goal"]],
             "role": role, "slot": role} for role, row in targets.items()]
    same_data = paired_panel(plan, targets, roles=(candidate, baseline), match=_match_actions)
    source_ids = effects["same_data_source_run_ids"]
    common = _source_panel(source_ids, sources, "common-source")

    budget = effects["independent_budget"]
    allocations = {arm: record["registered_slots"] for arm, record in budget["arms"].items()}
    if len(set(allocations.values())) != 1:
        raise ValueError("The independent sampling arms have different registered quotas")
    spent = [{run for round_ in record["rounds"] for run in round_["run_ids"]}
             for record in budget["arms"].values()]
    shared_selection = set(budget["common_selection_source_run_ids"])
    layouts = [{sources[run]["seed"] for run in runs} for runs in spent]
    selection_layouts = {sources[run]["seed"] for run in shared_selection}
    if sum(map(len, layouts)) != len(set.union(*layouts)) or any(selection_layouts & used for used in layouts):
        raise ValueError("Independent sampling shares a layout with another arm or its selection panel")
    source_reports = {
        arm: _sources_by_arm(arm, record, sources) for arm, record in budget["arms"].items()
    }
    selection = _source_panel(budget["common_selection_source_run_ids"], sources, "common-selection")
    return {
        "same_data": {
            "source_run_ids_by_role": dict.fromkeys((candidate, baseline), source_ids),
            "shared_source": common, "target": same_data,
        },
        "same_budget": {
            "registered_source_slots_by_arm": allocations, "arms": source_reports,
            "shared_independent_selection": selection,
        },
        "old_capability_regression": versions["old_regression_pairing"],
        "synthetic_effect_runs": {run: {key: row.get(key) for key in ("receipt", *COSTS)}
                                  for run, row in sources.items()},
    }


def build(qualification_path, effects_path, first_path, versions_path):
    qualification, effects, generated, versions = (
        read(path) for path in (qualification_path, effects_path, first_path, versions_path)
    )
    replays = comparisons(effects, versions)
    charges = {}
    fixture_records = {
        "qualification": qualification["cost_by_native_run"],
        "effect_source": replays.pop("synthetic_effect_runs"),
        "effect_target": {row["run_id"]: row for row in effects["targets"]},
        "generated_execution": {
            execution["run_id"]: execution
            for request in generated["requests"].values()
            for attempt in (request["first"], *request["d2"])
            if (execution := attempt["execution"]) is not None
        },
    }
    for stage, records in fixture_records.items():
        for run, record in records.items():
            evidence = {key: record.get(key) for key in ("receipt", *COSTS)}
            charge = charges.setdefault(run, {**evidence, "stages": []})
            if any(charge[key] != value for key, value in evidence.items()):
                raise ValueError(f"Conflicting fixture receipts for native run {run}")
            charge["stages"].append(stage)
    return {
        "receipts": {
            "qualification": str(qualification_path), "effects": str(effects_path),
            "first_program": str(first_path), "version_update": str(versions_path),
        },
        "qualification": {
            key: qualification[key] for key in (
                "registered", "registration_status", "native_runs", "not_started", "unresolved",
                "ready_stage", "decisions", "real_usage", "fixture_cost",
            )
        },
        "effect_selection": {
            key: effects[key] for key in ("version", "selectors", "interventions", "fixture_control_steps")
        },
        "first_program": generated,
        "version": {
            key: versions[key] for key in ("version_root", "decision", "rejected", "new_readback", "evidence_cost")
        },
        "fixture_settlement": {
            "native_runs": len(charges),
            "unique_cost": {key: sum(row[key] or 0 for row in charges.values()) for key in COSTS},
            "by_native_run": charges,
            "offline_provider_usage": generated["fixture_provider"]["measured"],
            "reused_prior_fixture_run": versions["new_readback"]["run_id"],
        },
        "comparisons": replays,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--first-program", type=Path, required=True)
    parser.add_argument("--versions", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.qualification, args.effects, args.first_program, args.versions)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
