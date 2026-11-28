"""Trace registered work orders and deduplicate actual run costs across V3 stages."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from geoevo.h3_archive_evidence import COSTS
from geoevo.m3_supplement import read
from geoevo.retainer_qualification_report import disposition


def _state(record, attempt_state=None):
    if attempt_state is not None and not record.get("verified"):
        if attempt_state in ("compilation_failure", "generation_failure", "execution_failure"):
            return "valid_failure"
        return "not_started" if attempt_state == "not_started" else "unresolved"
    return disposition({"state": "unresolved", **record})


def _trace(record, *, stage, evidence_class, decision=None, block=None, role=None, request_id=None,
           attempt_state=None, source_run_ids=None, source_context=None):
    assignment = record.get("assignment") or record
    execution = record.get("workorder_execution") or {}
    native_score = record.get("native_score") or {}
    terminal = execution.get("terminal") or {}
    receipt = record.get("receipt")
    pair = record.get("pair")
    diagnostics = read(Path(pair)).get("public_policy_diagnostics") if pair else None
    selection = (diagnostics or {}).get("frozen_selection")
    chosen_support = next((row.get("support_runs") for row in (selection or {}).get("ranking", [])
                           if row["action"] == selection["action"]), None)
    opening = record.get("actual_opening_actions") or [
        {"candidate": item["candidate"], "step": item["actual_action_index"]}
        for item in (diagnostics or {}).get("opening_attempts", []) if item["actual_action_index"] is not None
    ]
    return {
        "stage": stage, "partition": assignment.get("partition"),
        "block": record.get("block", record.get("source_block", block)),
        "role": role or record.get("arm") or record.get("role"),
        "request_id": request_id or record.get("request_id") or assignment.get("slot"),
        "slot": assignment.get("slot"),
        "layout": assignment.get("seed"), "condition": assignment.get("condition"),
        "goal": assignment.get("goal"), "workorder": assignment.get("workorder"),
        "run_id": record.get("run_id"), "receipt": str(Path(receipt).resolve()) if receipt else None,
        "native_run": record.get("run"), "task_version": record.get("task_version") or assignment.get("version"),
        "evidence_class": record.get("evidence_class", evidence_class),
        "source_run_ids": record.get("source_run_ids", source_run_ids or chosen_support), "source_context": source_context,
        "decision": decision, "state": _state(record, attempt_state),
        "attempt_state": attempt_state or record.get("state"),
        "failure_reason": record.get("failure_reason") or execution.get("failure_reason"),
        "scoring_version": record.get("scoring_version"),
        "actions": {
            "actual_q": record.get("actual_q"), "actual_u": record.get("actual_u"),
            "decision_actions": execution.get("decisions", []), "first_action": record.get("first_action"),
            "native_trace": record.get("trace") or execution.get("action_trace"), "frozen_selection": selection,
            "opening_attempts": opening,
        },
        "successor": {
            "handoff": execution.get("handoff"),
            "success": terminal.get("successor_success", native_score.get("successor_success")),
            "native_evidence": terminal.get("native_successor_evidence"),
            **{key: native_score.get(key) for key in ("entry_step", "grasp_step", "lift_step", "place_step", "final_clear")},
        },
        "native_score": record.get("native_score"),
        "process_violations": (native_score.get("process_violations") or terminal.get("process_violations")
                               or ([] if record.get("verified") else None)),
        "constraint": record.get("constraint"),
        "cost": {key: record.get(key) for key in COSTS},
    }


def _qualification(path):
    from geoevo.retainer_qualification import read_frozen

    return read_frozen(path, ["report"]) if path.is_dir() else read(path)


def _qualification_rows(summary):
    return [
        _trace(row, stage=f"{summary['registration_id']}/{name}", block=summary["registration_id"],
               evidence_class=summary["evidence_class"],
               role=row["assignment"]["u"], decision=summary["decisions"].get(name, {}).get("status"))
        for name, stage in summary["stages"].items() for row in stage["rows"]
    ]


def _legacy_row(task):
    from geoevo.workorder_archive import readback

    document = readback(task)
    original = document["original"]
    receipt = read(Path(original["receipt"]))
    assignment = read(Path(original["request"]))
    outcome = document["execution"]["terminal"]
    row = {
        **original, "assignment": {**assignment, "workorder": document["workorder"]},
        "verified": original["score_reproduced"], "constraint": bool(outcome["process_violations"]),
        "state": "verified", "native_score": outcome, "workorder_execution": document["execution"],
        "scoring_version": original["scoring"], "run": str(Path(original["pair"]).parent),
        "actual_q": receipt["actual_q"], "actual_u": receipt["actual_u"], "wall_s": receipt["wall_s"],
        "simulator_s": receipt["simulator_duration_s"],
    }
    return _trace(row, stage="archived-frozen-consumer", block=task, evidence_class=document["evidence_class"])


def _version_rows(document):
    route_sources = {}
    rows = []
    for round_ in document["rounds"]:
        block = round_["source_block"]
        stage = f"update-{round_['round']}"
        decision = "accepted" if round_["accepted"] else "rejected"
        adopted = [row["run_id"] for row in round_["source_runs"] if row["run_id"]]
        for key in round_["append"]["new"]:
            route_sources[key] = (block, adopted)
        for phase, panel in round_["source_panels"].items():
            rows.extend(_trace(row, stage=f"{stage}/{phase}", evidence_class="synthetic", block=block,
                               decision=panel["decision"]["status"]) for row in panel["rows"])
        for role in ("static", "append"):
            for request_id, row in round_[role]["cells"].items():
                source_block, sources = route_sources.get(request_id, (None, None)) if role == "append" else (None, None)
                rows.append(_trace(row, stage=stage, role=role, evidence_class="synthetic", decision=decision,
                                   request_id=request_id, block=source_block, source_run_ids=sources))
    return rows


def _generated_rows(document):
    for request_id, request in document["requests"].items():
        for stage, attempts in (("D1", [request["first"]]), ("D2", request["d2"])):
            for attempt in attempts:
                execution = attempt["execution"] or {}
                context = attempt["context"]
                observation = None
                if context:
                    path = Path(context)
                    stored = read(path)
                    order = stored["public_workorder"]
                    observation = stored["initial_observation"]
                    assignment = read(path.with_name("assignment.json"))["request"]
                    experience = stored["source_experience"]
                    sources = experience.get("run_ids") or [
                        row["run_id"] for row in experience.get("rows", []) if row.get("run_id")
                    ]
                else:
                    order, sources, assignment = None, None, {"slot": attempt["slot"]}
                initial = {
                    "assignment": {**assignment, "workorder": order},
                    "scoring_version": document["scoring_version"], **execution,
                }
                trace = _trace(initial, stage=stage, evidence_class=document["evidence_class"], request_id=request_id,
                               attempt_state=attempt["state"], source_context=context,
                               source_run_ids=attempt.get("source_run_ids") or sources or None)
                trace["generation"] = {
                    "submission": attempt["submission"], "initial_observation": observation,
                    "source_context": attempt.get("source_context"), "frozen_program": attempt["frozen_program"],
                    "first_command_gate": execution.get("first_command_gate"),
                }
                yield trace


def _d0_rows(document, campaign):
    kind = document["evidence_class"]
    for stage, panel in document["stages"].items():
        actual = set()
        for row in panel["rows"]:
            block, role = row["source_block"], row["role"]
            if row["phase"] == "target":
                actual.add(f"{row['assignment']['slot']}/{block}/{role}")
            decision = panel["methods"].get(f"{block}/{role}/decision.json", {}).get("state")
            yield _trace(row, stage=f"{campaign}/{stage}/{row['phase']}", evidence_class=kind, decision=decision)
        for missing in panel["comparison"]["rows"]:
            if missing["slot"] in actual:
                continue
            block, seed, condition, goal = missing["cell"]
            row = {"slot": missing["slot"], "state": "not_started", "seed": seed, "condition": condition,
                   "goal": goal, "partition": "d0-target"}
            yield _trace(row, stage=f"{campaign}/{stage}/target", evidence_class=kind, block=block, role=missing["role"])


def _d0_external_costs(document, actual_rows, earlier_rows, campaign):
    from geoevo.comparison_evidence import endpoint
    from geoevo.retainer_directional_score import score

    local = {row["run_id"] for row in actual_rows if row["run_id"]}
    earlier = {row["run_id"]: row for row in earlier_rows if row["run_id"]}
    stage = f"{campaign}/licensed-source"
    for identity, witness in document["cost_by_native_run"].items():
        if identity in local:
            continue
        if identity in earlier:
            prior = earlier[identity]
            if (prior["receipt"] != str(Path(witness["receipt"]).resolve())
                    or prior["cost"] != {key: witness.get(key) for key in COSTS}):
                raise ValueError(f"Licensed D0 receipt or cost differs from the upstream native run {identity}")
            yield {**prior, "stage": stage, "role": "shared-source"}
        else:
            receipt = Path(witness["receipt"])
            assignment = read(receipt.with_name("request.json"))
            source = endpoint(receipt, assignment=assignment, score=score, evidence_class=document["evidence_class"])
            if source["run_id"] != identity or any(source.get(key) != witness.get(key) for key in COSTS):
                raise ValueError(f"Licensed D0 receipt differs from the source cost witness {identity}")
            yield _trace({**source, "assignment": assignment}, stage=stage,
                         evidence_class=document["evidence_class"], role="shared-source")


def _d0_campaigns(paths, rows, phases, artifacts):
    from geoevo.d0_study import report as study_report

    paths = tuple(dict.fromkeys(path.resolve() for path in paths))
    for index, path in enumerate(paths, 1):
        report = study_report(path) if path.is_dir() else read(path)
        campaign = "D0" if len(paths) == 1 else f"D0/{index}-{path.stem}"
        artifacts[campaign] = str(path)
        phases[campaign] = {
            "registration_id": report["registration_id"], "input": str(path), "project_actual": report["project_actual"],
            "provider_fixture_entries": report["provider_fixture_entries"],
            "stages": {name: {
                "registered_target_slots": panel["registered_target_slots"],
                "equivalent_pairs": panel["equivalent_pairs"], "states": panel["comparison"]["states"],
                "acquisition": panel["acquisition"],
            } for name, panel in report["stages"].items()},
        }
        local = list(_d0_rows(report, campaign))
        rows.extend(_d0_external_costs(report, local, rows, campaign))
        rows.extend(local)


def _settle_runs(rows):
    charges = {}
    indexes = defaultdict(list)
    references = defaultdict(list)
    fields = ("receipt", "evidence_class", "scoring_version", "task_version", "goal", "condition", "layout")
    for index, row in enumerate(rows):
        indexes[row["request_id"]].append(index)
        for source in row["source_run_ids"] or ():
            references[source].append(index)
        identity = row["run_id"]
        if identity is None:
            if any(cost is not None for cost in row["cost"].values()):
                raise ValueError("A charged cost must have an original native run identity")
            continue
        if row["native_run"] and Path(row["native_run"]).name != identity:
            raise ValueError(f"Native run directory disagrees with its reported identity: {identity}")
        candidate = {**{key: row[key] for key in fields}, **row["cost"]}
        charged = charges.setdefault(identity, {**candidate, "row_indexes": [], "stages": []})
        for key, value in candidate.items():
            if value is not None:
                if charged[key] not in (None, value):
                    raise ValueError(f"Original run {identity} has inconsistent {key} evidence")
                charged[key] = value
        charged["row_indexes"].append(index)
        if row["stage"] not in charged["stages"]:
            charged["stages"].append(row["stage"])
    costs = defaultdict(list)
    for charge in charges.values():
        costs[charge["evidence_class"]].append(charge)
    return {
        "by_request_id": dict(indexes), "by_native_run": charges,
        "source_run_used_by": dict(references), "unlinked_source_run_ids": sorted(set(references) - set(charges)),
        "cost_by_evidence_class": {
            kind: {"run_count": len(records), "total_known_cost": {
                key: sum(record[key] or 0 for record in records) for key in COSTS
            }, "missing_cost_fields": {
                key: sum(record[key] is None for record in records) for key in COSTS
            }}
            for kind, records in costs.items()
        },
    }


def build(*, qualifications=(), legacy=(), p1=None, d0=(), d1=None, versions=None):
    """Join verified phase outputs to a host report without changing registered denominators."""
    rows = [_legacy_row(task) for task in legacy]
    phases = {}
    artifacts = {}
    for path in qualifications:
        report = _qualification(path)
        if report["registration_id"] in phases:
            raise ValueError("Every qualification input must have a distinct registration")
        phases[report["registration_id"]] = {
            key: report[key] for key in ("registered", "decisions", "registration_status",
                                         "physical_authority", "not_started", "unresolved", "real_usage")
        }
        artifacts[report["registration_id"]] = str(path.resolve())
        rows.extend(_qualification_rows(report))
    for label, path in (("P1", p1), ("D1", d1), ("versions", versions)):
        if path is None:
            continue
        report = read(path)
        artifacts[label] = str(path.resolve())
        if label == "P1":
            phases[label] = {key: report[key] for key in (
                "registration_id", "registered", "states", "gate", "d0_admitted", "real_usage",
            )}
            actual = {row["assignment"]["slot"] for row in report["rows"]}
            for row in report["rows"]:
                phase = row.get("source_phase") or (row.get("assignment") or row).get("partition") or "target"
                block = report["blocks"].get(row.get("block"), {})
                confirmation = block.get("confirmation", {}).get(row.get("arm"), {})
                decision = ("confirmed" if confirmation["eligible"] else "rejected") if confirmation else block.get("status")
                rows.append(_trace(row, stage=f"P1/{phase}", evidence_class=report["evidence_class"], decision=decision))
            for block, panel in report["blocks"].items():
                for missing in panel["target_comparison"]["rows"]:
                    if missing["slot"] in actual:
                        continue
                    seed, condition, goal = missing["cell"]
                    row = {"slot": missing["slot"], "seed": seed, "condition": condition, "goal": goal,
                           "state": "not_started", "partition": "p1-target"}
                    rows.append(_trace(row, stage="P1/target", evidence_class=report["evidence_class"], block=block,
                                       role=missing["role"], decision=panel["status"]))
        elif label == "D1":
            rows.extend(_generated_rows(report))
            phases["D1/D2 usage"] = {
                key: report[key] for key in (
                    "registered_first_slots", "first_states", "project_actual", "fixture_provider", "provider", "d2",
                )
                if key in report
            }
        else:
            rows.extend(_version_rows(report))
            phases["versions"] = {"native_coverage": report["native_coverage"], "revision": report["revision"]}
    if d0:
        _d0_campaigns((d0,) if isinstance(d0, Path) else d0, rows, phases, artifacts)
    if not rows:
        raise ValueError("Supply at least one phase output or legacy archive")
    states = defaultdict(Counter)
    for row in rows:
        states[row["stage"]][row["state"]] += 1
    return {
        "kind": "geoevo-v3-batch3-host-report-v1", "artifacts": artifacts, "phases": phases,
        "states_by_stage": {stage: dict(counts) for stage, counts in states.items()},
        "rows": rows, **_settle_runs(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", action="append", type=Path, default=[])
    parser.add_argument("--legacy", choices=("alignment", "retainer"), action="append", default=[])
    parser.add_argument("--d0", action="append", type=Path, default=[])
    for label in ("p1", "d1", "versions"):
        parser.add_argument(f"--{label}", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(qualifications=args.qualification, legacy=args.legacy, p1=args.p1, d0=args.d0,
                           d1=args.d1, versions=args.versions), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
