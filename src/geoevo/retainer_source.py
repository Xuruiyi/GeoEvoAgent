"""Project licensed retainer source runs and prepare confirmed frozen programs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

from geoevo.alignment_learning import (
    EffectModel,
    EffectRow,
    FrozenSelector,
    Requirement,
    ValidationRow,
)
from geoevo.alignment_study import freeze_json
from geoevo.comparison_evidence import _actions
from geoevo.m3_supplement import read, write_frozen
from geoevo.retainer_direction_review import direction_requirements, source_direction
from geoevo.retainer_directional import public_workorder
from geoevo.retainer_directional_policy import (
    CANDIDATES,
    DIRECTIONS,
    GOALS,
    INSPECTION,
    TRACKED_EGRESS_CONTACT,
)
from geoevo.retainer_effects import (
    CONTEXTS,
    EFFECT_METRICS,
    EFFECT_REFERENCE_M,
    GOAL_MINIMUMS,
    _design,
    _effect_row,
    _shortfalls,
    compile_frozen,
    matched_effect_pair,
    project_effect,
)
from geoevo.retainer_effects import (
    VERSION as EFFECT_VERSION,
)

SCHEMA = "geoevo-retainer-source-v1"
PHASES = {
    "prior": {"source-development", "p1-initialize"},
    "learning": {"source-development", "p1-initialize", "p1-learning"},
    "selection": {"source-qualification", "p1-selection"},
    "confirmation": {"p1-confirmation", "source-confirmation"},
}
FIXTURE_PARTITION = "directional-fixture"
SOURCE_PARTITIONS = set().union(*PHASES.values(), {FIXTURE_PARTITION})
PROVENANCE = (
    "evidence_class", "run_id", "slot", "layout_id", "partition", "goal",
    "scoring_version", "observations", "action_index", "effective_action",
)
PORTABLE_COSTS = ("steps", "tool_calls", "simulator_s", "wall_s")


def control_options(definitions):
    """Return the ordinary feedback and physical contact profiles when registered."""
    return {key: definitions[key] for key in ("c_profile", "control_profile") if definitions.get(key)}


def qualification_definitions(config):
    return {
        "task_version": config["task_version"], "scoring_version": config["scoring_version"],
        "actions": list(CANDIDATES) if config.get("control_profile") else CANDIDATES,
        "workorders": {goal: public_workorder(goal) for goal in GOALS},
        "directions": DIRECTIONS, "c_profile": config.get("c_profile"), **control_options(config),
        **({"retainer_side_view": True} if config.get("retainer_side_view") is True else {}),
    }


def _public_effect(effect, row):
    evidence = row.get("workorder_execution") or {}
    provenance = {key: effect["provenance"].get(key) for key in PROVENANCE}
    observations = set(provenance["observations"] or ())
    action = next((item for item in evidence.get("decisions", ())
                   if item["phase"] == f"push_{effect['action']}"), None)
    if action and action["observation_id"] is not None:
        observations.add(action["observation_id"])
    command_step = provenance["action_index"]
    command = None if command_step is None else _actions(row)[command_step - 1]
    if command is not None and command["step_index"] != command_step:
        raise ValueError("Opening action differs from native command step")
    window = effect["window"]
    readiness = effect["readiness"]
    output = {
        "status": effect["status"], "action": effect["action"], "context": effect["context"],
        "read_status": effect["read_status"], "action_status": effect["action_status"],
        "source_compliant": effect["source_compliant"], "public": effect["public"],
        "window": {"begin_step": window["begin_step"], "end_step": window["end_step"]},
        "readiness": {key: readiness[key] for key in ("public", "public_open_held")},
        "provenance": provenance, "cost_steps": effect["cost_steps"],
        "observations": [item for item in evidence.get("observations", ()) if item["id"] in observations],
        "actual_command": (None if command is None else
                           {key: command[key] for key in ("step_index", "action", "ok")}),
        "action_decision": action,
    }
    if row.get("verified") and effect["provenance"].get("control_profile") == TRACKED_EGRESS_CONTACT:
        output["direction_evidence"] = source_direction(row)["directions"]
    return output


def _host_validation(effect, row):
    return {
        "run_id": effect["provenance"]["run_id"], "slot": effect["provenance"]["slot"],
        "condition": effect["provenance"].get("condition"),
        "receipt": row.get("receipt"), "score_version": row.get("scoring_version"),
        "geometry": effect["native"], "error_m": effect["absolute_error"],
        "minimum_opening_m_in_window": effect["window"]["minimum_native_opening_m"],
        "native_open_held": effect["readiness"]["native_open_held"],
        "native_ready": effect["readiness"]["native"],
        "source_compliant": effect["source_compliant"],
        "violations": (row.get("native_score") or {}).get("process_violations", []),
        "failed_phase": row.get("failed_phase"), "failure_reason": row.get("failure_reason"),
    }


def project_pairs(endpoints, *, margins, resolution):
    """Project host-verified, licensed source endpoints; keep truth in a host ledger."""
    groups = defaultdict(dict)
    kinds = set()
    for row in endpoints:
        assignment = row["assignment"]
        kind = row["evidence_class"]
        partition = assignment["partition"]
        allowed = SOURCE_PARTITIONS if kind == "synthetic" else SOURCE_PARTITIONS - {FIXTURE_PARTITION}
        if kind not in ("synthetic", "native") or partition not in allowed or assignment["goal"] != INSPECTION:
            raise ValueError("Only licensed source partitions may supply opening-effect evidence")
        kinds.add(kind)
        cell = partition, assignment["seed"], assignment["condition"], assignment["goal"]
        action = assignment["u"]
        if action not in CANDIDATES or action in groups[cell]:
            raise ValueError(f"Register one receipt per candidate action: {cell}/{action}")
        groups[cell][action] = row
    if len(kinds) != 1:
        raise ValueError("Project one evidence class at a time")

    pairs, validations, costs = [], [], {}
    for cell, rows in sorted(groups.items()):
        if set(rows) != set(CANDIDATES):
            raise ValueError(f"Expected both registered actions for source cell: {cell}")
        ordered = [rows[action] for action in CANDIDATES]
        pair = matched_effect_pair(*ordered, margins=margins, resolution=resolution)
        public = {key: pair[key] for key in ("matched", "status", "first_different_command_step")}
        public["effects"] = []
        for effect, row in zip(pair["effects"], ordered, strict=True):
            public["effects"].append(_public_effect(effect, row))
            host = _host_validation(effect, row)
            validations.append(host)
            if run := host["run_id"]:
                cost = {key: row.get(key) for key in PORTABLE_COSTS}
                bound = {"slot": host["slot"], "receipt": host["receipt"], **cost}
                if costs.setdefault(run, bound) != bound:
                    raise ValueError(f"Conflicting source bindings for native run {run}")
        pairs.append(public)
    return {"schema": SCHEMA, "evidence_class": kinds.pop(), "pairs": pairs,
            "host_validation": validations, "cost_by_native_run": costs}


def _checked_pairs(bundle, phase, kind):
    if bundle.get("schema") != SCHEMA or bundle["evidence_class"] != kind:
        raise ValueError("The learner requires projections of one registered evidence class")
    allowed = PHASES[phase] | ({FIXTURE_PARTITION} if kind == "synthetic" else set())
    for pair in bundle["pairs"]:
        effects = pair["effects"]
        if [effect["action"] for effect in effects] != list(CANDIDATES):
            raise ValueError("Source projection requires a matched pair of registered actions")
        for effect in effects:
            where = effect["provenance"]
            if (where["partition"] not in allowed or where["goal"] != INSPECTION
                    or where["evidence_class"] != kind):
                raise ValueError(f"Source partition is invalid for {phase}")
    return bundle["pairs"]


def _fit_rows(bundle, phase, kind):
    for pair in _checked_pairs(bundle, phase, kind):
        if pair["matched"]:
            for effect in pair["effects"]:
                if effect["context"] in CONTEXTS:
                    if effect["status"] == "observed" and not effect["source_compliant"]:
                        yield _effect_row({**effect, "status": "execution_failed"})
                    else:
                        yield _effect_row(effect)


def _validated(bundle, phase, kind):
    pairs = _checked_pairs(bundle, phase, kind)
    host_rows = {(row["slot"], row["run_id"]): row for row in bundle["host_validation"]}
    if len(host_rows) != sum(len(pair["effects"]) for pair in pairs):
        raise ValueError("Host ledger must bind every original validation slot")
    cells = {}
    for pair in pairs:
        for effect in pair["effects"]:
            where = effect["provenance"]
            host = host_rows.get((where["slot"], where["run_id"]))
            if (host is None or where["scoring_version"] != host["score_version"]
                    or host["source_compliant"] != effect["source_compliant"]):
                raise ValueError("Public validation projection differs from the host evidence")
            if pair["matched"] and effect["context"] in CONTEXTS:
                cell = effect["context"], effect["action"]
                if cell in cells:
                    raise ValueError(f"One independent {phase} pair is required per public context")
                geometry = host["geometry"]
                native = (_shortfalls(*(geometry[key] for key in EFFECT_METRICS))
                          if all(geometry[key] is not None for key in EFFECT_METRICS) else (None, None))
                public = _effect_row(effect)
                # A known incomplete source request cannot confirm an enabled row.
                violations = tuple(host["violations"])
                if phase == "confirmation" and not host["source_compliant"]:
                    violations += ("source_request_incomplete",)
                cells[cell] = ValidationRow(
                    public, *native, host["native_open_held"], host["native_ready"], host["native_ready"], violations,
                )
    return [cells.get((context, action),
                      ValidationRow(EffectRow(None, f"missing:{phase}:{context}", context, action, "unknown")))
            for context in CONTEXTS for action in CANDIDATES]


def _identities(bundle):
    return {field: {effect["provenance"][field] for pair in bundle["pairs"] for effect in pair["effects"]
                    if effect["provenance"][field] is not None}
            for field in ("layout_id", "run_id")}


def _independent(*bundles):
    seen = {"layout_id": set(), "run_id": set()}
    for bundle in bundles:
        for key, values in _identities(bundle).items():
            if seen[key] & values:
                raise ValueError("Source partitions must use independent layouts and native runs")
            seen[key].update(values)


def _public_bundle(bundle):
    pairs = sorted(bundle["pairs"], key=lambda pair: tuple(
        (effect["provenance"]["partition"], effect["provenance"]["layout_id"],
         effect["provenance"]["run_id"] or "") for effect in pair["effects"]
    ))
    return {"schema": bundle["schema"], "evidence_class": bundle["evidence_class"], "pairs": pairs,
            **({"control_profiles": bundle["control_profiles"]} if bundle.get("control_profiles") else {})}


def direction_observations(bundle, *, run_ids=None):
    """Yield one observed source lane verdict per run, with no target evidence."""
    seen = set()
    for pair in bundle["pairs"]:
        if not pair["matched"]:
            continue
        for effect in pair["effects"]:
            run = effect["provenance"]["run_id"]
            if (run is None or run in seen or effect["status"] != "observed"
                    or not effect["source_compliant"] or effect["context"] not in CONTEXTS
                    or (run_ids is not None and run not in run_ids)):
                continue
            seen.add(run)
            geometry = effect.get("direction_evidence", {})
            for goal in DIRECTIONS:
                value = geometry.get(goal, {}).get("nominal_centerline_clear")
                if type(value) is bool:
                    yield effect["context"], effect["action"], goal, value


def _bind_directions(table, learning, selection, requirements):
    if requirements != direction_requirements():
        raise ValueError("Frozen retainer effects must use the published directional requirements")
    learned = defaultdict(list)
    for *cell, value in direction_observations(learning):
        learned[tuple(cell)].append(value)
    selected = {tuple(cell): value for *cell, value in direction_observations(selection)}
    table["direction_requirements"] = requirements
    for context, actions in table["rows"].items():
        for action, row in actions.items():
            eligibility = {}
            for goal in DIRECTIONS:
                cell = context, action, goal
                values = learned[cell]
                verdict = selected.get(cell)
                eligibility[goal] = verdict if len(values) >= 2 and all(value == verdict for value in values) else None
            row["directions"] = eligibility


def freeze_source(learning_bundle, selection_bundle, *, margins, evidence_class, prior_bundle=None,
                  c_profile=None, control_profile=None, high_minimums=None, directional_requirements=None):
    """Fit public data and independently mask supported rows with host validation."""
    if evidence_class not in ("native", "synthetic"):
        raise ValueError("Choose native or synthetic source evidence")
    independent = [learning_bundle, selection_bundle]
    if prior_bundle is not None:
        independent.append(prior_bundle)
    _independent(*independent)
    profiles = control_options({"c_profile": c_profile, "control_profile": control_profile})
    for bundle in independent:
        enrolled = bundle.get("control_profiles")
        if enrolled:
            if profiles and enrolled != profiles:
                raise ValueError("Freeze the same controller used by the licensed source runs")
            profiles = enrolled
    model = EffectModel(
        _design(margins, high_minimums=high_minimums),
        prior=() if prior_bundle is None else _fit_rows(prior_bundle, "prior", evidence_class),
        learning=_fit_rows(learning_bundle, "learning", evidence_class),
    )
    frozen = model.freeze(_validated(selection_bundle, "selection", evidence_class))
    if directional_requirements is not None:
        _bind_directions(frozen.table, learning_bundle, selection_bundle, directional_requirements)
    return {
        "version": EFFECT_VERSION, "source_schema": SCHEMA, "evidence_class": evidence_class, "margins_m": margins,
        "encoding": {"metric_order": list(EFFECT_METRICS), "shortfall_references_m": list(EFFECT_REFERENCE_M)},
        "table": frozen.table, "selection": frozen.selection, "fallback": "C",
        "goal_requirements": {goal: asdict(Requirement(*_shortfalls(*values), goal != INSPECTION))
                              for goal, values in GOAL_MINIMUMS.items()},
        "fit": {"prior": None if prior_bundle is None else _public_bundle(prior_bundle),
                "learning": _public_bundle(learning_bundle), "selection": _public_bundle(selection_bundle)},
        **({"sampling_high_minimums_m": high_minimums} if high_minimums is not None else {}),
        **profiles,
    }


def confirm_source(asset, confirmation_bundle):
    """Validate frozen support on new source data without changing fit or mask."""
    if asset.get("source_schema") != SCHEMA or asset["version"] != EFFECT_VERSION:
        raise ValueError("The selector was not frozen using licensed source projections")
    kind, fit = asset["evidence_class"], asset["fit"]
    _independent(*(bundle for bundle in fit.values() if bundle is not None), confirmation_bundle)
    if (confirmation_bundle.get("control_profiles")
            and confirmation_bundle["control_profiles"] != control_options(asset)):
        raise ValueError("Source confirmation uses a different registered controller")
    selector = FrozenSelector(
        _design(asset["margins_m"], high_minimums=asset.get("sampling_high_minimums_m")),
        asset["table"], asset["selection"],
        () if fit["prior"] is None else tuple(_fit_rows(fit["prior"], "prior", kind)),
        tuple(_fit_rows(fit["learning"], "learning", kind)),
    )
    result = selector.confirm(_validated(confirmation_bundle, "confirmation", kind))
    result["supported_rows"] = sum(len(row) for row in asset["table"]["rows"].values())
    if "direction_requirements" in asset["table"]:
        observed = {tuple(cell): value for *cell, value in direction_observations(confirmation_bundle)}
        checks = [
            {"context": context, "action": action, "goal": goal,
             "expected": value, "observed": observed.get((context, action, goal))}
            for context, actions in asset["table"]["rows"].items() for action, row in actions.items()
            for goal, value in row["directions"].items() if value is not None
        ]
        result["direction_confirmation"] = checks
        result["eligible"] &= bool(checks) and all(row["expected"] is row["observed"] for row in checks)
    return result


def save_bundle(root, bundle):
    freeze_json(root / "public.json", _public_bundle(bundle))
    freeze_json(root / "host.json", {key: bundle[key] for key in ("host_validation", "cost_by_native_run")})


def read_bundle(root):
    return {**read(root / "public.json"), **read(root / "host.json")}


def qualification(archive, out):
    """Export calibrated source and expose only the isolated-target admission disposition."""
    from geoevo import retainer_qualification as panel

    archive, out = archive.resolve(), out.resolve()
    config = read(archive / "registration.json")
    budget = read(archive / "budget.json")
    native = config["evidence_class"] == "native"
    if (budget["status"] != "closed" or budget["registration_id"] != config["id"]
            or budget["unresolved"] or budget["outstanding_reservation"]):
        raise ValueError("Settle the original qualification before licensing source evidence")
    if native and not config["independent_registration"]:
        raise ValueError("An independent native qualification is required")
    report = panel.read_frozen(archive, ["report"])
    statuses = {stage: decision["status"] for stage, decision in report["decisions"].items()}
    if statuses != budget["decisions"] or (native and report["registration_status"] != "authorized"):
        raise ValueError("Qualification authorization, frozen decisions or closed balance differ")
    development = report["decisions"].get(panel.DEVELOPMENT, {})
    margins = development.get("readout_error")
    resolution = config["stage_criteria"]["effect_resolution"]
    for stage in (panel.DEVELOPMENT, panel.SOURCE):
        if statuses.get(stage) == "passed":
            bundle = project_pairs(report["stages"][stage]["rows"], margins=margins, resolution=resolution)
            bundle["control_profiles"] = control_options(config)
            save_bundle(out / stage, bundle)
    admission = {
        "schema": SCHEMA, "qualification_id": config["id"], "evidence_class": config["evidence_class"],
        "p1_admitted": native and all(statuses.get(stage) == "passed" for stage in panel.SLOTS),
        "disposition": ("passed" if all(statuses.get(stage) == "passed" for stage in panel.SLOTS) else
                        "not_qualified"),
        "margins_m": margins, "resolution_m": resolution,
        "definitions": qualification_definitions(config),
    }
    freeze_json(out / "admission.json", admission)
    # Only the host needs all prior layout identities and the resource balance.
    freeze_json(out / "admission-host.json", {
        "qualification_archive": str(archive), "qualification_id": config["id"],
        "excluded_layouts": sorted(set(config["formal_excluded_seeds"]) |
                                   {seed for seeds in config["layouts"].values() for seed in seeds}),
        "project_remaining": budget["project_remaining"],
    })
    return admission


def historical(path):
    """Preserve uncertain legacy handoff data as audit evidence, outside effect fitting."""
    from geoevo.workorder_archive import readback

    row = read(path)
    if row.get("evidence_class") != "historical_native" or not row["original"].get("score_reproduced"):
        raise ValueError("Use a verified historical retainer archive readback")
    restored = readback("retainer", retainer_request=Path(row["original"]["receipt"]).parent.name)
    if restored["original"]["run_id"] != row["original"]["run_id"]:
        raise ValueError("Historical record differs from the original native identity")
    effect = project_effect(restored)
    result = _public_effect(effect, restored)
    result["provenance"]["goal"] = restored["original"]["goal"]
    result["window"]["valid_through_step"] = (effect["window"]["handoff"] or {}).get("valid_through_step")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    licensed = commands.add_parser("qualification")
    licensed.add_argument("--archive", type=Path, required=True)
    licensed.add_argument("--out", type=Path, required=True)
    old = commands.add_parser("historical")
    old.add_argument("--report", type=Path, required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--learning", type=Path, required=True)
    frozen.add_argument("--selection", type=Path, required=True)
    frozen.add_argument("--margins", type=Path, required=True)
    frozen.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("confirm")
    check.add_argument("--asset", type=Path, required=True)
    check.add_argument("--confirmation", type=Path, required=True)
    deploy = commands.add_parser("compile")
    deploy.add_argument("--asset", type=Path, required=True)
    deploy.add_argument("--confirmation", type=Path, required=True)
    deploy.add_argument("--program", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "qualification":
        result = qualification(args.archive, args.out)
    elif args.action == "historical":
        result = historical(args.report)
    elif args.action == "freeze":
        learning = read_bundle(args.learning)
        result = freeze_source(learning, read_bundle(args.selection), margins=read(args.margins),
                               evidence_class=learning["evidence_class"])
        freeze_json(args.out / "selector.json", result)
    elif args.action == "confirm":
        result = confirm_source(read(args.asset), read_bundle(args.confirmation))
    else:
        asset = read(args.asset)
        confirmation = confirm_source(asset, read_bundle(args.confirmation))
        if not confirmation["eligible"]:
            raise ValueError("Independent source confirmation failed for a deployed row")
        write_frozen(args.program, compile_frozen(asset).encode())
        result = {"program": str(args.program), "confirmation": confirmation}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
