"""Traceable retainer effects and source-only frozen selection."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict
from inspect import getsource
import json
import math
from pathlib import Path

import numpy as np

from cap_harness.runtime import _ProgramValidator
from geoevo import experiments
from geoevo.alignment_learning import (
    ARMS,
    PAIR_COST,
    EffectDesign,
    EffectModel,
    EffectRow,
    Requirement,
    ValidationRow,
    alignment_accepts,
    alignment_frozen_decision,
)
from geoevo.comparison_evidence import action_comparison, endpoint, match_entry
from geoevo.m3_supplement import read, write_frozen
from geoevo.open_pilot import _stage_lock
from geoevo.retainer_directional import WORKER_MODULE, public_workorder
from geoevo.retainer_directional_policy import (
    CANDIDATES,
    CORRIDOR_OUTER_M,
    CORRIDOR_X_M,
    CORRIDOR_Z_MAX_M,
    CORRIDOR_Z_MIN_M,
    INSPECTION,
    LEFT,
    MIN_OPEN_M,
    RIGHT,
    STABLE_STEPS,
    source_for,
)
from geoevo.retainer_directional_score import score
from geoevo.task_intake import workorder_request

VERSION = "retainer-effects-v2"
EFFECT_METRICS = ("opening_m", "clearance_m")
CONTEXTS = ("low_y", "high_y")
SOURCE_PARTITIONS = {
    "synthetic": {"directional-fixture", "source-development", "source-qualification"},
    "native": {"source-development", "source-qualification"},
}
# The two distances are converted to shortfalls for the shared upper-bound model.
# Both encoded coordinates still have units of metres.
EFFECT_REFERENCE_M = (.120, .400)
MIN_CLEARANCE_M = .075
GOAL_MINIMUMS = {INSPECTION: (MIN_OPEN_M, .060), LEFT: (MIN_OPEN_M, MIN_CLEARANCE_M),
                 RIGHT: (MIN_OPEN_M, MIN_CLEARANCE_M)}
PROXY_MINIMUMS = {
    "wide": GOAL_MINIMUMS[INSPECTION], "position": (.088, .060),
    "yaw": (MIN_OPEN_M, .162), "mixed": (.088, .162),
}
FIXTURE_MARGINS = {"opening_m": .002, "clearance_m": .002}
FIXTURE_RESOLUTION = {"opening_m": .004, "clearance_m": .002}
FIXTURE_WORKER = "geoevo.retainer_effects"
FIXTURE_LAYOUT_Y = {
    721: .020, 722: .023, 723: .026, 724: .019, 725: .025,
    731: .035, 732: .037, 733: .040, 734: .034, 735: .041, 741: .038,
}
FIXTURE_CATALOGUE = {"low_y": (721, 722), "high_y": (731, 732)}
FIXTURE_INDEPENDENT = {"low_y": (724, 725), "high_y": (734, 735)}
FIXTURE_SELECTION = {"low_y": 723, "high_y": 733}


def retainer_context(payload, valid):
    """Bind to the visible closed-entry payload position in the robot base."""
    if not valid or payload is None or not .005 <= payload[1] <= .055:
        return None
    return "low_y" if payload[1] < .030 else "high_y"


def _read_status(reading):
    if reading is None or reading.get("valid") is False:
        return "missing_read"
    sampled, available = reading.get("sampled_step"), reading.get("available_step")
    if sampled is None or available is None or reading.get("valid") is not True:
        return "unverified"
    return "timely" if sampled == available else "late"


def _projected_clearance(values):
    return math.dist(values["hand"][:2], values["payload"][:2])


def _ingress_effect(evidence, witness, native_rows):
    handoff = evidence["handoff"]
    if handoff is None:
        return None
    ingress = next((item for item in evidence["decisions"] if item["phase"] == "directional_ingress"), {})
    observed = next((item for item in evidence["observations"] if item["id"] == ingress.get("observation_id")), None)
    status = ingress.get("read_status", "unverified")
    if status == "timely":
        status = _read_status(observed)
    native, public = None, None
    side, checked = witness["direction_from_y"], handoff["checked_step"]
    if type(checked) is int and 0 <= checked < len(native_rows):
        x, y, z = native_rows[checked]["hand_from_payload_m"]
        native = {"outer_slack_m": side * y - CORRIDOR_OUTER_M,
                  "lateral_slack_m": CORRIDOR_X_M - abs(x),
                  "vertical_slack_m": min(z - CORRIDOR_Z_MIN_M, CORRIDOR_Z_MAX_M - z)}
    if status == "timely" and observed is not None:
        hand, payload = (observed["values"][field] for field in ("hand", "payload"))
        public = {"outer_slack_m": side * (hand[1] - payload[1]) - CORRIDOR_OUTER_M,
                  "lateral_slack_m": CORRIDOR_X_M - abs(hand[0] - payload[0])}
    return {"read_status": status, "observation_id": None if observed is None else observed["id"],
            "public": public, "native": native, "actual_crossing_step": witness["entry_step"]}


def project_effect(row):
    """Project the compared opening effect without manufacturing unavailable evidence."""
    original = row.get("original") or row
    kind = row.get("evidence_class", "native")
    evidence = row.get("workorder_execution") or row.get("execution") or {}
    assignment = row.get("assignment") or row
    action = assignment.get("u", row.get("planned_u"))
    run_id = original.get("run_id")
    result = {
        "status": row.get("state") or "unresolved", "action": action, "context": None,
        "read_status": "unverified", "action_status": "unverified",
        "source_compliant": assignment.get("goal") == INSPECTION and row.get("success") is True,
        "public": dict.fromkeys(EFFECT_METRICS), "native": dict.fromkeys(EFFECT_METRICS),
        "absolute_error": dict.fromkeys(EFFECT_METRICS),
        "window": {"begin_step": None, "end_step": None, "minimum_native_opening_m": None,
                   "handoff": evidence.get("handoff")},
        "ingress": None,
        "readiness": {"public_open_held": None, "native_open_held": None, "public": None, "native": None,
                      "actual_ingress_step": None, "successor_success": None},
        "provenance": {
            "evidence_class": kind, "run_id": run_id, "receipt": original.get("receipt"),
            "pair": original.get("pair"), "trace": row.get("trace"), "slot": assignment.get("slot"),
            "layout_id": (None if assignment.get("seed") is None else str(assignment["seed"])),
            "partition": assignment.get("partition"), "goal": assignment.get("goal"),
            "condition": assignment.get("condition"),
            "scoring_version": original.get("scoring", row.get("scoring_version")),
            "observations": [], "action_index": None,
        },
        "cost_steps": original.get("steps"),
        "cost": {
            "steps": original.get("steps"), "tool_calls": original.get("tool_calls"),
            "simulator_s": original.get("simulator_s"), "wall_s": original.get("wall_s"),
        },
    }
    if kind == "historical_native":
        result["status"] = "historical_unknown"
        terminal = evidence.get("terminal") or {}
        result["readiness"]["successor_success"] = terminal.get("successor_success")
        return result
    if not row.get("verified"):
        return result
    if evidence.get("run_id") != run_id or evidence.get("case_id") != assignment.get("slot"):
        result["status"] = "mismatched"
        return result
    pair = read(Path(row["pair"]))
    witness = row["native_score"]
    native_rows = pair["host_evaluation"]["final"]["directional_samples"]
    result["ingress"] = _ingress_effect(evidence, witness, native_rows)
    result["readiness"].update(actual_ingress_step=witness["entry_step"],
                               successor_success=witness["successor_success"])
    observations = {item["id"]: item for item in evidence["observations"]}
    diagnostics = pair.get("public_policy_diagnostics") or {}
    hold = diagnostics.get("opening_hold") or {}
    if "control_profile" in diagnostics:
        result["provenance"]["control_profile"] = diagnostics["control_profile"]
    if action not in CANDIDATES:
        opening = next((item for item in observations.values()
                        if item["id"].startswith("opening_hold_") and item["available_step"] == hold.get("step")), None)
        action = None if opening is None else opening["id"].rsplit("_", 1)[-1]
    attempt = next((item for item in evidence["decisions"] if item["phase"] == f"push_{action}"), None)
    if attempt is None:
        result["status"] = "not_reached"
        return result
    result["action_status"] = attempt["action_status"]
    result["provenance"].update(action_index=attempt["actual_action_index"], effective_action=action)
    entry = observations.get(attempt["observation_id"])
    entry_status = _read_status(entry)
    if attempt["read_status"] in ("late", "missing_read"):
        entry_status = attempt["read_status"]
    result["read_status"] = entry_status
    if entry_status != "timely":
        result["status"] = entry_status
        return result
    result["context"] = retainer_context(entry["values"]["payload"], entry["values"]["opening"] == 0.)
    if attempt["action_status"] != "executed":
        result["status"] = attempt["action_status"]
        return result
    name = f"opening_hold_{action}"
    before, after = observations.get(name + "_before_hold"), observations.get(name)
    if before is None or after is None:
        result.update(status="missing_read", read_status="missing_read")
        return result
    result["provenance"]["observations"] = [entry["id"], before["id"], after["id"]]
    begin, end = before["available_step"], after["available_step"]
    result["window"].update(begin_step=begin, end_step=end)
    if not (
        type(begin) is int and type(end) is int and 0 <= begin <= end < len(native_rows)
        and end - begin >= STABLE_STEPS and end == witness["held_open_step"]
        and attempt["actual_action_index"] <= begin
    ):
        result["status"] = "mismatched"
        return result
    first_native, last_native = native_rows[begin], native_rows[end]
    result["window"]["minimum_native_opening_m"] = min(
        sample["minimum_travel_m"] for sample in native_rows[begin:end + 1]
    )
    result["native"].update(
        opening_m=min(first_native["travel_m"], last_native["travel_m"]),
        clearance_m=min(math.hypot(*sample["hand_from_payload_m"][:2]) for sample in (first_native, last_native)),
    )
    native_stable = witness["predecessor_met"]
    result["readiness"].update(native_open_held=native_stable,
                               native=native_stable and result["native"]["clearance_m"] >= MIN_CLEARANCE_M)
    reads = tuple(map(_read_status, (before, after)))
    if reads != ("timely", "timely"):
        status = next(item for item in ("missing_read", "late", "unverified") if item in reads)
        result.update(status=status, read_status=status)
        return result
    values = before["values"], after["values"]
    result["public"].update(opening_m=min(item["opening"] for item in values),
                            clearance_m=min(map(_projected_clearance, values)))
    for metric in EFFECT_METRICS:
        result["absolute_error"][metric] = abs(result["public"][metric] - result["native"][metric])
    public_stable = hold["public_ready"]
    result["readiness"].update(public_open_held=public_stable,
                               public=public_stable and result["public"]["clearance_m"] >= MIN_CLEARANCE_M)
    result.update(status="observed", read_status="timely")
    return result


def _bounds(values):
    return (values.keys() == set(EFFECT_METRICS)
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in values.values()))


def matched_effect_pair(left, right, *, margins=None, resolution=None):
    """Require independent resets from the same entry and compare native commands."""
    if (margins is None) != (resolution is None) or (
        margins is not None and (not _bounds(margins) or not _bounds(resolution))
    ):
        raise ValueError("Pair separation needs frozen readout bounds and task resolution")
    rows = sorted((left, right), key=lambda row: (row.get("assignment") or row).get("u", row.get("planned_u", "")))
    effects = [project_effect(row) for row in rows]
    result = {"matched": False, "status": "unresolved", "effects": effects, "differences": {},
              "first_different_command_step": None}
    if not all(row.get("verified") for row in rows):
        return result
    if any(effect["status"] == "mismatched" for effect in effects):
        return {**result, "status": "mismatched", "reason": "Effect and native receipt disagree"}
    if [effect["action"] for effect in effects] != list(CANDIDATES):
        return {**result, "status": "mismatched", "reason": "Different candidate menu"}
    if len({effect["provenance"]["run_id"] for effect in effects}) != 2:
        return {**result, "status": "mismatched", "reason": "Same native run in both candidate roles"}
    entry = match_entry(*rows, before_q=True)
    if not entry["matched"]:
        return {**result, "status": "mismatched", "reason": entry["reason"]}
    commands = action_comparison(*rows)
    divergence = commands["first_different_command_step"]
    positions = [effect["provenance"]["action_index"] for effect in effects]
    if all(index is not None for index in positions) and (divergence is None or divergence != min(positions)):
        return {**result, "status": "mismatched", "reason": "Actual compared push differs from matched prefix",
                **commands}
    if not all(effect["status"] == "observed" for effect in effects):
        return {**result, "matched": True, "status": "effect_unavailable", **commands}
    for metric in EFFECT_METRICS:
        delta = effects[1]["public"][metric] - effects[0]["public"][metric]
        native_delta = effects[1]["native"][metric] - effects[0]["native"][metric]
        interval = None if margins is None else [delta - 2 * margins[metric], delta + 2 * margins[metric]]
        calibrated = None if margins is None else all(
            effect["absolute_error"][metric] <= margins[metric] for effect in effects
        )
        direction = 0
        if calibrated:
            if interval[0] > resolution[metric] and native_delta > resolution[metric]:
                direction = 1
            elif interval[1] < -resolution[metric] and native_delta < -resolution[metric]:
                direction = -1
        result["differences"][metric] = {"delta": delta, "native_delta": native_delta, "interval": interval,
                                          "calibrated": calibrated, "direction": direction}
    return {**result, "matched": True, "status": "observed", **commands}


def _shortfalls(opening, clearance):
    return max(0., EFFECT_REFERENCE_M[0] - opening), max(0., EFFECT_REFERENCE_M[1] - clearance)


def _design(margins, *, high_minimums=None):
    if not _bounds(margins):
        raise ValueError("Retainer selection needs both frozen measurement margins")
    # Keep deployment acceptance thresholds on category boundaries so source
    # mass and direct support make the same decision on public work orders.
    goals = tuple(_shortfalls(*values) for values in GOAL_MINIMUMS.values())
    edges = tuple(tuple(sorted({shortfalls[index] - margin for shortfalls in goals
                                if shortfalls[index] >= margin}))
                  for index, margin in enumerate(margins[key] for key in EFFECT_METRICS))
    proxy = PROXY_MINIMUMS
    if high_minimums is not None:
        if not _bounds(high_minimums):
            raise ValueError("Register finite opening and clearance proxy minimums")
        opening, clearance = (high_minimums[key] for key in EFFECT_METRICS)
        if not (MIN_OPEN_M < opening < EFFECT_REFERENCE_M[0] and MIN_CLEARANCE_M < clearance < EFFECT_REFERENCE_M[1]):
            raise ValueError("Higher source proxy minimums must lie within the effect representation")
        proxy = {"wide": PROXY_MINIMUMS["wide"], "position": (opening, .060),
                 "yaw": (MIN_OPEN_M, clearance), "mixed": (opening, clearance)}
    return EffectDesign(
        CONTEXTS, tuple(CANDIDATES),
        {key: Requirement(*_shortfalls(*values), key != "wide") for key, values in proxy.items()},
        margins["opening_m"], margins["clearance_m"], (55, 100, 150), *edges,
    )


def _effect_row(effect):
    where = effect["provenance"]
    layout = where["layout_id"]
    status = {"observed": "observed", "late": "missing_read", "missing_read": "missing_read",
              "not_reached": "not_reached", "execution_failed": "action_failed"}.get(effect["status"], "unknown")
    readiness = effect["readiness"]
    values = effect["public"]
    opening, clearance = _shortfalls(*[values[key] for key in EFFECT_METRICS]) if status == "observed" else (None, None)
    return EffectRow(where["run_id"], layout, effect["context"], effect["action"], status,
                     opening, clearance, readiness["public_open_held"],
                     readiness["public"], effect["cost_steps"], effect["source_compliant"],
                     readiness["public"] is True, layout)


def _source_rows(pairs, kind, stage):
    allowed = SOURCE_PARTITIONS.get(kind, set())
    partition = "source-development" if stage == "learning" else "source-qualification"
    rows = []
    for pair in pairs:
        for effect in pair["effects"]:
            where = effect["provenance"]
            if (where["evidence_class"] != kind or where["goal"] != INSPECTION
                    or where["partition"] not in allowed & {partition, "directional-fixture"}):
                raise ValueError("Only the registered source partition can fit or select retainer effects")
            if pair["matched"] and effect["context"] in CONTEXTS:
                rows.append(effect)
    return rows


def freeze(learning, selection, *, margins, evidence_class):
    """Fit paired source runs and independently mask support with source qualification."""
    if evidence_class not in SOURCE_PARTITIONS:
        raise ValueError("Retainer selector needs one registered evidence class")
    learning = tuple(learning)
    selection = tuple(selection)
    design = _design(margins)
    training = _source_rows(learning, evidence_class, "learning")
    selected = _source_rows(selection, evidence_class, "selection")
    learning_layouts = {item["provenance"]["layout_id"] for item in training}
    selection_layouts = {item["provenance"]["layout_id"] for item in selected}
    if learning_layouts & selection_layouts:
        raise ValueError("Learning and selection must use independent retainer layouts")
    by_cell = {}
    for item in selected:
        cell = item["context"], item["action"]
        if cell in by_cell:
            raise ValueError("Register exactly one retainer selection pair per public context")
        row = _effect_row(item)
        geometry = item["native"]
        observed = all(geometry[key] is not None for key in EFFECT_METRICS)
        native_geometry = _shortfalls(*[geometry[key] for key in EFFECT_METRICS]) if observed else (None, None)
        ready = item["readiness"]
        by_cell[cell] = ValidationRow(row, *native_geometry, ready["native_open_held"], ready["native"], ready["native"])
    for context in CONTEXTS:
        for action in CANDIDATES:
            by_cell.setdefault((context, action),
                               ValidationRow(EffectRow(None, f"missing:{context}", context, action, "unknown")))
    fitted = EffectModel(design, learning=[_effect_row(effect) for effect in training])
    frozen = fitted.freeze(by_cell.values())
    return {
        "version": VERSION, "evidence_class": evidence_class, "margins_m": margins,
        "encoding": {"metric_order": list(EFFECT_METRICS), "shortfall_references_m": list(EFFECT_REFERENCE_M)},
        "table": frozen.table, "selection": frozen.selection, "fallback": "C",
        "goal_requirements": {goal: asdict(Requirement(*_shortfalls(*values), goal != INSPECTION))
                              for goal, values in GOAL_MINIMUMS.items()},
        "learning": sorted(learning, key=lambda pair: tuple(e["provenance"]["run_id"] or "" for e in pair["effects"])),
        "selection_evidence": sorted(selection, key=lambda pair: tuple(e["provenance"]["run_id"] or "" for e in pair["effects"])),
    }


_SELECTOR = """
def select_retainer_opening(report, goal):
    reading = read_opening(report, get_observation("agentview"), "frozen_entry")
    valid = reading["sampled_step"] == reading["step"] and reading["opening_m"] == 0.
    context = retainer_context(reading["payload_m"], valid)
    choice = alignment_frozen_decision(retainer_table, context, retainer_goals[goal], context is not None)
    return {**choice, "context": context, "observation_id": reading["id"]}
"""


def directional_frozen_decision(table, context, requirements, goal, valid):
    """Apply independently supported lane availability to the shared ranker."""
    allowed = None
    if goal in table.get("direction_requirements", {}):
        allowed = [action for action, row in table["rows"].get(context, {}).items()
                   if row["directions"].get(goal) is True]
    return alignment_frozen_decision(table, context, requirements[goal], valid, allowed)


def compile_frozen(asset):
    """Compile the supported table into the normal directional C execution shell."""
    if asset["version"] != VERSION or asset["fallback"] != "C":
        raise ValueError("Unknown retainer frozen selection contract")
    table = json.loads(json.dumps(asset["table"], sort_keys=True, allow_nan=False))
    goals = json.loads(json.dumps(asset["goal_requirements"], sort_keys=True, allow_nan=False))
    profile = {key: asset[key] for key in ("c_profile", "control_profile") if asset.get(key)}
    reader = _SELECTOR
    if {"c_profile", "control_profile"} <= profile.keys():
        reader = reader.replace('read_opening(report, get_observation("agentview"), "frozen_entry")',
                                'fresh_opening(report, "frozen_entry")')
    direction_sources = ()
    if "direction_requirements" in table:
        from geoevo.retainer_direction_review import direction_requirements

        if table["direction_requirements"] != direction_requirements():
            raise ValueError("Frozen selector differs from the published directional work orders")
        reader = reader.replace('alignment_frozen_decision(retainer_table, context, retainer_goals[goal], context is not None)',
                                'directional_frozen_decision(retainer_table, context, retainer_goals, goal, context is not None)')
        direction_sources = (getsource(directional_frozen_decision),)
    selector = "\n\n".join((
        f"retainer_table = {table!r}",
        f"retainer_goals = {goals!r}",
        getsource(alignment_accepts),
        getsource(alignment_frozen_decision),
        getsource(retainer_context),
        *direction_sources,
        reader,
    ))
    source = source_for("C", selector_source=selector, **profile)
    tree = ast.parse(source)
    _ProgramValidator().visit(tree)
    compile(tree, "retainer-frozen.py", "exec")
    return source


def _support_forecast(training, available, rounds_left, selection_contexts):
    support = Counter((row["context"], row["action"]) for row in training
                      if row["status"] == "observed" and row["source_compliant"])
    return [
        {"context": context, "action": action, "observed_support": support[context, action],
         "remaining_matched_layouts": len(available[context]), "rounds_left": rounds_left,
         "independent_selection_registered": context in selection_contexts,
         "can_reach_support": (context in selection_contexts
                               and support[context, action] + min(rounds_left, len(available[context])) >= 2)}
        for context in CONTEXTS for action in CANDIDATES
    ]


def audit_rounds(arm, catalogue, acquire, *, max_slots, margins, evidence_class, selection_contexts):
    """Use only earlier outcomes, recording whether ranked pairs can reach support."""
    if type(max_slots) is not int or max_slots < 0 or max_slots % PAIR_COST:
        raise ValueError("Retainer sampling allocates complete paired slots")
    if not catalogue.keys() <= set(CONTEXTS) or not set(selection_contexts) <= set(CONTEXTS):
        raise ValueError("Sampling must use registered public contexts")
    available = {context: list(catalogue.get(context, ())) for context in CONTEXTS}
    layout_ids = [layout for layouts in available.values() for layout in layouts]
    if len(layout_ids) != len(set(layout_ids)):
        raise ValueError("Sampling layout identities must be independent")
    design = _design(margins)
    pairs = []
    rounds = []
    total_rounds = max_slots // PAIR_COST
    for number in range(total_rounds):
        choices = {context: tuple(CANDIDATES) for context, layouts in available.items() if layouts}
        if not choices:
            break
        prior = _source_rows(pairs, evidence_class, "learning")
        model = EffectModel(design, learning=list(map(_effect_row, prior)))
        ranking = model.rank_pairs(arm, choices)
        context = ranking[0].context
        before = _support_forecast(prior, available, total_rounds - number, selection_contexts)
        layout = available[context].pop(0)
        pair = acquire(context, layout)
        if any(effect["provenance"]["layout_id"] != str(layout)
               or effect["context"] not in (None, context) for effect in pair["effects"]):
            raise ValueError("Observed source layout contradicts the registered acquisition")
        pairs.append(pair)
        after = _support_forecast(_source_rows(pairs, evidence_class, "learning"), available,
                                  total_rounds - number - 1, selection_contexts)
        rounds.append({"round": number + 1, "ranking": list(map(asdict, ranking)), "chosen_layout": layout,
                       "before": before, "after": after, "pair_status": pair["status"],
                       "run_ids": [effect["provenance"]["run_id"] for effect in pair["effects"]]})
    return {"arm": arm, "registered_slots": max_slots, "registered_layouts": list(layout_ids),
            "slots_used": PAIR_COST * len(pairs),
            "rounds": rounds}, pairs


def _fixture_worker(case):
    """Create the registered synthetic layout and enter the ordinary directional episode."""
    from geoevo import retainer_directional_fixture as fixture
    from geoevo.retainer_directional import execute

    request = experiments.ExperimentRequest.from_dict(read(case / "request.json"))
    if (request.partition != "directional-fixture" or request.seed not in FIXTURE_LAYOUT_Y
            or request.workorder != public_workorder(request.goal)):
        raise ValueError("Retainer effects worker accepts only registered synthetic work orders")
    delta = np.array([0., FIXTURE_LAYOUT_Y[request.seed] - fixture.CLOSED_PAYLOAD[1], 0.])
    fixture.CLOSED_PAYLOAD = fixture.CLOSED_PAYLOAD + delta
    fixture.CLOSED_TAB = fixture.CLOSED_TAB + delta
    execute(request, case, adapter_factory=fixture.FixtureAdapter)


def _fixture_endpoints(root, seed, condition, goal, programs):
    expected, pending = [], []
    for label, (action, source) in programs.items():
        request = workorder_request(
            WORKER_MODULE, public_workorder(goal), slot=f"{seed}-{condition}-{goal}-{label}", seed=seed,
            condition=condition, partition="directional-fixture", q="closed_entry", u=action,
        )
        case = root / request.slot
        frozen = root / "programs" / f"{label}.py"
        write_frozen(frozen, source.encode())
        if not case.exists():
            pending.append((request, source))
        expected.append((request, case, frozen))
    if pending:
        experiments.collect_pairs(pending, root, workers=2, worker_module=FIXTURE_WORKER)
    rows = []
    for request, case, frozen in expected:
        path = case / "receipt.json"
        assignment = request.to_dict()
        row = (endpoint(path, assignment=assignment, program=frozen, score=score, evidence_class="synthetic")
               if path.is_file() else {"state": "unresolved", "evidence_class": "synthetic"})
        rows.append({**row, "assignment": assignment})
    return rows


def rehearse(root, *, historical=None):
    """Run or replay the evidence replacement and four budgeted sampling arms."""
    root = root.resolve()
    options = {"margins": FIXTURE_MARGINS, "evidence_class": "synthetic"}
    programs = {action: (action, source_for(action)) for action in CANDIDATES}

    def acquire(condition, seed):
        return matched_effect_pair(
            *_fixture_endpoints(root, seed, condition, INSPECTION, programs),
            margins=FIXTURE_MARGINS, resolution=FIXTURE_RESOLUTION,
        )

    def audit(arm, condition, catalogue, selected):
        return audit_rounds(
            arm, catalogue, lambda _context, seed: acquire(condition, seed),
            max_slots=2 * sum(map(len, catalogue.values())), selection_contexts=selected, **options,
        )

    with _stage_lock(root):
        write_frozen(root / "fixture-plan.json", json.dumps({
            "evidence_class": "synthetic", "physical_launches": 0, "model_entries": 0,
            "source_layouts": FIXTURE_CATALOGUE, "selection_layouts": FIXTURE_SELECTION, "target_layout": 741,
            "layout_y_m": FIXTURE_LAYOUT_Y, "arms": ARMS, "independent_budget_layouts": FIXTURE_INDEPENDENT,
        }, indent=2, sort_keys=True).encode())
        selected = {context: acquire("retained", seed) for context, seed in FIXTURE_SELECTION.items()}
        arms = {}
        for arm in ARMS:
            audit_report, pairs = audit(arm, "retained", FIXTURE_CATALOGUE, FIXTURE_SELECTION)
            selector = freeze(pairs, selected.values(), **options)
            arms[arm] = {**audit_report, "frozen_support": selector["selection"]}
            if arm == "DEC":
                learned = pairs
                default = selector
        returning_audit, returning = audit(
            "DEC", "returning", {"high_y": FIXTURE_CATALOGUE["high_y"]}, {"high_y"},
        )
        independent_audit, independent = audit("BAL", "retained", FIXTURE_INDEPENDENT, FIXTURE_SELECTION)
        independent_selector = freeze(independent, selected.values(), **options)
        selectors = {
            "retained-evidence": default,
            "returning-evidence": freeze(returning, [acquire("returning", FIXTURE_SELECTION["high_y"])], **options),
            "low-only-evidence": freeze(learned, [selected["low_y"]], **options),
        }
        target_sources = {}
        for label, selector in selectors.items():
            write_frozen(root / "selectors" / f"{label}.json",
                         json.dumps(selector, indent=2, sort_keys=True, allow_nan=False).encode())
            target_sources[label] = ("C", compile_frozen(selector))
        target_sources["baseline-C"] = ("C", source_for("C"))
        targets = _fixture_endpoints(root, 741, "returning", LEFT, target_sources)
        if not all(row.get("verified") for row in targets):
            raise ValueError("Retainer selector rehearsal lacks an original fixture terminal")
        for row in targets:
            diagnostics = read(Path(row["pair"]))["public_policy_diagnostics"]
            row["frozen_selection"] = diagnostics.get("frozen_selection")
            row["opening_actions"] = [attempt["candidate"] for attempt in diagnostics["opening_attempts"]
                                      if attempt["actual_action_index"] is not None]
            row["effect"] = project_effect(row)
        retained, replacement, fallback, baseline = targets
        interventions = {}
        for label, row in (("changed_source", replacement), ("unsupported_context", fallback),
                           ("same_data_fixed_c", baseline)):
            match = match_entry(retained, row, before_q=True)
            interventions[label] = {"matched_entry": match,
                                    "action_comparison": action_comparison(retained, row) if match["matched"] else None}
        source_receipts = {effect["provenance"]["run_id"]: effect for pair in
                           (*learned, *selected.values(), *returning, *independent,
                            *selectors["returning-evidence"]["selection_evidence"])
                           for effect in pair["effects"] if effect["provenance"]["run_id"]}
        source_ids = {
            label: sorted({effect["provenance"]["run_id"] for pair in pairs for effect in pair["effects"]
                           if effect["provenance"]["run_id"]})
            for label, pairs in (("same_data", (*learned, *selected.values())),
                                 ("common_selection", selected.values()))
        }
        report = {
            "version": VERSION, "evidence_class": "synthetic", "physical_launches": 0, "model_entries": 0,
            "fixture_source_runs": len(source_receipts), "fixture_target_runs": len(targets),
            "fixture_control_steps": (sum(e["cost_steps"] or 0 for e in source_receipts.values())
                                      + sum(row["steps"] for row in targets)),
            "sampling": arms, "returning_sampling": returning_audit,
            "source_receipts": source_receipts, "same_data_source_run_ids": source_ids["same_data"],
            "independent_budget": {
                "arms": {"DEC": arms["DEC"], "BAL": {**independent_audit,
                                                      "frozen_support": independent_selector["selection"]}},
                "common_selection_source_run_ids": source_ids["common_selection"],
            },
            "selectors": {label: str(root / "selectors" / f"{label}.json") for label in selectors},
            "targets": targets, "interventions": interventions,
            "historical": None if historical is None else project_effect(read(historical)),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker and args.output_root is not None and args.archive is None:
        _fixture_worker(args.output_root)
    elif args.archive is not None and not args.worker:
        print(json.dumps(rehearse(args.archive, historical=args.historical), indent=2, allow_nan=False))
    else:
        parser.error("An offline rehearsal requires --archive")


if __name__ == "__main__":
    main()
