"""Frozen source, first delivery and action-only intervention gates for batch 10."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import mean

from geoevo import v3_batch10_source as source
from geoevo import v3_batch10_target as target
from geoevo.alignment_study import freeze_json
from geoevo.comparison_evidence import match_entry
from geoevo.m3_supplement import read
from geoevo.v3_batch10_consumer import (
    first_commitment,
    freeze_effects,
    replace_context,
    replacement_cells,
)

MODULES = (__name__, target.__name__, "geoevo.v3_batch10_consumer", "geoevo.alignment_learning")
CONTROLS = ("LIBRARY", "EFFECTS", "C")
MIN_STEP_GAIN = 20
PLACEMENT_MARGIN_M = .005
SPEED_MARGIN_M_PER_S = .005
TERMINAL = {"compliant", "failed", "violation"}
ENTRY_FIELDS = ("evidence_class", "seed", "goal", "condition", "partition", "repeat", "limits", "scoring_version", "pair", "run")
SOURCE_FIT = "source_fit_passed"
SOURCE_CONFIRMED = "source_confirmation_passed"
TARGET_GATE = {"full_gain": "target_full_gain", "equal_quality_cost": "target_equal_quality_cost"}
REFERENCE_SUPPLEMENT = "target-reference-supplement"
REFERENCE_ARBITRATION = "target-reference-arbitration"
SOURCE_ARBITRATION = "pilot-arbitration-"


def _closed(batch, stage, decision=None):
    path = batch / stage / "budget.json"
    if not path.is_file():
        raise ValueError(f"Close {stage} before advancing")
    budget = read(path)
    if (budget["status"] != "closed" or budget["decision"] == "pending"
            or (decision is not None and budget["decision"] != decision)):
        raise ValueError(f"The closed {stage} decision does not enable this stage")
    return budget


def _development(batch):
    for face in (2, 1):
        stage = f"source-development-{face}"
        if (batch / stage / "budget.json").is_file():
            _closed(batch, stage, "source_gate_passed")
            profile = read(batch / stage / "registration.json")["profile"]
            if profile == source.REVISED_PROFILE and (batch / "source-arbitration-delegation.json").is_file():
                return source.ARBITRATED_PROFILE
            return profile
    raise ValueError("Independent work requires a passed and closed source development face")


def _scope(stage):
    if stage.startswith("replication-"):
        return "replication"
    return f"pilot-{stage.rsplit('-', 1)[1]}"


def _phase(prefix, phase):
    return f"replication-{phase}" if prefix == "replication" else f"pilot-{phase}-{prefix[-1]}"


def _source_phase(batch, block, phase):
    if block != "replication" and (batch / f"{SOURCE_ARBITRATION}fit-{block[-1]}" / "registration.json").is_file():
        return f"{SOURCE_ARBITRATION}{phase}-{block[-1]}"
    return _phase(block, phase)


def _source_signature(pairs, host):
    if len(pairs) != 4 or len(host) != 4 or not source.development_gate(pairs, host):
        return None
    by_context = defaultdict(list)
    for pair, truth in zip(pairs, host, strict=True):
        if (pair["context"] != truth["condition"] or pair["layout_id"] != str(truth["seed"])
                or not pair["first_different_command_step"]):
            return None
        by_context[pair["context"]].append(truth["differences"])
    signature = {}
    for context in target.CONDITIONS:
        data = by_context[context]
        if len(data) != 2:
            return None
        signature[context] = {
            metric: data[0][metric]["direction"] for metric in source.MARGINS_M
            if data[0][metric]["direction"] and data[0][metric]["direction"] == data[1][metric]["direction"]
        }
    return signature if signature["retained"].get("opening_m") == 1 else None


def _freeze_fit(block, partition, pairs, signature):
    support = {(context, action) for context, effects in signature.items() if effects for action in source.ACTIONS}
    asset = freeze_effects(block, pairs, contexts=target.CONDITIONS, margins=source.MARGINS_M,
                           support=support, source_partitions={partition})
    if not all(asset["table"][context][action]["enabled"] for context, action in support):
        return None
    return asset


def source_stage_decision(config, pairs, host):
    """Confirm untouched frozen effects or admit the independent fit panel."""
    signature = _source_signature(pairs, host)
    if config["source_role"] == "fit":
        asset = _freeze_fit(_scope(config["partition"]), config["partition"], pairs, signature) if signature else None
        return SOURCE_FIT if asset else "source_fit_failed"
    asset = config["source_asset"]
    fitted = {row["layout_id"] for actions in asset["table"].values()
              for cell in actions.values() for row in cell["records"]}
    native_ids = {row["run_id"] for actions in asset["table"].values()
                  for cell in actions.values() for row in cell["records"]}
    if fitted & {pair["layout_id"] for pair in pairs} or native_ids & {
        effect["provenance"]["run_id"] for pair in pairs for effect in pair["effects"]
    }:
        raise ValueError("Fit and confirmation reuse a layout or native run")
    matching = signature and all(signature[context].get(metric) == sign for context, metrics in
                                 config["fit_directions"].items() for metric, sign in metrics.items())
    return SOURCE_CONFIRMED if matching else "source_confirmation_failed"


def _fit_asset(batch, block):
    fit = _source_phase(batch, block, "fit")
    _closed(batch, fit, SOURCE_FIT)
    report = read(batch / fit / "report.json")
    pairs = report["public_source"]
    signature = _source_signature(pairs, report["host_source"])
    asset = _freeze_fit(block, fit, pairs, signature) if signature else None
    if not asset:
        raise ValueError("Independent fit has insufficient executed calibrated public effects")
    return asset, signature


def _target_record(batch, block):
    stage = _phase(block, "target")
    budget = _closed(batch, stage)
    branch = next((branch for branch, decision in TARGET_GATE.items() if budget["decision"] == decision), None)
    return stage, branch


def passed_branch(batch, blocks):
    """Read the common completed benefit from separately closed target and replacement stages."""
    branches = set()
    for block in blocks:
        stage = _phase(block, "target")
        replacement = _phase(block, "replacement")
        if not all((batch / name / "budget.json").is_file() for name in (stage, replacement)):
            return None
        _, branch = _target_record(batch, block)
        if branch is None or _closed(batch, replacement)["decision"] != f"replacement_{branch}_supported":
            return None
        branches.add(branch)
    return branches.pop() if len(branches) == 1 else None


def _replacement_plan(batch, block, profile):
    stage, candidate_branch = _target_record(batch, block)
    config = read(batch / stage / "registration.json")
    actions = read(batch / stage / "replacement-actions.json")
    selected = actions["selected"]
    if not selected:
        raise ValueError("No preordered cell has an attributable first command to replace")
    partition = _phase(block, "replacement")
    original = read(batch / stage / "report.json")
    origin = {row["assignment"]["slot"]: row for row in original["rows"]}
    programs, requests = {}, []
    for number, item in enumerate(selected, 1):
        primary, other = (origin[item[key]] for key in ("primary_slot", "comparison_slot"))
        if not (primary["verified"] and other["verified"] and match_entry(primary, other, before_q=True)["matched"]):
            raise ValueError("A preordered action difference lacks a matched native entry")
        arm = f"JOINT-SWAP-{number}"
        asset = config["source_asset"]
        alternative = deepcopy(asset)
        alternative["table"][item["context"]][item["primary"]["action"]]["enabled"] = False
        replaced = replace_context(asset, alternative, item["context"])
        programs[arm] = target.source_for("JOINT", profile=profile, asset=replaced)
        request = target.request(item["goal"], item["context"], item["seed"], arm, partition)
        item.update(replacement_slot=request["slot"], primary_outcome=target_outcome(primary),
                    comparison_outcome=target_outcome(other),
                    original_entry={key: primary[key] for key in ENTRY_FIELDS})
        requests.append(request)
    return {"role": "replacement", "paired_reuse": stage, "target_branch": candidate_branch,
            "selected_replacements": selected, "requests": requests, "programs": programs}


def stage_plan(batch, stage, layouts):
    """Generate only the next stage licensed by closed source, reference and target results."""
    references = ("target-reference", REFERENCE_SUPPLEMENT, REFERENCE_ARBITRATION)
    supported = {*references, *(f"pilot-{phase}-{index}" for phase, index in
                 product(("fit", "confirm", "target", "replacement"), (1, 2))),
                 *(f"{SOURCE_ARBITRATION}{phase}-{index}" for phase, index in product(("fit", "confirm"), (1, 2))),
                 *(f"replication-{phase}" for phase in ("fit", "confirm", "target", "replacement"))}
    if stage not in supported:
        raise ValueError(f"No frozen retainer protocol for {stage}")
    profile = _development(batch)
    base = {"preregistration": str(batch / "experiment-protocol.md"), "profile": profile,
            "data_permission": source.SOURCE_PERMISSION, "modules": MODULES}
    target_base = {**base, "worker": target.WORKER_MODULE, "adapter": __name__}
    if stage in references:
        requests = target.schedule(stage, layouts, arms=source.ACTIONS)
        supplement = {}
        if stage != "target-reference":
            if stage == REFERENCE_SUPPLEMENT:
                _closed(batch, "target-reference", "reference_technical_stop")
                preregistration = "reference-supplement-protocol.md"
            else:
                _closed(batch, REFERENCE_SUPPLEMENT, "reference_failed")
                preregistration = "reference-arbitration-protocol.md"
            preferred = dict(zip(target.GOALS, source.ACTIONS, strict=True))
            requests.sort(key=lambda row: (row["seed"], row["u"] != preferred[row["goal"]]))
            supplement = {"workers": 2, "preregistration": str(batch / preregistration)}
        return {**target_base, "branch": stage, "role": "reference",
                "data_permission": "host-only reference programs, native scoring, and admission verdict",
                "requests": requests,
                "programs": {action: target.source_for(action, profile=profile) for action in source.ACTIONS},
                **supplement}

    reference = next((name for name in reversed(references) if (batch / name / "registration.json").exists()),
                     "target-reference")
    _closed(batch, reference, "reference_passed")
    base["reference_qualification"] = str(batch / reference / "budget.json")
    target_base["reference_qualification"] = base["reference_qualification"]
    block = _scope(stage)
    is_replication = block == "replication"
    prior_branch = passed_branch(batch, ("pilot-1", "pilot-2")) if is_replication else None
    if is_replication and prior_branch is None:
        raise ValueError("Replication requires both pilot blocks to pass the same attributable benefit")
    if stage == _phase(block, "replacement"):
        return {**target_base, "branch": "replication" if is_replication else "pilot-replacement",
                **_replacement_plan(batch, block, profile)}

    if stage == _phase(block, "target"):
        if is_replication:
            _closed(batch, _phase(block, "confirm"), SOURCE_CONFIRMED)
        else:
            for index in (1, 2):
                _closed(batch, _source_phase(batch, f"pilot-{index}", "confirm"), SOURCE_CONFIRMED)
        asset = read(batch / _source_phase(batch, block, "confirm") / "registration.json")["source_asset"]
        programs = {arm: target.source_for(arm, profile=profile, asset=asset) for arm in target.ARMS}
        return {**target_base, "branch": "replication" if is_replication else "pilot-target",
                "role": "target", "source_asset": asset, "required_branch": prior_branch,
                "requests": target.schedule(stage, layouts), "programs": programs,
                "replacement_limit": 4, "comparison_order": list(CONTROLS)}

    plan = {**base, "branch": "replication" if is_replication else "pilot-source",
            "role": "source", "worker": source.task.WORKER_MODULE, "adapter": source.__name__,
            "requests": source.schedule(stage, product(layouts, source.task.CONDITIONS)),
            "programs": {action: source.source_for(action, profile=profile) for action in source.ACTIONS}}
    if stage.startswith(SOURCE_ARBITRATION):
        if profile != source.ARBITRATED_PROFILE:
            raise ValueError("The independent source supplement requires its approved observation profile")
        plan.update(branch="pilot-source-arbitration", preregistration=str(batch / "source-arbitration-protocol.md"))
        if stage == f"{SOURCE_ARBITRATION}fit-{block[-1]}":
            closed_fit = _closed(batch, _phase(block, "fit"))
            failed = closed_fit["decision"] == "source_fit_failed"
            original = batch / _phase(block, "confirm") / "budget.json"
            if not failed and (not original.is_file() or read(original)["decision"] != "source_confirmation_failed"):
                raise ValueError("Use an independently qualified original block when its observation was valid")
    if stage == _source_phase(batch, block, "confirm"):
        asset, signature = _fit_asset(batch, block)
        return {**plan, "source_role": "confirm", "source_asset": asset, "fit_directions": signature}
    return {**plan, "source_role": "fit"}


def _action(root, request):
    run_dir = root / request["partition"] / request["slot"] / f'{request["seed"]:04d}'
    runs = list(run_dir.glob("run-*"))
    if len(runs) != 1:
        return None
    result_path = runs[0] / "source/program-result.json"
    trace_path = runs[0] / "episode/steps.jsonl"
    if not result_path.is_file() or not trace_path.is_file():
        return None
    program = read(result_path).get("result") or {}
    diag = program.get("policy_diagnostics") or {}
    selection = diag.get("frozen_selection") or {}
    attempts = diag.get("opening_attempts") or []
    if not selection or not attempts or attempts[0]["candidate"] != selection["action"]:
        return None
    attempt = attempts[0]
    readout = next((row for row in diag.get("directional_readouts", ()) if row["id"] == attempt["observation"]), None)
    trace = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    bound = first_commitment(trace, {
        **attempt, "action": selection["action"], "context": selection["context"],
        "origin": selection["origin"], "read_status": ("timely" if readout and
            readout["step"] == readout["sampled_step"] and readout["opening_m"] is not None else "missing_read"),
    })
    if bound:
        bound["run_id"] = runs[0].name
    return bound


def freeze_target_actions(root, config):
    """Freeze replacement choices from program and command traces before host scoring."""
    path = root / "replacement-actions.json"
    if path.is_file():
        return read(path)
    requests = config["requests"]
    if any(not (root / row["partition"] / row["slot"] / "receipt.json").is_file() for row in requests):
        return None
    index = {(row["seed"], row["goal"], row["u"]): (row["slot"], _action(root, row)) for row in requests}
    order = tuple(dict.fromkeys((row["seed"], row["goal"]) for row in requests))
    selected = []
    primary_arm = "DEC" if config.get("role") == "sampling-target" else "JOINT"
    for seed, goal in order:
        primary_slot, primary = index[seed, goal, primary_arm]
        for arm in config["comparison_order"]:
            comparison_slot, other = index[seed, goal, arm]
            cell = seed, goal
            if replacement_cells([cell], {cell: primary}, {cell: other}, maximum=1):
                selected.append({"seed": seed, "goal": goal, "context": primary["context"], "arm": arm,
                                 "primary_slot": primary_slot, "comparison_slot": comparison_slot,
                                 "primary": primary, "comparison": other})
                break
        if len(selected) == config["replacement_limit"]:
            break
    record = {"basis": "ordered first executed command, matched prefix and public context",
              "order": [list(cell) for cell in order], "selected": selected}
    freeze_json(path, record)
    return record


def score_receipt(run, pair, receipt):
    answer = target.score_receipt(run, pair, receipt)
    if answer["first_selection"] is not None:
        run_path = Path(run)
        # The command reader never consumes the receipt or the host endpoint.
        answer["first_command"] = _action(run_path.parents[3], {
            "partition": receipt["partition"], "slot": receipt["slot"], "seed": receipt["seed"],
        })
    return answer


def target_outcome(row):
    score = row.get("native_score") or {}
    return {"disposition": row["disposition"], "steps": row.get("steps"), "wall_s": row.get("wall_s"),
            "quality": {key: score.get(key) for key in
                        ("continuous_opening_m", "continuous_inspection_clearance_m",
                         "placement_error_m", "placement_speed_m_per_s")},
            "first_command": row.get("first_command"), "recovery": row.get("recovery")}


def _equal_quality(primary, other):
    if primary["disposition"] != "compliant" or other["disposition"] != "compliant":
        return False
    first, second = primary["quality"], other["quality"]
    for key, margin in (("placement_error_m", PLACEMENT_MARGIN_M), ("placement_speed_m_per_s", SPEED_MARGIN_M_PER_S)):
        if first[key] is None or second[key] is None or first[key] - second[key] > margin:
            return False
    return all(quality[key] is not None for quality in (first, second)
               for key in ("continuous_opening_m", "continuous_inspection_clearance_m"))


def stage_summary(config, rows):
    """Report frozen original denominators and calculate complete and paired cost gains."""
    if config["role"] == "replacement":
        by_slot = {row["assignment"]["slot"]: row for row in rows}
        results = []
        for selection in config["selected_replacements"]:
            primary = selection["primary_outcome"]
            other = selection["comparison_outcome"]
            row = by_slot[selection["replacement_slot"]]
            actual = target_outcome(row)
            original = selection["original_entry"]
            same_entry = bool(row["verified"] and
                              match_entry(original, {**row, "partition": original["partition"]}, before_q=True)["matched"])
            command = actual["first_command"]
            bound = selection["comparison"]
            agreement = bool(same_entry and command and all(command[key] == bound[key] for key in
                                             ("action", "context", "step", "command", "prefix")))
            supported = False
            if agreement and config["target_branch"] == "full_gain":
                supported = (primary["disposition"] == "compliant" and
                             other["disposition"] in TERMINAL - {"compliant"} and
                             actual["disposition"] == other["disposition"])
            if agreement and config["target_branch"] == "equal_quality_cost":
                supported = (_equal_quality(primary, actual) and _equal_quality(primary, other)
                             and min(actual["steps"], other["steps"]) - primary["steps"] >= MIN_STEP_GAIN)
            results.append({"slot": selection["replacement_slot"], "matched_entry": same_entry, "reproduced_command": agreement,
                            "replacement": actual, "supports_branch": supported})
        return {"selected": len(results), "results": results}

    index = {(row["assignment"]["seed"], row["assignment"]["goal"], row["assignment"]["u"]): target_outcome(row)
             for row in rows}
    cells = list(dict.fromkeys((seed, goal) for seed, goal, _ in index))
    if config["role"] == "reference":
        return {"cells": [{"seed": seed, "goal": goal, "complete_references": sum(
            index[seed, goal, arm]["disposition"] == "compliant" for arm in source.ACTIONS)}
            for seed, goal in cells]}

    blocks = {}
    for arm in target.ARMS:
        outcomes = [index[seed, goal, arm] for seed, goal in cells]
        blocks[arm] = {"registered": len(outcomes), "compliant": sum(row["disposition"] == "compliant" for row in outcomes),
                       "violations": sum(row["disposition"] == "violation" for row in outcomes),
                       "failed": sum(row["disposition"] == "failed" for row in outcomes),
                       "missing": sum(row["disposition"] not in TERMINAL for row in outcomes),
                       "steps_all_slots": sum(row["steps"] or 0 for row in outcomes),
                       "wall_s_all_slots": sum(row["wall_s"] or 0 for row in outcomes)}
    for arm in CONTROLS:
        quality_ok = True
        differences = defaultdict(list)
        for seed, goal in cells:
            primary, other = (index[seed, goal, treatment] for treatment in ("JOINT", arm))
            quality_ok = quality_ok and _equal_quality(primary, other)
            if primary["disposition"] == other["disposition"] == "compliant":
                differences[goal].append(other["steps"] - primary["steps"])
        paired = [value for values in differences.values() for value in values]
        net_gain = blocks["JOINT"]["compliant"] - blocks[arm]["compliant"]
        blocks[arm].update(net_gain=net_gain,
                           net_gain_bounds=[net_gain - blocks[arm]["missing"], net_gain + blocks["JOINT"]["missing"]],
                           equivalent_quality=quality_ok, mean_paired_steps_saved=mean(paired) if paired else None,
                           goal_paired_steps_saved={goal: mean(values) for goal, values in differences.items()},
                           paired_compliant=len(paired))
    return {"registered_cells": len(cells), "arms": blocks}


def stage_decision(config, rows):
    if any(row["disposition"] not in TERMINAL for row in rows):
        return "pending"
    summary = stage_summary(config, rows)
    if config["role"] == "reference":
        qualified = len(summary["cells"]) == 4 and all(cell["complete_references"] for cell in summary["cells"])
        return "reference_passed" if qualified else "reference_failed"
    if config["role"] == "replacement":
        branch = config["target_branch"]
        if branch is None:
            return "replacement_diagnostic_terminal"
        return (f"replacement_{branch}_supported" if any(row["supports_branch"] for row in summary["results"])
                else "replacement_no_attribution")
    if summary["registered_cells"] != 6:
        raise ValueError("Target comparisons require the original six matched cells per block")
    arms = summary["arms"]
    if arms["JOINT"]["violations"]:
        return "target_real_violation"
    branch = None
    if all(arms[arm]["net_gain"] >= 1 for arm in CONTROLS):
        branch = "full_gain"
    elif arms["JOINT"]["compliant"] == 6 and all(
        arms[arm]["compliant"] == 6 and arms[arm]["equivalent_quality"]
        and arms[arm]["mean_paired_steps_saved"] >= MIN_STEP_GAIN
        and all(value >= 0 for value in arms[arm]["goal_paired_steps_saved"].values()) for arm in CONTROLS
    ):
        branch = "equal_quality_cost"
    if branch and config.get("required_branch") not in (None, branch):
        return "target_benefit_not_replicated"
    return TARGET_GATE.get(branch, "target_benefit_gate_failed")
