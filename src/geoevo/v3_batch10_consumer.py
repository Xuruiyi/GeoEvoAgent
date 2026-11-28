"""Freeze public retainer effects and select the next native action or source pair."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from inspect import getsource
from itertools import product
import json
import math

import numpy as np

from geoevo.alignment_learning import ARMS, PAIR_COST, PRIOR_MASS, _entropy_gain, _pair_kg

VERSION = "v3-batch10-public-effects-v1"
ACTIONS = ("A", "B")
METHODS = ("C", "EFFECTS", "LIBRARY", "JOINT")
METRICS = ("opening_m", "clearance_m")


def _measure(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _source_row(effect, matched):
    """Carry only the licensed fields used by the consumer and their provenance."""
    where = effect["provenance"]
    decision = effect.get("action_decision") or {}
    command = effect.get("actual_command") or {}
    window = effect.get("window") or {}
    values = effect.get("public") or {}
    issued = command.get("step_index")
    decided = decision.get("decision_step")
    first, last = (window.get(key) for key in ("begin_step", "end_step"))
    steps = effect.get("cost_steps")
    timely = (all(type(value) is int for value in (decided, issued, first, last, steps))
              and 0 <= decided < issued <= first < last <= steps)
    complete = effect["source_compliant"] is True
    status = effect["status"]
    if not matched:
        status = "unmatched_pair"
    elif status == "observed":
        if (decision.get("action_status") != "executed" or command.get("ok") is not True
                or issued != decision.get("actual_action_index")):
            status = "action_unverified"
        elif (not timely or decision.get("read_status") != "timely"
              or not all(_measure(values.get(key)) for key in METRICS)):
            status = "missing_or_late_read"
        elif not complete:
            status = "source_incomplete"
    if status == "observed" and not where.get("run_id"):
        raise ValueError("An observed effect requires its original native run identity")
    return {
        "layout_id": where["layout_id"], "run_id": where.get("run_id"),
        "slot": where.get("slot"), "partition": where.get("partition"),
        "scoring_version": where.get("scoring_version"), "context": effect["context"],
        "action": effect["action"], "source_compliant": complete, "status": status,
        "values": {key: values[key] for key in METRICS} if status == "observed" else {},
        "cost_steps": steps, "actual_action_step": issued, "decision_step": decided,
        "window": [first, last],
    }


def _rows(pairs, contexts):
    seen_runs, seen_cells = set(), set()
    rows = []
    for pair in pairs:
        effects = pair["effects"]
        if tuple(row["action"] for row in effects) != ACTIONS:
            raise ValueError("Every registered source pair requires the ordered A/B denominator")
        projected = [_source_row(effect, pair["matched"] is True) for effect in effects]
        cell = projected[0]["layout_id"], projected[0]["context"]
        if (not cell[0] or cell[1] not in contexts or cell in seen_cells
                or cell != (projected[1]["layout_id"], projected[1]["context"])):
            raise ValueError("Source pair is duplicated or outside its matched layout and public context")
        seen_cells.add(cell)
        for row in projected:
            run_id = row["run_id"]
            if run_id:
                if run_id in seen_runs:
                    raise ValueError("A native run cannot occupy two source slots")
                seen_runs.add(run_id)
        rows.extend(projected)
    return sorted(rows, key=lambda row: (contexts.index(row["context"]), str(row["layout_id"]), row["action"]))


def freeze_effects(scope, pairs, *, contexts, margins, support=None, minimum_support=2, source_partitions=None):
    """Freeze public rows and a support mask after paired acquisition, before target reveal."""
    contexts = tuple(contexts)
    if (not scope or len(contexts) != 2 or len(set(contexts)) != 2 or set(margins) != set(METRICS)
            or not all(_measure(value) for value in margins.values())
            or type(minimum_support) is not int or minimum_support < 1):
        raise ValueError("Register the public scope, two contexts, metric margins and minimum support")
    permitted = set(product(contexts, ACTIONS))
    selected = permitted if support is None else set(support)
    if not selected <= permitted:
        raise ValueError("The independent support mask contains an unregistered cell")
    rows = _rows(pairs, contexts)
    if source_partitions is not None and any(row["partition"] not in source_partitions for row in rows):
        raise ValueError("Effect receipt outside the permitted source partitions")
    table = {context: {} for context in contexts}
    for context, action in product(contexts, ACTIONS):
        cell = [row for row in rows if (row["context"], row["action"]) == (context, action)]
        table[context][action] = {
            "requests": len(cell), "records": cell,
            "enabled": ((context, action) in selected
                        and sum(row["status"] == "observed" for row in cell) >= minimum_support),
        }
    return {
        "version": VERSION, "scope": scope, "margins": dict(margins),
        "actions": list(ACTIONS), "table": table, "minimum_support": minimum_support,
    }


def effect_slack(values, requirements, margins):
    """Return one signed public slippage margin per requirement, in registered units."""
    slacks = []
    for metric, limit in requirements.items():
        value, margin = values[metric], margins[metric]
        if "min" in limit:
            slacks.append(value - margin - limit["min"])
        if "max" in limit:
            slacks.append(limit["max"] - value - margin)
    return slacks


def source_choice(asset, arm, context, requirements, scope, valid=True, allowed_actions=None):
    """Choose an action from frozen public evidence or use ordinary closed-loop control."""
    if arm == "C":
        return {"action": "C", "context": context, "reason": "ordinary_feedback", "ranking": []}
    if not valid or scope != asset["scope"] or context not in asset["table"]:
        return {"action": "C", "context": context, "reason": "missing_or_out_of_scope", "ranking": []}
    if not requirements:
        return {"action": "C", "context": context, "reason": "missing_target_requirements", "ranking": []}
    for metric, limit in requirements.items():
        try:
            usable = (metric in asset["margins"] and bool(limit)
                      and all(name in ("min", "max") and math.isfinite(value) and value >= 0
                              for name, value in limit.items()))
        except TypeError:
            usable = False
        if not usable:
            return {"action": "C", "context": context, "reason": "unknown_target_requirements", "ranking": []}

    permitted = asset["actions"] if allowed_actions is None else allowed_actions
    ranking = []
    for action in asset["actions"]:
        cell = asset["table"][context][action]
        if not cell["enabled"] or action not in permitted:
            continue
        history = [row for row in cell["records"] if row["status"] == "observed"]
        objectives = [(row, effect_slack(row["values"], requirements, asset["margins"]))
                      for row in history]
        joint_examples = [row for row, slacks in objectives if min(slacks) >= 0]
        marginal_rates = [sum(slack >= 0 for slack in axis) / cell["requests"]
                          for axis in zip(*(slacks for row, slacks in objectives))]
        if arm == "EFFECTS":
            # A conventional component-effect planner composes one marginal per relation.
            if any(rate == 0 for rate in marginal_rates):
                continue
            evidence = [row["run_id"] for row in history]
            estimate = 1.0
            for rate in marginal_rates:
                estimate *= rate
        else:
            if not joint_examples:
                continue
            evidence = [row["run_id"] for row in joint_examples]
            estimate = len(joint_examples) / cell["requests"]
        cost = sum(row["cost_steps"] for row in history) / len(history)
        if arm == "LIBRARY":
            # Retrieve a complete recorded program exemplar that fits the public goal.
            # The full program's registered source reliability precedes exemplar cost.
            exemplar = min(joint_examples, key=lambda row: row["cost_steps"])
            evidence = [exemplar["run_id"]]
            estimate = sum(row["source_compliant"] for row in cell["records"]) / cell["requests"]
            cost = exemplar["cost_steps"]
        ranking.append({"action": action, "sources": evidence, "score": estimate, "cost_steps": cost,
                        "source_requests": cell["requests"]})
    ranking.sort(key=lambda row: (-row["score"], row["cost_steps"], asset["actions"].index(row["action"])))
    if not ranking:
        return {"action": "C", "context": context, "reason": "no_supported_action", "ranking": []}
    return {"action": ranking[0]["action"], "context": context, "reason": arm, "ranking": ranking}


def load_effects(path):
    """Load the versioned public freeze without reading host or target artifacts."""
    asset = json.loads(path.read_text(encoding="utf-8"))
    if asset.get("version") != VERSION:
        raise ValueError("Unsupported public effect asset version")
    return asset


def compile_selector(asset, arm, *, entry_source=""):
    """Emit the pure public selector used by the normal worker's recovery shell."""
    if arm not in METHODS or asset.get("version") != VERSION:
        raise ValueError("Unsupported frozen effect asset or comparison arm")
    table = json.loads(json.dumps(asset, sort_keys=True, allow_nan=False))
    entry = (
        "def choose_source_action(context, requirements, scope, valid=True, allowed_actions=None):\n"
        f"    return source_choice(source_asset, {arm!r}, context, requirements, scope, valid, allowed_actions)\n"
    )
    return "\n\n".join(("import math", f"source_asset = {table!r}", getsource(effect_slack),
                        getsource(source_choice), entry, entry_source))


def first_commitment(trace, decision):
    """Bind the first decision to the actual accepted physical command without opening Score."""
    step = decision.get("actual_action_index")
    boundary = decision.get("decision_step")
    if (type(step) is not int or type(boundary) is not int or not 0 <= boundary < step <= len(trace)
            or decision.get("read_status") != "timely" or decision.get("action") not in ACTIONS):
        return None
    command = trace[step - 1]
    if command["step_index"] != step or command["ok"] is not True:
        return None
    return {"action": decision["action"], "context": decision["context"], "step": step,
            "origin": decision["origin"], "command": command["action"],
            "prefix": [record["action"] for record in trace[:step - 1]]}


def replacement_cells(order, primary, comparison, *, maximum):
    """Choose preordered cells using executed commands at the common decision boundary."""
    cells = []
    for cell in order:
        left, right = primary.get(cell), comparison.get(cell)
        if (left and right and left["origin"] == "source" and left["context"] == right["context"]
                and left["step"] == right["step"] and left["action"] != right["action"]
                and left["prefix"] == right["prefix"] and left["command"] != right["command"]):
            cells.append(cell)
    return tuple(cells[:maximum])


def replace_context(asset, comparison, context):
    """Replace only the chosen decision's public rows and their support mask."""
    if (any(asset[key] != comparison[key] for key in ("version", "scope", "margins", "actions"))
            or context not in asset["table"] or context not in comparison["table"]):
        raise ValueError("Evidence substitution must preserve version, scope and public action contract")
    replaced = deepcopy(asset)
    replaced["table"][context] = deepcopy(comparison["table"][context])
    return replaced


def rank_source_pairs(arm, *, contexts, margins, proxies, initial, learning, offers):
    """Rank legal A/B offers after a round using the same model for DEC, BAL, ENT and SRC."""
    contexts = tuple(contexts)
    if arm not in ARMS or not proxies or not any(offers.values()) or not offers.keys() <= set(contexts):
        raise ValueError("Register the sampling arm, proxy goals and available public contexts")
    start, learned = _rows(initial, contexts), _rows(learning, contexts)
    # Joint outcomes use the registered public affordance cutoffs, plus complete source compliance.
    outcomes = ((False, *([False] * len(proxies))),
                *((True, *bits) for bits in product((False, True), repeat=len(proxies))))
    indices = {row: index for index, row in enumerate(outcomes)}
    counts = {cell: np.full(len(outcomes), PRIOR_MASS / len(outcomes))
              for cell in product(contexts, ACTIONS)}
    visits = Counter((row["context"], row["action"]) for row in learned)
    _rows((*initial, *learning), contexts)
    for row in (*start, *learned):
        if row["status"] == "unmatched_pair":
            continue
        labels = tuple(row["status"] == "observed" and min(effect_slack(row["values"], proxy, margins)) >= 0
                       for proxy in proxies)
        category = (row["source_compliant"], *labels)
        counts[row["context"], row["action"]][indices[category]] += 1

    rewards = np.array(outcomes).T
    rewards = rewards[1:] if arm == "DEC" else rewards[:1]
    ranks = []
    for index, context in enumerate(contexts):
        if not offers.get(context):
            continue
        observed = tuple(visits[context, action] for action in ACTIONS)
        left, right = (counts[context, action] for action in ACTIONS)
        if arm == "BAL":
            value = -sum(observed)
        elif arm == "ENT":
            value = (_entropy_gain(left) + _entropy_gain(right)) / PAIR_COST
        else:
            current = np.array([rewards @ (alpha / alpha.sum()) for alpha in (left, right)])
            value = _pair_kg(left, right, current, np.zeros(len(rewards)))
        ranks.append({"context": context, "layout_id": offers[context][0], "actions": list(ACTIONS),
                      "score": float(value), "visits": observed, "order": index})
    return tuple(sorted(ranks, key=lambda item: (-round(item["score"], 13), sum(item["visits"]), item["order"])))
