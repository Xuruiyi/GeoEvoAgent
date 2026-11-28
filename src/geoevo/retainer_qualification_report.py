"""Stage gates and paired reports for directional retainer qualification."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable

from geoevo.comparison_evidence import action_comparison, compare_registered, match_entry
from geoevo.retainer_directional_policy import DIRECTIONS, HANDOFF_TTL_STEPS
from geoevo.retainer_effects import EFFECT_METRICS, matched_effect_pair, project_effect


def _violation(row: dict) -> bool:
    native = row.get("native_score", {})
    return bool(native.get("process_violations") or (
        row.get("verified") and set(row.get("constraints") or ()) - {"step_limit", "wall_timeout"}
    ))


def disposition(row: dict) -> str:
    if row.get("verified"):
        return "compliant" if row["success"] and not row["constraint"] else "valid_failure"
    if row["state"] == "terminal_failure":
        return "valid_failure"
    if row["state"] == "not_started":
        return "not_started"
    return "unresolved"


def paired_panel(
    assignments: list[dict], outcomes: dict, *, roles: tuple,
    match: Callable | None = None,
) -> dict:
    """Left join a common set of layout/condition/work-order cells for every role."""
    controls = {role: {} for role in roles}
    cells = list(dict.fromkeys(tuple(row["cell"]) for row in assignments))
    logical_rows, costs = [], {}
    seen_assignments = set()
    for assignment in assignments:
        cell, role, slot = tuple(assignment["cell"]), assignment["role"], assignment["slot"]
        if (cell, role) in seen_assignments:
            raise ValueError(f"Duplicate registration for {cell}/{role}")
        seen_assignments.add((cell, role))
        endpoint = outcomes.get(slot, {"state": "not_started"})
        state = disposition(endpoint)
        summary = {"cell": cell, "role": role, "slot": slot, "state": state,
                   "run_id": endpoint.get("run_id"), "receipt": endpoint.get("receipt"),
                   "violation": _violation(endpoint),
                   "failure_reason": endpoint.get("failure_reason")}
        logical_rows.append(summary)
        if state != "not_started":
            controls[role][cell] = endpoint
        if summary["run_id"]:
            cost = {key: endpoint.get(key) for key in ("steps", "tool_calls", "simulator_s", "wall_s")}
            bound = {"cell": cell, "receipt": summary["receipt"], **cost}
            if costs.setdefault(summary["run_id"], bound) != bound:
                raise ValueError(f"Native cost evidence disagrees for {summary['run_id']}")
    if len(seen_assignments) != len(cells) * len(roles):
        raise ValueError("Each registered cell must have every comparison role")
    compared = compare_registered(cells, controls, check_pair=match)
    for comparison in compared["comparisons"].values():
        lower = upper = known_wins = known_losses = 0
        for pair in comparison["pairs"]:
            a, b = pair["candidate"], pair["control"]
            if pair["state"] in ("paired", "shared_run"):
                av, bv = (disposition(row) == "compliant" for row in (a, b))
                lo = hi = int(av) - int(bv)
                known_wins += lo == 1
                known_losses += hi == -1
            elif pair["state"] == "unmatched":
                lo, hi = -1, 1
            else:
                bounds = {
                    "compliant": (1, 1), "valid_failure": (0, 0),
                    "unresolved": (0, 1), "not_started": (0, 1),
                }
                a_low, a_high = bounds[disposition(a) if a else "not_started"]
                b_low, b_high = bounds[disposition(b) if b else "not_started"]
                lo, hi = a_low - b_high, a_high - b_low
            lower += lo
            upper += hi
            pair["net_compliance_bounds"] = [lo, hi]
        comparison.update(net_compliance_bounds=[lower, upper], paired_wins=known_wins,
                          paired_losses=known_losses)
    return {
        **compared, "registered_slots": len(logical_rows), "rows": logical_rows,
        "states": dict(Counter(row["state"] for row in logical_rows)),
        "cost_by_native_run": costs,
        "unique_cost": {key: sum(row[key] or 0 for row in costs.values())
                        for key in ("steps", "tool_calls", "simulator_s", "wall_s")},
    }


def _match_actions(_cell, _left, _right, a, b):
    try:
        matched = match_entry(a, b, before_q=True)
        return {**matched, **({"actions": action_comparison(a, b)} if matched["matched"] else {})}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return {"matched": False, "reason": f"Pair evidence unavailable: {exc}"}


def stage_report(stage: str, rows: list[dict], roles: tuple) -> dict:
    assignments = [{
        "cell": [stage, row["assignment"]["seed"], row["assignment"]["condition"], row["assignment"]["goal"]],
        "role": row["assignment"]["u"], "slot": row["assignment"]["slot"],
    } for row in rows]
    indexed = {row["assignment"]["slot"]: row for row in rows}
    result = paired_panel(assignments, indexed, roles=roles, match=_match_actions)
    return {
        "stage": stage, "registered": result["registered_slots"], "states": result["states"],
        "pairing": result, "rows": rows,
    }


def _groups(report: dict) -> dict:
    groups = defaultdict(dict)
    for row in report["rows"]:
        a = row["assignment"]
        groups[(a["seed"], a["condition"], a["goal"])][a["u"]] = row
    return groups


def complete(report: dict) -> bool:
    return not any(report["states"].get(state) for state in ("unresolved", "not_started"))


def _measurement(effect: dict) -> dict:
    return {key: value for key, value in effect.items() if key != "cost"}


def development_gate(report: dict, settings: dict) -> dict:
    """Freeze worst observed public/native error under the preregistered cap."""
    effects = [_measurement(project_effect(row)) for row in report["rows"] if row.get("verified")]
    errors = dict.fromkeys(EFFECT_METRICS)
    if complete(report) and len(effects) == report["registered"]:
        for metric in errors:
            samples = [row["absolute_error"].get(metric) for row in effects]
            if all(value is not None for value in samples):
                errors[metric] = max(samples)
    accepted = (
        complete(report) and len(effects) == report["registered"]
        and all(row["status"] == "observed" and row["source_compliant"] for row in effects)
        and all(value is not None and value <= settings["max_readout_error"][key]
                for key, value in errors.items())
        and all(pair["state"] == "paired" and
                (pair.get("actions") or {}).get("first_different_command_step") is not None
                for comparison in report["pairing"]["comparisons"].values() for pair in comparison["pairs"])
    )
    return {
        "status": "passed" if accepted else "failed" if complete(report) else "pending",
        "measurements": effects, "readout_error": errors,
        "effect_resolution": settings["effect_resolution"],
        "executed_steps": report["pairing"]["unique_cost"]["steps"], "states": report["states"],
    }


def source_gate(report: dict, frozen: dict, settings: dict) -> dict:
    pairs = []
    for (seed, condition, goal), cell in _groups(report).items():
        a, b = cell["A"], cell["B"]
        pair = {"matched": False, "status": "unresolved", "differences": {}}
        if all(row.get("verified") for row in (a, b)):
            try:
                pair = matched_effect_pair(a, b, margins=frozen["readout_error"],
                                           resolution=frozen["effect_resolution"])
                pair["effects"] = list(map(_measurement, pair["effects"]))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                pair["reason"] = f"Pair evidence unavailable: {exc}"
        pairs.append({"layout": seed, "condition": condition, "goal": goal, **pair})
    criteria = []
    for condition, metric in settings["discriminating_effects"].items():
        relevant = [pair for pair in pairs if pair["condition"] == condition]
        directions = [row["differences"].get(metric, {}).get("direction") for row in relevant]
        # Qualification observations must also remain inside the frozen developer error bound.
        supported = len(relevant) == 2 and directions[0] in (-1, 1) and directions[0] == directions[1] and all(
            row["matched"] and row["first_different_command_step"] is not None
            and all(effect["source_compliant"] and effect["status"] == "observed"
                    and effect["absolute_error"].get(metric) is not None
                    and effect["absolute_error"][metric] <= frozen["readout_error"][metric]
                    for effect in row["effects"])
            for row in relevant
        )
        criteria.append({"condition": condition, "metric": metric, "directions": directions, "passed": supported})
    accepted = complete(report) and all(row["passed"] for row in criteria)
    return {"status": "passed" if accepted else "failed" if complete(report) else "pending",
            "criteria": criteria, "pairs": pairs}


def _timely(row: dict) -> bool:
    ev = row.get("workorder_execution") or {}
    handoff = ev.get("handoff") or {}
    return (
        handoff.get("successor_start_step") is not None
        and any(item["phase"] == "directional_ingress" and item["read_status"] == "timely"
                for item in ev.get("decisions", []))
    )


def _compliant(row: dict) -> bool:
    return disposition(row) == "compliant" and _timely(row)


def target_gate(report: dict, settings: dict) -> dict:
    cells = []
    match = {}
    for comparison in report["pairing"]["comparisons"].values():
        for pair in comparison["pairs"]:
            a, b = pair["candidate"], pair["control"]
            if a and b and a.get("planned_u") and b.get("planned_u"):
                match[(*pair["assignment"][1:], a["planned_u"], b["planned_u"])] = pair
    for (seed, condition, goal), rows in _groups(report).items():
        clean = [role for role, row in rows.items() if _compliant(row)]
        ab = match.get((seed, condition, goal, "A", "B")) or {}
        winner = next((role for role in ("A", "B") if role in clean), None)
        loser = "B" if winner == "A" else "A"
        tradeoff = (winner is not None and loser not in clean and ab.get("state") == "paired"
                    and (ab.get("actions") or {}).get("first_different_command_step") is not None
                    and disposition(rows[loser]) == "valid_failure")
        c = rows["C"]
        against_c = match.get((seed, condition, goal, winner, "C")) or {}
        c_score = c.get("native_score", {})
        c_gap = (
            tradeoff and disposition(c) == "valid_failure" and _timely(c)
            and against_c.get("state") == "paired"
            and (against_c.get("actions") or {}).get("first_different_command_step") is not None
            and c_score.get("failure_reason") in settings["attributable_c_failures"]
        )
        cells.append({"layout": seed, "condition": condition, "goal": goal, "compliant_references": clean,
                      "winning_action": winner if tradeoff else None, "repeatable_c_gap_witness": c_gap})
    target_conditions = settings["discriminating_effects"]
    tradeoffs = []
    for condition in target_conditions:
        relevant = [cell for cell in cells if cell["condition"] == condition]
        by_goal = {goal: [cell["winning_action"] for cell in relevant if cell["goal"] == goal]
                   for goal in DIRECTIONS}
        repeated = [actions[0] for actions in by_goal.values()
                    if len(actions) == 2 and actions[0] is not None and actions[0] == actions[1]]
        tradeoffs.append({"condition": condition, "actions": by_goal,
                          "passed": set(repeated) == {"A", "B"}})
    gaps = [
        {"condition": condition, "goal": goal}
        for condition in target_conditions for goal in DIRECTIONS
        if len(witnesses := [cell for cell in cells if cell["condition"] == condition and cell["goal"] == goal]) == 2
        and all(cell["repeatable_c_gap_witness"] for cell in witnesses)
    ]
    accepted = (
        complete(report) and all(cell["compliant_references"] for cell in cells)
        and all(row["passed"] for row in tradeoffs) and bool(gaps)
    )
    return {"status": "passed" if accepted else "failed" if complete(report) else "pending",
            "handoff_ttl_steps": HANDOFF_TTL_STEPS, "cells": cells, "tradeoffs": tradeoffs, "c_gaps": gaps}
