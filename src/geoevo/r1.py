"""R1 same-pool diagnostics and gated mechanism pilot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import permutations, product
import json
import math
from pathlib import Path
from statistics import fmean

from cap_harness.artifacts import atomic_json

Receipt = dict[str, object]
Group = tuple[str, str]
REGISTRATION = Path(__file__).resolve().parents[2] / "configs/geoevo/r1.json"


@dataclass(frozen=True, slots=True)
class ShallowTree:
    """Execute one fixed trial and optionally branch using its public response."""

    q: str
    low: str
    high: str | None = None
    threshold: float | None = None

    def control(self, response: float | None) -> str | None:
        if self.threshold is None or self.high is None:
            return self.low
        if response is None:
            return None
        return self.low if response <= self.threshold else self.high

    @property
    def controls(self) -> set[str]:
        return {u for u in (self.low, self.high) if u is not None}


def source_group(row: Receipt) -> Group:
    sampling = row.get("sampling")
    if isinstance(sampling, dict) and sampling.get("block") is not None:
        return str(sampling["block"]), str(row["goal"])
    return str(row["condition"]), str(row["goal"])


def read_response(row: Receipt) -> float | None:
    response = row.get("response")
    if row.get("q_response_valid") and isinstance(response, (float, int)):
        if not isinstance(response, bool) and math.isfinite(response):
            return float(response)
    return None


def succeeded(row: Receipt) -> bool:
    return (
        row.get("status") == "completed"
        and row.get("task_success") is True
        and row.get("environment_closed") is True
        and not row.get("finalization_errors")
        and not row.get("constraints")
    )


def _checked_arrival(row: Receipt) -> bool:
    return row.get("u_started") is True and row.get("actual_u", row["u"]) == row["u"]


def _hard_stop(row: Receipt) -> bool:
    return row.get("termination_reason") in {"step_limit", "environment_truncated", "wall_timeout"}


def _failed_because(row: Receipt) -> str:
    if row.get("finalization_errors"):
        return "run_finalization_error"
    if row.get("task_success") is True and row.get("environment_closed") is not True:
        return "environment_close_unverified"
    for field in ("failure_reason", "termination_reason", "status"):
        if row.get(field):
            return str(row[field])
    return "missing_terminal_receipt"


def _constraint(row: Receipt) -> bool:
    violations = row.get("constraints")
    if isinstance(violations, dict):
        return any(bool(value) for value in violations.values())
    return bool(violations)


def _cost(row: Receipt) -> float | None:
    steps = row.get("steps_executed")
    return float(steps) if isinstance(steps, (float, int)) else None


def panel_summary(rows: Sequence[Receipt]) -> dict[str, object]:
    count = len(rows)
    successes = sum(map(succeeded, rows))
    interval = None
    if count:
        rate = successes / count
        z = 1.959963984540054
        scale = 1 + z**2 / count
        center = rate + z**2 / (2 * count)
        radius = z * math.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2))
        interval = [max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)]
    known_steps = [steps for row in rows if (steps := _cost(row)) is not None]
    responses = [value for row in rows if (value := read_response(row)) is not None]
    return {
        "requests": count,
        "complete_successes": successes,
        "rate": successes / count if count else None,
        "descriptive_wilson_95_request_interval": interval,
        "reached_control": sum(row.get("u_started") is True for row in rows),
        "valid_responses": len(responses),
        "public_response_range": [min(responses), max(responses)] if responses else None,
        "constraint_requests": sum(map(_constraint, rows)),
        "budget_or_truncation_stops": sum(map(_hard_stop, rows)),
        "measured_step_requests": len(known_steps),
        "total_observed_steps": sum(known_steps),
        "steps_per_measured_request": fmean(known_steps) if known_steps else None,
        "wall_s": sum(float(row.get("wall_s") or 0) for row in rows),
        "public_tool_calls": sum(int(row.get("tool_calls") or 0) for row in rows),
        "simulator_duration_s": sum(float(row.get("simulator_duration_s") or 0) for row in rows),
        "failure_reasons": dict(
            Counter(_failed_because(row) for row in rows if not succeeded(row))
        ),
    }


def enumerate_trees(
    rows: Sequence[Receipt], trials: Sequence[str], controls: Sequence[str]
) -> Iterable[ShallowTree]:
    """Enumerate all distinct depth-one threshold partitions of valid dev values."""
    for q in trials:
        yield from (ShallowTree(q, u) for u in controls)
        values = {v for row in rows if row["q"] == q and (v := read_response(row)) is not None}
        ordered = sorted(values)
        # Pure leaf assignments cover thresholds beyond the observed range.
        for first, second in zip(ordered, ordered[1:]):
            threshold = first + (second - first) / 2
            for low, high in permutations(controls, 2):
                yield ShallowTree(q, low, high, threshold)


def _balanced_cells(rows: Sequence[Receipt]) -> dict[tuple[Group, str, str], list[Receipt]]:
    cells = defaultdict(list)
    for row in rows:
        if "planned" in row:
            raise ValueError("Flatten the shared ExperimentRequest receipt before using R1.")
        cell = source_group(row), str(row["q"]), str(row["u"])
        cells[cell].append(row)
    return dict(cells)


def _score(
    tree: ShallowTree,
    groups: Sequence[Group],
    cells: dict[tuple[Group, str, str], list[Receipt]],
) -> dict[str, object]:
    scores = []
    for group in groups:
        unsupported = sorted(u for u in tree.controls if (group, tree.q, u) not in cells)
        if unsupported:
            scores.append({"group": group, "unsupported": unsupported})
            continue
        weight = wins = costs = measured_weight = violations = 0.0
        expected_controls = set()
        actual_controls = Counter()
        failures = Counter()
        for u in sorted(tree.controls):
            cell = cells[group, tree.q, u]
            for row in cell:
                chosen = tree.control(read_response(row))
                if row.get("u_started") is True and chosen is not None:
                    expected_controls.add(chosen)
                if row.get("u_started") is not True:
                    # Control was unavailable. Keep full-request failures without
                    # assigning an action that did not take place.
                    share = 1 / (len(cell) * len(tree.controls))
                elif chosen is None:
                    # A split with invalid readout stops before U. The completed
                    # fixed-pair cost includes U, so it cannot estimate this cost.
                    share = 1 / (len(cell) * len(tree.controls))
                    weight += share
                    failures["invalid_public_readout"] += share
                    continue
                elif _checked_arrival(row) and chosen == u:
                    share = 1 / len(cell)
                    actual_controls[u] += 1
                else:
                    continue
                weight += share
                wins += share * succeeded(row)
                violations += share * _constraint(row)
                if (steps := _cost(row)) is not None:
                    costs += share * steps
                    measured_weight += share
                if not succeeded(row):
                    failures[_failed_because(row)] += share
        unobserved = sorted(expected_controls - set(actual_controls))
        scores.append(
            {
                "group": group,
                "full_success_estimate": wins if weight and not unobserved else None,
                "steps_per_request_estimate": costs
                if measured_weight == weight and weight and not unobserved
                else None,
                "constraint_estimate": violations,
                "matched_reached_paths": sum(actual_controls.values()),
                "unobserved_reached_controls": unobserved,
                "observed_path_weight": weight,
                "failure_estimates": dict(failures),
            }
        )
    supported = bool(scores) and all(row.get("full_success_estimate") is not None for row in scores)
    counts = [
        row["steps_per_request_estimate"]
        for row in scores
        if row.get("steps_per_request_estimate") is not None
    ]
    return {
        "tree": asdict(tree),
        "supported": supported,
        "full_success_estimate": fmean(row["full_success_estimate"] for row in scores)
        if supported
        else None,
        "steps_per_request_estimate": fmean(counts)
        if counts and len(counts) == len(scores)
        else None,
        "constraint_estimate": fmean(row["constraint_estimate"] for row in scores)
        if supported
        else None,
        "groups": scores,
    }


def _rank(score: dict[str, object]) -> tuple:
    steps = score["steps_per_request_estimate"]
    tree = score["tree"]
    return (
        score["constraint_estimate"],
        -score["full_success_estimate"],
        steps if steps is not None else math.inf,
        tree["threshold"] is not None,
        tree["q"] != "empty",
        tree["q"],
        tree["low"],
        tree["high"] or "",
        tree["threshold"] or 0.0,
    )


def select_after_donor(
    parent: ShallowTree,
    rows: Sequence[Receipt],
    donor: Sequence[Receipt],
    *,
    trials: Sequence[str],
    controls: Sequence[str],
    new_u: str,
) -> dict[str, object]:
    """Use the identical real donor data to choose retained and re-estimated structures."""
    if new_u in controls or not donor:
        raise ValueError("H3 requires a new continuation with an actual donor panel.")
    if any(row["u"] != new_u for row in donor):
        raise ValueError("H3 donor rows must be planned for the same new continuation.")
    data = [*rows, *donor]
    enlarged = (*controls, new_u)
    groups = sorted({source_group(row) for row in data})
    cells = _balanced_cells(data)
    missing = [(group, q) for group, q in product(groups, trials) if (group, q, new_u) not in cells]
    if missing:
        return {"status": "missing_donor_support", "missing_group_q": missing}
    # Keep the same Q, response threshold, and invalid-readout stop.
    if parent.threshold is None:
        retained = [ShallowTree(parent.q, u) for u in enlarged]
    else:
        retained = [
            ShallowTree(parent.q, low, high, parent.threshold)
            for low, high in product(enlarged, repeat=2)
        ]
    reestimated = enumerate_trees(data, trials, enlarged)
    compared = {}
    for arm, trees in (("retain", retained), ("reestimate", reestimated)):
        scores = [_score(tree, groups, cells) for tree in trees]
        supported = [score for score in scores if score["supported"]]
        compared[arm] = min(supported, key=_rank) if supported else None
    return {
        "status": "selected_for_independent_rollouts",
        "new_continuation": new_u,
        "development_run_ids": [row.get("run_id") for row in rows],
        "shared_donor_run_ids": [row.get("run_id") for row in donor],
        "parent": asdict(parent),
        "comparison": compared,
    }


def diagnose(
    rows: Sequence[Receipt],
    *,
    trials: Sequence[str],
    controls: Sequence[str],
    partition: str = "e0",
    method=None,
) -> dict[str, object]:
    """Replay the learned and exhaustive depth-one policies on the same fixed-panel inputs."""
    development = [row for row in rows if row["partition"] == partition]
    groups = sorted({source_group(row) for row in development})
    if not groups:
        raise ValueError("E1 requires actual development requests.")
    cells = _balanced_cells(development)
    scores = [
        _score(tree, groups, cells) for tree in enumerate_trees(development, trials, controls)
    ]
    supported = [score for score in scores if score["supported"]]
    winner = min(supported, key=_rank) if supported else None
    if method is None:
        from geoevo.learn import fit_router

        method = fit_router
    learned = None
    fit_report = None
    if winner is not None:
        fit = method(
            [{**row, "partition": "development"} for row in development],
            trials=tuple(trials),
            controls=tuple(controls),
        )
        route = fit.route
        if route is not None:
            tree = ShallowTree(route.q, route.low, route.high, route.threshold)
            learned = _score(tree, groups, cells)
        fit_report = fit.report()

    cell_table = [
        {"group": group, "q": q, "u": u, **panel_summary(cells.get((group, q, u), ()))}
        for group in groups
        for q in trials
        for u in controls
    ]
    comparisons = {}
    for label, score in (("v0_router", learned), ("exhaustive", winner)):
        if score is not None:
            oracle = fmean(
                max(
                    row["rate"]
                    for row in cell_table
                    if row["group"] == group and row["rate"] is not None
                )
                for group in groups
            )
            comparisons[label] = {
                "development": score,
                "development_gap_to_best_observed_cell_per_group": oracle
                - score["full_success_estimate"]
                if score["supported"]
                else None,
                "actual_independent_rollouts": None,
            }
    return {
        "design": "fixed_panel_equal_group_weights_actual_paths",
        "max_q_nodes": 1,
        "trial_pool": list(trials),
        "control_pool": list(controls),
        "development_requests": len(development),
        "development_cost": panel_summary(development),
        "input_receipts": [row.get("run_id") or row["slot"] for row in development],
        "cell_outcomes": cell_table,
        "exhaustive_policy_count": len(scores),
        "supported_policy_count": len(supported),
        "policies": scores,
        "comparisons": comparisons,
        "v0_learner": fit_report,
        "uncertainty": "Request intervals describe count uncertainty within the fixed panel. "
        "Repeats use matched fixed initializations. Selection needs actual independent rollouts.",
    }


def physical_gate(
    panel: dict[str, object],
    rows: Sequence[Receipt],
    registration: dict[str, object],
) -> dict[str, object]:
    """Record the R0 gate and the limit on R1 physical follow-up."""
    gate = panel.get("gate")
    if not gate:
        return {"status": "no_r0_gate", "active_probe_slice": None, "h3_cost_slice": None}
    active = gate["active_probe_slices"]
    if active:
        return {
            "status": "active_probe_eligible",
            "active_probe_slice": active[0],
            "h3_cost_slice": None,
        }
    result = {"status": gate["status"], "active_probe_slice": None, "h3_cost_slice": None}
    if not gate["feedback_without_probe_covers_all"]:
        return result
    narrow = registration["h3"].get("common_coverage_cost_gate")
    if (
        not narrow
        or gate["status"] != "no_extra_probe_needed"
        or not gate["entry_repeatable"]
        or not gate["all_conditions_reachable"]
    ):
        return result
    trials = registration["e1"]["q"]
    controls = registration["e1"]["u"]
    cells = _balanced_cells(rows)
    groups = sorted({source_group(row) for row in rows})
    goals = list(dict.fromkeys(goal for _, goal in groups))
    result["h3_cost_checks"] = []
    for goal, q in product(goals, [q for q in trials if q != "empty"]):
        selected = [group for group in groups if group[1] == goal]
        if len(selected) != 2:
            continue
        conditions = [condition for condition, _ in selected]
        feedback_counts = {
            group[0]: sum(map(succeeded, cells.get((group, q, "feedback"), ())))
            for group in selected
        }
        check = {
            "q": q,
            "goal": goal,
            "feedback_successes_by_condition": feedback_counts,
            "required_successes_per_condition": narrow["required_repeats"],
            "minimum_response_gap_m": narrow["minimum_response_gap_m"],
        }
        result["h3_cost_checks"].append(check)
        ranges = []
        for group in selected:
            crossed = [row for u in controls for row in cells.get((group, q, u), ())]
            values = [read_response(row) for row in crossed if _checked_arrival(row)]
            if len(values) != narrow["required_repeats"] * len(controls) or None in values:
                break
            ranges.append((min(values), max(values)))
        if len(ranges) != 2:
            check["result"] = "missing_valid_crossed_response"
            continue
        first, second = sorted(ranges)
        separation = second[0] - first[1]
        check.update(
            observed_response_gap_m=separation,
            response_ranges_m=dict(zip(conditions, ranges, strict=True)),
        )
        repeatable = all(count == narrow["required_repeats"] for count in feedback_counts.values())
        if not repeatable:
            check["result"] = "post_probe_feedback_success_not_repeatable"
        elif separation < narrow["minimum_response_gap_m"]:
            check["result"] = "public_response_gap_below_threshold"
        else:
            check["result"] = "conditionally_eligible"
            result["h3_cost_slice"] = {
                "q": q,
                "goal": goal,
                "conditions": conditions,
                "response_ranges_m": dict(zip(conditions, ranges, strict=True)),
                "response_gap_m": separation,
                "requires_same_generated_compatible_new_u": True,
            }
            break
    return result


def _load_panel(data: object) -> list[Receipt]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("receipts", "requests", "cases"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError("Panel requires a list of shared experiment receipts.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="fixed E0 panel receipts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path, default=REGISTRATION)
    parser.add_argument("--trials", nargs="+")
    parser.add_argument("--controls", nargs="+")
    parser.add_argument("--partition")
    args = parser.parse_args()
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    panel = json.loads(args.evidence.read_text(encoding="utf-8"))
    rows = _load_panel(panel)
    protocol = registration["e1"]
    partition = args.partition or protocol["partition"]
    report = diagnose(
        rows,
        trials=args.trials or protocol["q"],
        controls=args.controls or protocol["u"],
        partition=partition,
    )
    report["input"] = str(args.evidence)
    report["registration"] = str(args.registration)
    if isinstance(panel, dict):
        report["source_registration_id"] = panel.get("registration_id")
        report["source_panel_evaluation"] = {
            key: panel[key] for key in ("denominator", "successes", "cost") if key in panel
        }
        report["physical_gate"] = physical_gate(
            panel, [row for row in rows if row["partition"] == partition], registration
        )
    report["additional_physical_requests"] = 0
    report["model_calls"] = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(f"R1 E1 diagnostic: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
