"""Common read-only evidence and comparisons for the archived H3 panels."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from geoevo.batch2_protocol import _phase_records
from geoevo.learn import fit_router
from geoevo.m3_report import constrained, read, verified_rollout

EVIDENCE_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)
COSTS = ("steps", "tool_calls", "simulator_s", "wall_s")
CONTEXT = ("goal", "seed", "condition", "partition", "repeat", "max_steps", "timeout_s", "invalid_sensor")
RULE_PAIRS = (("reselect_q", "keep_old_q"), ("reselect_q", "always_empty"), ("keep_old_q", "always_empty"))


@dataclass
class Native:
    """A bound receipt, its verified action stream, and its public entry record."""

    row: dict
    pair: dict
    run: Path
    receipt: Path
    program: bytes
    steps: list[dict]
    entry: dict


def load_native(folder: Path) -> Native:
    """Read a complete execution without importing or running its source."""
    receipt = folder / "receipt.json"
    row = read(receipt)
    if not verified_rollout(receipt, row):
        raise ValueError(f"Unverified request/receipt/native terminal: {receipt}")
    run = folder.parent / row["run_dir"]
    pair = read(run / "pair.json")
    steps = [json.loads(line) for line in (run / "episode/steps.jsonl").read_text().splitlines()]
    if [step["step_index"] for step in steps] != list(range(1, row["steps_executed"] + 1)):
        raise ValueError(f"Incomplete native steps: {run}")
    entry = _phase_records(run, pair)
    if not entry:
        raise ValueError(f"Missing pre-Q entry: {run}")
    return Native(row, pair, run, receipt, (folder / "program.py").read_bytes(), steps, entry)


def observation(native: Native) -> dict:
    """Keep native identity, outcome and the realized costs of failed requests."""
    row, pair = native.row, native.pair
    samples = pair["public_samples"]
    return {
        "verified": True, "run_id": row["run_id"],
        "receipt": str(native.receipt), "run": str(native.run),
        "request": str(native.receipt.with_name("request.json")),
        "program": str(native.receipt.with_name("program.py")),
        "trace": str(native.run / "episode/steps.jsonl"),
        "pair": str(native.run / "pair.json"), "outcome": str(native.run / "outcome.json"),
        **{key: row[key] for key in CONTEXT},
        "planned_q": row["q"], "planned_u": row["u"],
        "actual_q": row["actual_q"], "actual_u": row["actual_u"],
        "q_started": row["q_started"], "u_started": row["u_started"],
        "success": row["task_success"] and row["program_ok"] and not constrained(row),
        "constraint": constrained(row), "constraints": row["constraints"],
        "steps": row["steps_executed"], "tool_calls": row["tool_calls"],
        "simulator_s": row["simulator_duration_s"], "wall_s": row["wall_s"],
        "termination": row["termination_reason"], "failed_phase": row["failed_phase"],
        "failure_reason": row["failure_reason"], "response": pair["response"],
        "response_valid": pair["q_response"]["valid"],
        "observation_simulator_s": {phase: value["timestamp_s"] if value else None
                                    for phase, value in samples.items()},
        "started_at": read(native.run / "run.json")["started_at"],
    }


def matching_fields(left: Native, right: Native) -> dict:
    """Check the full public prefix, hidden initial state and request resources."""
    def native_entry(native):
        # The retainer's initial snapshot also references its growing episode
        # contact buffer. Only samples through the shared entry are pre-Q.
        initial = native.pair["host_evaluation"]["initial"].copy()
        if "contact_samples" in initial:
            pre_q_steps = len(native.entry["prefix_steps"])
            initial["contact_samples"] = initial["contact_samples"][:pre_q_steps]
        return initial

    return {
        "assignment_and_limits": all(left.row[key] == right.row[key] for key in CONTEXT),
        "public_entry_and_prefix": left.entry.keys() == right.entry.keys() and all(
            np.array_equal(value, right.entry[key], equal_nan=True)
            if isinstance(value, np.ndarray) else value == right.entry[key]
            for key, value in left.entry.items()
        ),
        "native_initial": native_entry(left) == native_entry(right),
    }


def compare_actions(left: Native, right: Native) -> dict:
    """Compare whole native commands and simulation timing at each step."""
    first, second = left.steps, right.steps
    prefix = next(
        (index for index, (a, b) in enumerate(zip(first, second)) if a["action"] != b["action"]),
        min(len(first), len(second)),
    )
    keys = ("step_index", "simulator_time_s", "ok", "terminated", "truncated")
    return {
        "same_program_bytes": left.program == right.program,
        "same_action_vectors": prefix == len(first) == len(second),
        "action_prefix_steps": prefix,
        "first_different_action_step": None if prefix == len(first) == len(second) else prefix + 1,
        "same_timing_and_step_status": (
            len(first) == len(second)
            and all(all(a[key] == b[key] for key in keys) for a, b in zip(first, second))
        ),
        "same_native_final": left.pair["host_evaluation"] == right.pair["host_evaluation"],
    }


def _run_counts(panel):
    # One execution can implement several rules pointing at the same cell.
    # Two different registered cells need two native executions.
    return Counter(
        cell["run_id"] for cells in panel.values() for cell in cells.values()
        if cell.get("verified")
    )


def ranking(panel: dict, q_order: list[str], u: str) -> dict:
    """Reuse the fixed router scorer and require every registered condition."""
    rows = []
    observed = set()
    uses = _run_counts(panel)
    for key, cells in panel.items():
        for q, cell in cells.items():
            if not cell.get("verified") or cell.get("entry_compatible") is False:
                continue
            if uses[cell["run_id"]] != 1:
                continue
            observed.add((key, q))
            rows.append({
                "partition": "development", "q": q, "u": u, "seed": cell["seed"],
                "goal": cell["goal"], "condition": cell["condition"], "repeat": cell.get("repeat", 1),
                "steps_executed": cell["steps"], "task_success": cell["success"],
                "program_ok": True, "constraints": cell["constraint"], "run_id": cell["run_id"], "slot": key,
            })
    scores = fit_router(rows, trials=tuple(q_order), controls=(u,), allow_split=False).scores
    eligible = sorted(
        (s for s in scores if s.complete and s.groups == len(panel)),
        key=lambda s: (s.violations, -s.successes, s.mean_steps, q_order.index(s.route.q)),
    )
    eligible_qs = {s.route.q for s in eligible}
    best = eligible[0] if eligible else None
    tied = [s.route.q for s in eligible if (s.violations, s.successes, s.mean_steps)
            == (best.violations, best.successes, best.mean_steps)] if best else []
    return {
        "choice": best.route.q if best else None,
        "ties_at_best": tied if len(tied) > 1 else [],
        "ranked": [asdict(s) for s in eligible],
        "unsupported": {
            q: [slot for slot in panel if (slot, q) not in observed]
            for q in q_order if q not in eligible_qs
        },
    }


def rule_paths(old: str | None, new: str | None) -> dict:
    """Resolve the three rules to paths that all use the same supplied U."""
    return {"keep_old_q": old, "reselect_q": new, "always_empty": "empty"}


def count(cells: list[dict | None]) -> dict:
    """Keep expected slots, native successes, and known consumption as separate counts."""
    known = [cell for cell in cells if cell and cell["verified"]]
    unique = list({cell["run_id"]: cell for cell in known}.values())
    failed = [cell for cell in unique if not cell["success"]]
    return {
        "expected": len(cells), "observed": len(unique), "missing": len(cells) - len(unique),
        "unique_runs": len(unique), "successes": sum(cell["success"] for cell in unique),
        "constraint_slots": sum(cell["constraint"] for cell in unique),
        "cost": {key: sum(cell.get(key) or 0 for cell in unique) for key in COSTS},
        "mean_steps_all": mean(cell["steps"] for cell in unique) if unique and len(unique) == len(cells) else None,
        "failed_cost": {key: sum(cell.get(key) or 0 for cell in failed) for key in COSTS},
        "failed_runs": [{key: cell.get(key) for key in
                         ("receipt", "steps", "failed_phase", "failure_reason", "termination")} for cell in failed],
    }


def compare(panel: dict, paths: dict, check_pair, pairs=RULE_PAIRS) -> dict:
    """Compare matching paths; count shared executions and never infer a missing arm."""
    result = {}
    uses = _run_counts(panel)
    for left, right in pairs:
        qa, qb = paths[left], paths[right]
        details = []
        for slot, cells in panel.items():
            a, b = cells.get(qa), cells.get(qb)
            pair = {"slot": slot, "candidate_q": qa, "control_q": qb, "candidate": a, "control": b}
            if not (a and b and a["verified"] and b["verified"]):
                pair["state"] = "missing_path"
            elif uses[a["run_id"]] != 1 or uses[b["run_id"]] != 1:
                pair["state"] = "conflicting_run_identity"
            elif a.get("entry_compatible") is False or b.get("entry_compatible") is False:
                pair["state"] = "unmatched"
            elif a["run_id"] == b["run_id"]:
                pair.update(state="shared_run", clean_step_saving=0 if a["success"] and not a["constraint"] else None)
            else:
                checks = check_pair(a, b)
                pair.update(checks)
                if not checks["matched"]:
                    pair["state"] = "unmatched"
                else:
                    pair.update(
                        state="paired",
                        clean_step_saving=(b["steps"] - a["steps"] if a["success"] and b["success"]
                                           and not a["constraint"] and not b["constraint"] else None),
                    )
            details.append(pair)
        observed = [d for d in details if d["state"] in {"paired", "shared_run"}]
        deltas = defaultdict(list)
        for pair in observed:
            if pair["clean_step_saving"] is not None:
                deltas[pair["candidate"]["condition"]].append(pair["clean_step_saving"])
        cost_pairs = sum(map(len, deltas.values()))
        result[f"{left}_vs_{right}"] = {
            "expected_pairs": len(panel), "observed_pairs": len(observed),
            "missing_pairs": len(panel) - len(observed),
            "independent_distinct_path_pairs": sum(d["state"] == "paired" for d in observed),
            "shared_path_pairs": sum(d["state"] == "shared_run" for d in observed),
            "success_gains": sum(d["candidate"]["success"] and not d["control"]["success"] for d in observed),
            "success_losses": sum(d["control"]["success"] and not d["candidate"]["success"] for d in observed),
            "constraint_gains": sum(not d["candidate"]["constraint"] and d["control"]["constraint"] for d in observed),
            "constraint_losses": sum(d["candidate"]["constraint"] and not d["control"]["constraint"] for d in observed),
            "clean_cost_pairs": cost_pairs,
            "clean_step_saving_by_condition": {condition: {"pairs": len(values), "mean": mean(values),
                                                          "range": [min(values), max(values)]}
                                               for condition, values in deltas.items()},
            "total_clean_step_saving": sum(map(sum, deltas.values())) if deltas else None,
            "mean_clean_step_saving": mean(map(mean, deltas.values())) if cost_pairs == len(panel) and deltas else None,
            "pairs": details,
        }
    return result


def summarize(panel: dict, paths: dict, check_pair, *, all_candidates: bool = True) -> dict:
    """Report rule and candidate coverage over the predeclared slots."""
    qs = list(next(iter(panel.values()))) if panel else []
    uses = _run_counts(panel)
    rule_cells = {}
    for rule, q in paths.items():
        selected = []
        for cells in panel.values():
            cell = cells.get(q)
            if cell and cell.get("verified") and uses[cell["run_id"]] == 1:
                selected.append(cell)
            else:
                selected.append(None)
        rule_cells[rule] = selected
    return {
        "slots": panel, "rule_q": paths,
        "rules": {rule: count(cells) for rule, cells in rule_cells.items()},
        "rule_pairs": compare(panel, paths, check_pair) if paths else {},
        "candidate_pairs": compare(panel, dict(zip(qs, qs)), check_pair, combinations(qs, 2))
        if all_candidates else {},
        "unique_rule_runs": len({cell["run_id"] for cells in rule_cells.values() for cell in cells if cell}),
    }
