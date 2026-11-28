"""Full-request evidence over a frozen denominator, with native pairing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from geoevo.h3_archive_evidence import COSTS, count
from geoevo.m3_report import constrained, read, verified_rollout

CONTROL_STEP_S = .05
INTEGRATION_SUBSTEP_S = .002
TIME_RESOLUTION = {
    "control_step_s": CONTROL_STEP_S, "integration_substep_s": INTEGRATION_SUBSTEP_S,
    "action_divergence_resolution": "control step",
}


def endpoint(receipt: Path, *, assignment=None, program=None, route=None, score=None,
             evidence_class="native") -> dict:
    """Bind a receipt to its exact assignment and program, then apply the task scorer.

    The optional scorer receives the native run directory, pair and receipt.
    It returns task-specific evidence and can refine success and constraint
    using the registered host predicates.
    """
    row = read(receipt)
    if assignment is not None and read(receipt.with_name("request.json")) != assignment:
        raise ValueError(f"Receipt differs from registered assignment: {receipt}")
    if program is not None and receipt.with_name("program.py").read_bytes() != program.read_bytes():
        raise ValueError(f"Executed program differs from frozen source: {receipt}")
    result = {
        "slot": row["slot"], "condition": row["condition"], "seed": row["seed"],
        "repeat": row["repeat"], "partition": row["partition"], "goal": row["goal"],
        "limits": {"max_steps": row["max_steps"], "timeout_s": row["timeout_s"],
                   "invalid_sensor": row["invalid_sensor"]},
        "task_version": row["version"],
        "planned_q": row["q"], "planned_u": row["u"], "actual_q": row.get("actual_q"),
        "actual_u": row.get("actual_u"), "run_id": row.get("run_id"), "receipt": str(receipt),
        "frozen_program": None if program is None else str(program), "evidence_class": evidence_class,
        "steps": row.get("steps_executed"), "tool_calls": row.get("tool_calls"),
        "simulator_s": row.get("simulator_duration_s"), "wall_s": row.get("wall_s"),
        "verified": False, "success": False, "constraint": constrained(row),
        "state": "terminal_failure" if row.get("status") == "wall_timeout" else "unresolved",
        "failure_reason": row.get("failure_reason"), "failed_phase": row.get("failed_phase"),
        "termination": row.get("termination_reason"), "constraints": row.get("constraints"),
    }
    if not verified_rollout(receipt, row):
        return result
    run = receipt.parent.parent / row["run_dir"]
    pair = read(run / "pair.json")
    native_source = run / "source/program-result.json"
    if evidence_class != "synthetic" and (
        read(run / "run.json").get("status") != "finalized"
        or row.get("response") != pair.get("response")
    ):
        raise ValueError(f"Native endpoint is incomplete or response is inconsistent: {receipt}")
    if evidence_class != "synthetic":
        runtime = read(native_source).get("result")
        if not isinstance(runtime, dict):
            if row.get("program_ok") or row["q_started"] is True or row["u_started"] is True:
                raise ValueError(f"Missing native program result: {receipt}")
        else:
            for role in ("q", "u"):
                started = row[f"{role}_started"] is True
                actual = runtime.get(f"selected_{role}", row[role]) if started else None
                if (runtime.get(f"{role}_started") is True) != started or row[f"actual_{role}"] != actual:
                    raise ValueError(f"Executed {role.upper()} differs from native runtime: {receipt}")
        if route is not None and row["q_started"] and row["actual_q"] != route["q"]:
            raise ValueError(f"Executed Q differs from frozen route: {receipt}")
        if route is not None and row["u_started"]:
            response = row.get("response")
            upper = route["threshold"] is not None and response is not None and response > route["threshold"]
            if row["actual_u"] != (route["high"] if upper else route["low"]):
                raise ValueError(f"Executed U differs from frozen route: {receipt}")
    result.update(
        verified=True, success=row["task_success"] is True and not result["constraint"], state="verified",
        run=str(run), program=str(run / "source/program.py"),
        pair=str(run / "pair.json"), trace=str(run / "episode/steps.jsonl"),
        native_program_result=str(native_source),
        scoring_version=f"{row.get('worker_module', 'synthetic-worker')}:{row['version']}",
    )
    if score is not None:
        result.update(score(run, pair, row))
    return result


def _actions(record: dict) -> list[dict]:
    path = Path(record["trace"])
    native = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [item["step_index"] for item in native] != list(range(1, record["steps"] + 1)):
        raise ValueError(f"Native controls differ from the terminal budget: {path}")
    return native


def match_entry(left: dict, right: dict, *, before_q: bool = False) -> dict:
    """Match registered conditions, calibrated public entry and native initial state."""
    if left.get("evidence_class") != right.get("evidence_class") or any(left[key] != right[key] for key in (
        "seed", "goal", "condition", "partition", "repeat", "limits", "scoring_version",
    )):
        return {"matched": False, "reason": "Different registered request or scoring context"}
    pairs = [read(Path(item["pair"])) for item in (left, right)]
    runs = [Path(item["run"]) for item in (left, right)]
    if left.get("evidence_class") != "synthetic":
        initial = []
        for run, pair in zip(runs, pairs, strict=True):
            snapshot = pair["host_evaluation"]["initial"]
            final = pair["host_evaluation"]["final"]
            static = {
                field: value for field, value in snapshot.items()
                # Some wrappers alias accumulating traces into their initial snapshot.
                if not (isinstance(value, (list, dict)) and value == final.get(field)
                        and field.endswith(("samples", "contact_events", "violations")))
            }
            initial.append((static, read(run / "episode/reset.json")["observation"]))
        if initial[0] != initial[1]:
            return {"matched": False, "reason": "Native initial evidence differs"}
    for phase in ("reset", "before_q") if before_q else ("reset",):
        frames = []
        for run, pair in zip(runs, pairs, strict=True):
            with np.load(run / pair["public_entry_frames"], allow_pickle=False) as archive:
                frames.append({key: archive[key] for key in archive if key.startswith(phase)})
        first, second = frames
        if not (
            first and first.keys() == second.keys()
            and pairs[0]["public_samples"][phase] == pairs[1]["public_samples"][phase]
            and all(np.array_equal(image, second[key], equal_nan=True) for key, image in first.items())
        ):
            return {"matched": False, "reason": f"Public {phase} differs"}
    return {"matched": True}


def action_comparison(left: dict, right: dict, *, phases: Mapping | None = None) -> dict:
    """Compare full action streams and optionally compare explicitly aligned phases."""
    first, second = _actions(left), _actions(right)
    timing_fields = ("step_index", "simulator_time_s", "ok", "terminated", "truncated")
    shortest = min(len(first), len(second))
    diverged = next(
        (i for i, (a, b) in enumerate(zip(first, second)) if a["action"] != b["action"]), shortest
    )
    same = diverged == len(first) == len(second)
    aligned = {}
    for phase, windows in (phases or {}).items():
        a_range, b_range = windows
        a_start, a_end = a_range
        b_start, b_end = b_range
        if not (0 <= a_start < a_end <= len(first) and 0 <= b_start < b_end <= len(second)):
            raise ValueError(f"Invalid native action interval for {phase}: {windows}")
        aligned[phase] = {"step_windows": windows, "identical_actions": (
            [row["action"] for row in first[a_start:a_end]]
            == [row["action"] for row in second[b_start:b_end]]
        )}
    return {
        "equivalence": "whole_request" if same else
        "aligned_phase" if any(row["identical_actions"] for row in aligned.values()) else "none",
        "first_different_action_step": None if same else diverged + 1,
        "first_different_command_step": None if diverged == shortest else diverged + 1,
        "action_prefix_steps": diverged,
        "same_timing_and_step_status": (
            len(first) == len(second)
            and all(all(a.get(key) == b.get(key) for key in timing_fields)
                    for a, b in zip(first, second))
        ),
        "aligned_phases": aligned,
    }


def coverage(cells: Sequence[dict | None]) -> dict:
    """Keep the full denominator and consumed costs, including failed limits."""
    stats = count(cells)
    known = [row for row in cells if row and row.get("state") == "terminal_failure"]
    unresolved = [row for row in cells if row and row.get("state") == "unresolved"]
    stats["constraint_slots"] += sum(bool(row["constraint"]) for row in known)
    for key in COSTS:
        charged = sum(row.get(key) or 0 for row in known)
        stats["cost"][key] += charged
        stats["failed_cost"][key] += charged
    stats.update(terminal_failures_without_native_score=len(known),
                 unresolved=len(unresolved), absent=sum(row is None for row in cells),
                 unresolved_cost={key: sum(row.get(key) or 0 for row in unresolved) for key in COSTS})
    stats["failed_runs"].extend({
        key: row.get(key) for key in ("receipt", "steps", "failed_phase", "failure_reason", "termination")
    } for row in known)
    return stats


def compare_registered(expected: Sequence, roles: Mapping, pairs: Sequence | None = None,
                       check_pair=None) -> dict:
    """Compare roles on a frozen layout set, tracking missing and shared runs.

    A reused run can supply several roles only in the same matched cell and
    with exactly the same receipt, source and scoring evidence.
    """
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("The registered comparison denominator is empty or duplicated")
    assignments = set(expected)
    seen = {}
    for role, records in roles.items():
        if set(records) - assignments:
            raise ValueError(f"{role} has evidence outside the registered assignments")
        for key, row in records.items():
            if not row or not row["verified"]:
                continue
            run_id = row.get("run_id")
            if not run_id:
                raise ValueError(f"Verified {role}/{key} has no native identity")
            identity = (key, *(row.get(field) for field in (
                "receipt", "run", "task_version", "program", "scoring_version",
                "condition", "actual_q", "actual_u", "success", "constraint", "steps", "evidence_class",
            )))
            if seen.setdefault(run_id, identity) != identity:
                raise ValueError(f"Native run crosses assignments or evidence bindings: {run_id}")
    stats = {role: coverage([records.get(key) for key in expected]) for role, records in roles.items()}
    contrasts = {}
    for left, right in combinations(roles, 2) if pairs is None else pairs:
        cases = []
        for key in expected:
            a, b = (roles[role].get(key) for role in (left, right))
            detail = {"assignment": key, "candidate": a, "control": b, "state": "missing",
                      "whole_request_steps_saved": None}
            if a and b and a["verified"] and b["verified"]:
                shared = a["run_id"] == b["run_id"]
                if shared:
                    checks = {"matched": True}
                elif check_pair is None:
                    checks = match_entry(a, b)
                else:
                    checks = check_pair(key, left, right, a, b)
                detail.update(checks)
                detail["state"] = "shared_run" if shared else "paired" if checks["matched"] else "unmatched"
                if checks["matched"] and all(row["success"] and not row["constraint"] for row in (a, b)):
                    detail["whole_request_steps_saved"] = b["steps"] - a["steps"]
                if shared:
                    detail["actions"] = {"equivalence": "whole_request", "first_different_action_step": None}
            cases.append(detail)
        states = Counter(row["state"] for row in cases)
        deltas = [row["whole_request_steps_saved"] for row in cases
                  if row["whole_request_steps_saved"] is not None]
        contrasts[f"{left}_vs_{right}"] = {
            "expected": len(expected), "observed": states["paired"] + states["shared_run"],
            "missing": states["missing"] + states["unmatched"], "unmatched": states["unmatched"],
            "shared_run": states["shared_run"], "clean_step_pairs": len(deltas),
            "mean_clean_steps_saved": mean(deltas) if deltas else None,
            "mean_steps_saved_when_all_pairs_clean": mean(deltas) if len(deltas) == len(expected) else None,
            "pairs": cases,
        }
    return {"expected_per_role": len(expected), "roles": stats, "comparisons": contrasts,
            "unique_runs": len(seen)}
