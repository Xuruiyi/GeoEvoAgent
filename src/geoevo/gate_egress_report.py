"""Score frozen egress schedules from matched public frames and native receipts."""

from dataclasses import asdict
from itertools import combinations

from geoevo.decision_window_gate_report import _entry_pair
from geoevo.gate_access_report import (
    _development_calibration,
    _entry,
    _independent,
    _solvability,
    episode_evidence,
)
from geoevo.gate_egress_task import GOAL, VERSION, WORKER_MODULE
from geoevo.m3_supplement import planned_requests, raw, read

COST = ("steps", "simulator_s", "tool_calls", "wall_s")
ENTRY = ("entry-first", "entry-rest")


def _entry_evidence(row, config):
    result = _entry(row, config)
    axial = config["axial_normal_component"]
    direction = result["direction"]
    reads = row["strokes"].get("inline", {}).get("public", {})
    red_read_s = reads.get("clear_s")
    contact_rows = row["load_bearing_contact_summary"]
    first_yellow = min(
        (contact["first"] for contact in contact_rows if contact["other_geom"] == "release_tab"
         and contact["gripper_surface"] == "fingerpad"),
        key=lambda contact: (contact["step"], contact["substep"]), default=None,
    )
    checks = result["checks"]
    checks["red_rebind_before_yellow_contact"] = bool(
        red_read_s is not None and first_yellow and round(red_read_s * 20) < first_yellow["step"]
    )
    for phase, sign, color in (("inline", direction, "red"), ("release", 1, "yellow")):
        stroke = row["strokes"].get(phase, {})
        checks[f"planned_{color}_axial_pad_contact"] = any(
            item["directed_normal_x"] * sign >= axial
            for item in row["planned_pad_contacts"].get(phase, [])
        )
        stroke["first_axial_pad_contact"] = next((
            item for item in row["planned_pad_contacts"].get(phase, [])
            if item["directed_normal_x"] * sign >= axial
        ), None)
    result.update(first_yellow_pad_contact=first_yellow,
                  first_failed_check=next((key for key, value in checks.items() if not value), None),
                  entry_qualified=all(checks.values()))
    return result


def _action_cost(actions, steps):
    if sum(item["steps"] for item in actions) != steps:
        raise ValueError("Public action trace and native accumulated steps differ")
    phases = {}
    used = 0
    for item in actions:
        phase = item["phase"]
        count = item["steps"]
        if (
            item["request_remaining_before"] != 799 - used
            or item["request_remaining_after"] != 799 - used - count
            or item["segment_remaining_after"] != item["segment_remaining_before"] - count
            or not 0 <= count <= item["max_steps"] <= min(item["request_remaining_before"],
                                                          item["segment_remaining_before"])
            or (item["call_ok"] and item["tolerance_rad"] in (.007, .017)
                and item["joint_error_rad"] > item["tolerance_rad"])
        ):
            raise ValueError(f"Action exceeds frozen allocation or waypoint tolerance: {phase}")
        used += count
        phases[phase] = phases.get(phase, 0) + count
    return phases


def read_slots(panel, allocation):
    spec = read(panel / "registration.json")
    stage = spec["active_stage"]
    requests = planned_requests(spec, stage, goal=GOAL, version=VERSION)
    if spec["worker_module"] != WORKER_MODULE or read(panel / "schedule.json") != [asdict(r) for r in requests]:
        raise ValueError("Schedule or worker differs from frozen egress assignments")
    paths = {path["id"]: path["args"] for path in spec["stages"][stage]["paths"]}
    rows, entries = [], []
    for request in requests:
        path = panel / request.slot / "receipt.json"
        row = {
            "allocation": allocation, "slot": request.slot, "seed": request.seed, "condition": request.condition,
            "design": paths[request.u], "receipt": None, "verified": False, "state": "not_started",
        }
        rows.append(row)
        if not path.is_file():
            if path.parent.exists():
                row["state"] = "partial_without_receipt"
            continue
        row["receipt"] = str(path)
        try:
            evidence = raw(request, panel)
            receipt = evidence["receipt"]
            row.update(
                run_id=receipt["run_id"], steps=receipt["steps_executed"], simulator_s=receipt["simulator_duration_s"],
                tool_calls=receipt["tool_calls"], wall_s=receipt["wall_s"], termination=receipt["termination_reason"],
                failure_reason=receipt["failure_reason"], failed_phase=receipt.get("failed_phase"),
                constraints=receipt["constraints"], actual_q=receipt["actual_q"], actual_u=receipt["actual_u"],
                response_m=receipt["response"],
            )
            if receipt["worker_module"] != WORKER_MODULE:
                raise ValueError("Receipt names a different worker")
            if not evidence["verified"]:
                row["state"] = "limit" if receipt["status"] == "wall_timeout" else "unverified_receipt"
                continue
            diagnostics = evidence["public_diagnostics"] or {}
            host = evidence["host"]
            row["phase_steps"] = _action_cost(diagnostics["actions"], receipt["steps_executed"])
            row["public_waypoints"] = diagnostics["waypoints"]
            row["public_decisions"] = diagnostics["decisions"]
            row.update(episode_evidence(host, diagnostics))
            final = host["final"]
            columns = final["contact_sample_columns"]
            contacts = [dict(zip(columns, point, strict=True)) for point in final["contact_samples"]]
            row["planned_pad_contacts"] = {
                phase: [item for item in contacts
                        if stroke["push_control_window"][0] < item["step"] <= stroke["push_control_window"][1]
                        and item["other_geom"] == ("release_tab" if phase == "release" else "handle_tab")
                        and item["gripper_surface"] == "fingerpad" and item["normal_force_n"] > 0]
                for phase, stroke in row["strokes"].items() if stroke["push_control_window"] is not None
            }
            if (row["actual_q"], row["actual_u"]) != tuple(
                name if receipt[started] else None
                for name, started in zip(row["design"], ("q_started", "u_started"), strict=True)
            ):
                raise ValueError("Executed Q and U identities differ from registration")
            if not row["native_samples_cover_request"] or not row["native_contact_covers_request"]:
                raise ValueError("Incomplete native step or contact coverage")
            if row["physical_violations"]:
                state = "physical_violation"
            elif receipt["constraints"] or row["failure_reason"] in (
                "request_budget", "request_budget_before_gripper",
            ) or (receipt["steps_executed"] == 799 and receipt["termination_reason"] == "program_error"):
                state = "limit"
            elif receipt["task_success"]:
                state = "complete"
            elif receipt["termination_reason"] == "program_error":
                state = "program_or_control_failure"
            elif row["actual_branch"] is not None:
                state = "physical_failure"
            else:
                state = "undetermined_failure"
            row.update(state=state, verified=True)
            if allocation in ENTRY:
                row["entry"] = _entry_evidence(row, spec["entry_criteria"])
            frames = panel / receipt["run_dir"] / "episode/public-entry.npz"
            if frames.is_file():
                entries.append({
                    "slot": row["slot"], "seed": row["seed"], "condition": row["condition"],
                    "frames": frames, "entry": evidence["public_samples"], "initial": host["initial"],
                })
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(state="unverified_receipt", verified=False, evidence_error=str(error))
    return rows, entries


def entry_coverage(rows):
    qualified = [row for row in rows if row["entry"]["entry_qualified"]]
    covered = sorted({(row["seed"], row["condition"]) for row in qualified})
    directions = sorted({row["entry"]["direction"] for row in qualified})
    return {"entry_qualified": len(qualified), "qualified_layout_linkages": covered,
            "qualified_directions": directions}


def summarize(rows, entries):
    pairs = [_entry_pair(a, b) for a, b in combinations(entries, 2) if a["seed"] == b["seed"]]
    expected = sum(a["seed"] == b["seed"] for a, b in combinations(rows, 2))
    phase_cost = {}
    for row in rows:
        for phase, steps in row.get("phase_steps", {}).items():
            phase_cost[phase] = phase_cost.get(phase, 0) + steps
    return {
        "denominator": len(rows), "receipt_slots": sum(row["receipt"] is not None for row in rows),
        "verified": sum(row["verified"] for row in rows),
        "all_registered_entries_matched": bool(pairs) and len(pairs) == expected and all(
            item["matched"] for item in pairs
        ),
        "states": {state: sum(row["state"] == state for row in rows)
                   for state in sorted({row["state"] for row in rows})},
        "cost": {key: sum(row.get(key) or 0 for row in rows) for key in COST},
        "phase_step_cost": phase_cost, "entry_pairs": pairs, "slots": rows,
    }


def outcome(allocation, summary, *, combined=None, cross=None, threshold=None, floor=.006):
    rows = summary["slots"]
    if summary["verified"] != summary["denominator"] or not summary["all_registered_entries_matched"]:
        return "closed_evidence_or_entry_match_incomplete", {}
    if allocation == "entry-first":
        metrics = entry_coverage(rows)
        return ("activate_entry_rest" if metrics["entry_qualified"] == 2 else "closed_first_pair"), metrics
    if allocation == "entry-rest":
        metrics = entry_coverage(combined["slots"])
        enough = (combined["all_registered_entries_matched"] and len(metrics["qualified_layout_linkages"]) == 4
                  and metrics["qualified_directions"] == [-1, 1])
        return ("activate_solvability" if enough else "closed_entry_coverage"), metrics
    if allocation == "solvability":
        decision, counts = _solvability(rows)
        return decision, {"complete_by_control": counts}
    if allocation == "cross":
        return "activate_repeat", {}
    if allocation == "repeat":
        return _development_calibration(cross["slots"], rows, floor)
    return _independent(rows, threshold, floor)
