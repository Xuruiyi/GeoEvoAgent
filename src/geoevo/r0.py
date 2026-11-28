"""Run the registered E0 physical-response panel for the M1 slider."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from statistics import mean
import time

from cap_harness.artifacts import atomic_json
from geoevo.experiments import ExperimentRequest, collect_pairs
from geoevo.slider_program import ENTRY

REGISTRATION = Path(__file__).resolve().parents[2] / "configs/geoevo/r0.json"

# Panda planar kinematic calibration at z = 0.015 (stroke) and 0.142 (clear).
# Each row has base-frame x and joints 2, 4 and 6 in radians. The remaining
# joints keep the centered, level M1 gripper orientation.
STROKE = (
    (0.42, (0.431330, -2.664773, 3.223103)),
    (0.53, (0.564783, -2.317764, 3.009548)),
    (0.565, (0.617897, -2.196246, 2.941143)),
    (0.585, (0.650620, -2.123665, 2.901285)),
    (0.625, (0.721813, -1.970106, 2.818919)),
    (0.655, (0.781064, -1.845742, 2.753806)),
    (0.67, (0.812955, -1.779819, 2.719774)),
)
LIFT = (
    (0.42, (-0.019822, -2.745185, 2.852363)),
    (0.53, (0.227277, -2.384157, 2.738434)),
    (0.585, (0.349420, -2.187268, 2.663688)),
    (0.625, (0.441504, -2.033310, 2.601814)),
    (0.67, (0.551530, -1.844624, 2.523154)),
)

PUBLIC_READOUT = """
def slider_front_x(observation):
    camera = observation.cameras["agentview"]
    rgb = camera.rgb
    depth = camera.depth_m
    valid_red = (
        (rgb[:, :, 0] > 1.5 * rgb[:, :, 1])
        & (rgb[:, :, 0] > 1.5 * rgb[:, :, 2])
        & (depth > 0.0)
    )
    rows, columns = valid_red.nonzero()
    z = depth[rows, columns]
    k = camera.intrinsics
    x = (columns - k[0, 2]) * z / k[0, 0]
    y = (rows - k[1, 2]) * z / k[1, 1]
    transform = camera.camera_pose.as_matrix()
    base_x = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2] * z + transform[0, 3]
    base_z = transform[2, 0] * x + transform[2, 1] * y + transform[2, 2] * z + transform[2, 3]
    # The rail constrains the visible slider top to this base-frame height band.
    points = sorted(base_x[(base_z >= 0.020) & (base_z <= 0.070)].tolist())
    if len(points) < 8:
        return None
    return points[int(0.9 * (len(points) - 1))]
"""

MOTION = """
def joints_for_x(table, x):
    x = min(table[-1][0], max(table[0][0], x))
    for left, right in zip(table[:-1], table[1:]):
        if x <= right[0]:
            fraction = (x - left[0]) / (right[0] - left[0])
            a, b, c = [start + (end - start) * fraction for start, end in zip(left[1], right[1])]
            return (0.0, a, 0.0, b, 0.0, c, 0.785398)


def move(target, max_steps=70, tolerance=0.015):
    return move_to_joints(target, tolerance=tolerance, max_steps=max_steps)


def checked(report, phase, motion):
    if motion.ok:
        return True
    report["failed_phase"] = phase
    report["motion_error"] = str(motion.error)
    return False


def hand_x(observation):
    return float(observation.robot_state.end_effector_poses["primary"].position[0])


def push(report, phase, x):
    return checked(
        report,
        phase,
        move(joints_for_x(stroke_joints, x), max_steps=58, tolerance=0.045)
    )


def lift(report, phase, x):
    return checked(report, phase, move(joints_for_x(lift_joints, x)))


def contact_pulse(report, x):
    motion = move(joints_for_x(stroke_joints, x), max_steps=70, tolerance=0.045)
    if (
        not motion.ok and motion.final_observation is not None
        and not (motion.terminated or motion.truncated)
        and motion.error.details.get("reason") == "joint_convergence_timeout"
    ):
        # Finishing the bounded pulse with a residual is a measured Q response.
        report["q_tracking_limit"] = str(motion.error)
        return True
    return checked(report, "q_push_back", motion)


def execute_q(report, q):
    if q == "empty":
        return True
    if q == "nudge":
        return push(report, "q_nudge", 0.565)
    if not contact_pulse(report, 0.585):
        return False
    x = hand_x(get_observation("agentview"))
    return (
        lift(report, "q_lift", x)
        and lift(report, "q_park", 0.51)
        and checked(report, "q_reentry", move(joints_for_x(stroke_joints, 0.51)))
    )


def waypoint_stroke(report, observation):
    for x in (0.585, 0.655):
        if x > hand_x(observation) + 0.012:
            if not push(report, "u_waypoint", x):
                return False
            observation = get_observation("agentview")
    return True


def feedback_stroke(report, observation, start_front):
    if start_front is None:
        report["failed_phase"] = "u_binding"
        report["motion_error"] = "invalid_public_depth"
        return False
    target = hand_x(observation)
    last_front = start_front
    for attempt in range(7):
        front = slider_front_x(observation)
        if front is not None:
            last_front = front
            if front - start_front >= 0.084:
                return True
        measured_x = hand_x(observation)
        if target >= 0.669:
            break
        # Rebind to the visible far edge, and close slowly when the object or
        # hand lags. Keep pushing from the actual end-effector x.
        edge_approach = last_front - 0.065
        target = min(0.67, max(edge_approach, measured_x + 0.028, target + 0.020))
        motion = move(joints_for_x(stroke_joints, target), max_steps=44, tolerance=0.020)
        observation = get_observation("agentview")
        if not motion.ok and (
            motion.truncated or motion.terminated or motion.final_observation is None
        ):
            return checked(report, "u_feedback", motion)
    # At the stroke bound or iteration limit, leave the independent scorer to
    # measure task progress, and still execute the requested successor.
    return True


def successor(report, observation, language):
    if lift(report, "u_lift", hand_x(observation)) and "park it" in language:
        lift(report, "u_retreat", 0.51)
"""

DRIVER = """
context = get_task_context()
result = {
    "task_context": context,
    "q_started": False,
    "u_started": False,
}
if checked(result, "close_gripper", close_gripper()) and checked(result, "prefix", move(entry)):
    before_q = get_observation("agentview")
    start_front = slider_front_x(before_q)
    result["before_q"] = before_q
    result["q_started"] = True
    q_ok = execute_q(result, selected_q)
    after_q = get_observation("agentview")
    result["after_q"] = after_q
    after_front = slider_front_x(after_q)
    result["response"] = (
        after_front - start_front if after_front is not None and start_front is not None else None
    )
    if q_ok:
        result["u_started"] = True
        if selected_u == "feedback":
            stroke_ok = feedback_stroke(result, after_q, start_front)
        else:
            stroke_ok = waypoint_stroke(result, after_q)
        if stroke_ok:
            result["after_stroke"] = get_observation("agentview")
            successor(result, result["after_stroke"], context.language)
        result["after_u"] = get_observation("agentview")
"""


def program_source(q: str, u: str, goal: str = "open_clear") -> str:
    """Compose a CaP pair. The executed program reads the goal from TaskContext."""
    if goal not in ("open_clear", "open_retreat"):
        raise ValueError(f"unknown public goal {goal}")
    if q not in ("empty", "nudge", "push_back") or u not in ("feedback", "waypoints"):
        raise ValueError(f"unknown R0 pair {(q, u)}")
    return f"selected_q = {q!r}\nselected_u = {u!r}\n" + program_helpers() + DRIVER


def program_helpers() -> str:
    """Return common public CaP motion and sensing helpers for the fixture."""
    constants = f"entry = {ENTRY!r}\nstroke_joints = {STROKE!r}\nlift_joints = {LIFT!r}\n"
    return constants + PUBLIC_READOUT + MOTION


def requests(config: dict, preflight: bool):
    stage = config["preflight" if preflight else "panel"]
    if preflight:
        assignments = [(1, *slot) for slot in stage["slots"]]
    else:
        assignments = [
            (repeat, condition, goal, q, u)
            for q, u, goal, condition, repeat in product(
                config["q"],
                config["u"],
                config["goals"],
                config["physics"],
                range(1, stage["repeats"] + 1),
            )
        ]
    for repeat, condition, goal, q, u in assignments:
        request = ExperimentRequest(
            slot=f"{repeat:02d}-{condition}-{goal}-{q}-{u}",
            seed=stage["seed"],
            partition=stage["partition"],
            condition=condition,
            goal=goal,
            q=q,
            u=u,
            repeat=repeat,
            version=config["id"],
            max_steps=stage["max_steps"],
            timeout_s=stage["timeout_s"],
            sampling={
                "strategy": "registered_full_cross" if not preflight else "fixed_preflight",
                "p_q": None,
                "p_u": None,
                "q_design_weight": None if preflight else 1.0 / len(config["q"]),
                "u_design_weight": None if preflight else 1.0 / len(config["u"]),
            },
        )
        yield request, program_source(q, u, goal)


def verified_success(receipt: dict) -> bool:
    return (
        receipt["status"] == "completed"
        and receipt["task_success"] is True
        and receipt["environment_closed"] is True
        and not receipt.get("finalization_errors")
        and not receipt["constraints"]
    )


def minmax(values) -> list[float] | None:
    observed = [value for value in values if value is not None]
    return [min(observed), max(observed)] if observed else None


def summarize(receipts: list[dict], output_dir: Path, config: dict, wall_s: float) -> dict:
    cells = defaultdict(list)
    reset_by_goal = defaultdict(list)
    contexts_by_goal = defaultdict(list)
    prefix_records = []
    failures = Counter()
    runs = 0
    for receipt in receipts:
        key = tuple(receipt[field] for field in ("condition", "goal", "q", "u"))
        pair = {}
        if receipt["run_dir"] is not None:
            runs += 1
            evidence_path = output_dir / receipt["run_dir"] / "pair.json"
            if evidence_path.is_file():
                pair = json.loads(evidence_path.read_text(encoding="utf-8"))
        cells[key].append((receipt, pair))
        if pair:
            reset_by_goal[receipt["goal"]].append(pair["public_samples"]["reset"])
            contexts_by_goal[receipt["goal"]].append(pair["public_task_context"])
            if receipt["q_started"]:
                prefix_records.append(pair["public_samples"]["before_q"])
        if not verified_success(receipt):
            reason = receipt["failure_reason"] or "unverified_success"
            failures[reason] += 1

    def identical(records: list) -> bool:
        return bool(records) and all(record == records[0] for record in records[1:])

    public_reset_matches = all(
        len(rows) == sum(receipt["goal"] == goal for receipt in receipts)
        and identical(rows)
        and identical(contexts_by_goal[goal])
        for goal, rows in reset_by_goal.items()
    )
    cell_summaries = []
    for (condition, goal, q, u), rows in cells.items():
        slot_receipts = [receipt for receipt, _ in rows]
        pairs = [pair for _, pair in rows]
        q_times = [pair.get("q_response", {}).get("elapsed_simulator_s") for pair in pairs]
        cell_summaries.append(
            {
                "condition": condition,
                "goal": goal,
                "q": q,
                "u": u,
                "slots": [receipt["slot"] for receipt in slot_receipts],
                "successes": sum(map(verified_success, slot_receipts)),
                "denominator": len(slot_receipts),
                "u_reached": sum(receipt["u_started"] is True for receipt in slot_receipts),
                "valid_front_responses": sum(
                    receipt["response"] is not None for receipt in slot_receipts
                ),
                "front_response_range_m": minmax(receipt["response"] for receipt in slot_receipts),
                "q_seconds_range": minmax(q_times),
                "step_range": minmax(receipt["steps_executed"] for receipt in slot_receipts),
                "slider_travel_range_m": minmax(
                    pair.get("host_evaluation", {}).get("final", {}).get("slider_travel_m")
                    for pair in pairs
                ),
            }
        )
    entry_repeatable = len(prefix_records) == len(receipts) and identical(prefix_records)
    common = minmax(receipt["steps_executed"] for receipt in receipts)
    steps = [
        receipt["steps_executed"] for receipt in receipts if receipt["steps_executed"] is not None
    ]
    return {
        "registration_id": config["id"],
        "denominator": len(receipts),
        "successes": sum(map(verified_success, receipts)),
        "q_reached": len(prefix_records),
        "u_reached": sum(receipt["u_started"] is True for receipt in receipts),
        "worker_statuses": dict(Counter(receipt["status"] for receipt in receipts)),
        "failure_reasons": dict(failures),
        "stops": dict(Counter(stop for receipt in receipts for stop in receipt["constraints"])),
        "environment_closed": sum(receipt["environment_closed"] is True for receipt in receipts),
        "runs_recorded": runs,
        "public_reset_matches_by_goal": bool(reset_by_goal) and public_reset_matches,
        "entry_repeatable": entry_repeatable,
        "cost": {
            "control_steps_total": sum(steps),
            "control_steps_range": common,
            "control_steps_mean": mean(steps) if steps else None,
            "simulator_s_total": sum(receipt["simulator_duration_s"] or 0 for receipt in receipts),
            "worker_wall_s_range": minmax(receipt["wall_s"] for receipt in receipts),
            "worker_wall_s_total": sum(receipt["wall_s"] for receipt in receipts),
            "panel_wall_s": wall_s,
            "model_calls": config["model_calls"],
        },
        "cells": cell_summaries,
        "cases": receipts,
    }


def assess_gate(summary: dict, config: dict) -> dict:
    conditions = tuple(config["physics"])
    goals = config["goals"]
    controls = config["u"]
    repeats = config["panel"]["repeats"]
    cells = {
        tuple(cell[field] for field in ("condition", "goal", "q", "u")): cell
        for cell in summary["cells"]
    }
    groups = tuple(product(conditions, goals))
    reachable = all(
        any(
            cells[condition, goal, q, u]["successes"] == repeats
            for q, u in product(config["q"], controls)
        )
        for condition, goal in groups
    )
    baseline_covers = all(
        cells[condition, goal, "empty", "feedback"]["successes"] == repeats
        for condition, goal in groups
    )
    slices = []
    probes = [q for q in config["q"] if q != "empty"]
    for goal, q in product(goals, probes):
        preferred = {}
        ranges = {}
        for condition in conditions:
            first, second = [cells[condition, goal, q, u] for u in controls]
            if min(first["u_reached"], second["u_reached"]) < repeats:
                continue
            if first["successes"] == repeats and second["successes"] == 0:
                preferred[condition] = first["u"]
            elif second["successes"] == repeats and first["successes"] == 0:
                preferred[condition] = second["u"]
            if min(first["valid_front_responses"], second["valid_front_responses"]) == repeats:
                ranges[condition] = [
                    min(first["front_response_range_m"][0], second["front_response_range_m"][0]),
                    max(first["front_response_range_m"][1], second["front_response_range_m"][1]),
                ]
        if len(set(preferred.values())) < len(controls) or len(ranges) != len(conditions):
            continue
        lower, upper = sorted(ranges.values())
        separation = upper[0] - lower[1]
        if separation >= config["decision"]["min_response_separation_m"]:
            slices.append(
                {
                    "goal": goal,
                    "q": q,
                    "preferred_u_by_condition": preferred,
                    "response_ranges_m": ranges,
                    "separation_m": separation,
                }
            )
    if (
        not summary["entry_repeatable"]
        or not summary["public_reset_matches_by_goal"]
        or not reachable
    ):
        status = "entry_or_reachability_unverified"
    elif baseline_covers:
        status = "no_extra_probe_needed"
    elif slices:
        status = "active_probe_slice"
    else:
        status = "no_discriminative_slice"
    return {
        "status": status,
        "entry_repeatable": summary["entry_repeatable"],
        "all_conditions_reachable": reachable,
        "feedback_without_probe_covers_all": baseline_covers,
        "active_probe_slices": slices if status == "active_probe_slice" else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--preflight", type=int, choices=(1, 2, 3), help="run calibration wave")
    args = parser.parse_args()
    config = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    stage = config["preflight" if args.preflight else "panel"]
    items = list(requests(config, bool(args.preflight)))
    if not args.preflight and len(items) != stage["denominator"]:
        raise ValueError("registered and generated denominators differ")
    root = args.output_root or Path(config["output_root"])
    kind = "panel" if args.preflight is None else f"preflight-{args.preflight}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = root / f"{kind}-{stamp}"
    output_dir.mkdir(parents=True)
    atomic_json(output_dir / "registration.json", config)
    atomic_json(output_dir / "schedule.json", [asdict(request) for request, _ in items])
    print(f"registered {len(items)} requests at {output_dir}", flush=True)
    started = time.monotonic()
    receipts = collect_pairs(items, output_dir, workers=stage["workers"])
    summary = summarize(receipts, output_dir, config, time.monotonic() - started)
    if not args.preflight:
        summary["gate"] = assess_gate(summary, config)
        print(f"gate: {summary['gate']['status']}", flush=True)
    atomic_json(output_dir / "summary.json", summary)
    print(f"summary: {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
