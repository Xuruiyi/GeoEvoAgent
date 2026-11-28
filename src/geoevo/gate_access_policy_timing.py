"""Timing-only diagnostic for the original gate-access entry policy."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median

from cap_harness.artifacts import atomic_json
from geoevo import gate_access_policy as baseline
from geoevo.m3_supplement import read

POLICY_REVISION = "diversion-public-v3-wrist-timing-v1"
WRIST_STEPS = 250
FORWARD_STAGE_STEPS = 50
BACK_STAGE_STEPS = 68
RELEASE_STAGE_STEPS = 105
ENGAGE_STEPS = 72
TOLERANCE_RAD = .017
TAIL_STEPS = 20


def source_for(q, u, *, entry_check=True):
    if not entry_check:
        raise ValueError("The timing diagnostic is restricted to the entry procedure")
    source = baseline.source_for(q, u, entry_check=True)
    replacements = (
        (
            '    if handle_waypoint(report, phase + "_stage", targets["stage"], turned=turned) is None:',
            f'    stage_steps = {RELEASE_STAGE_STEPS} if name == "release" else ('
            f"{FORWARD_STAGE_STEPS} if direction == 1 else {BACK_STAGE_STEPS})\n"
            '    if handle_waypoint(report, phase + "_stage", targets["stage"], '
            "turned=turned, max_steps=stage_steps) is None:",
        ),
        (
            'targets["stage"], max_steps=80',
            f'targets["stage"], max_steps={WRIST_STEPS}',
        ),
        (
            'handle_waypoint(report, phase + "_engage", targets["engage"])',
            f'handle_waypoint(report, phase + "_engage", targets["engage"], max_steps={ENGAGE_STEPS})',
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("The G1 source no longer exposes the frozen timing anchor")
        source = source.replace(old, new)
    return source


def timing_evidence(panel: Path):
    import json

    frozen = panel / "frozen-source" / "geoevo.gate_access_policy.py"
    if frozen.read_bytes() != Path(baseline.__file__).read_bytes():
        raise ValueError("The diagnostic source must derive from the same motion program as G1")
    rows = []
    for receipt_path in sorted(panel.glob("*/receipt.json")):
        receipt = read(receipt_path)
        run = panel / receipt["run_dir"]
        pair = read(run / "pair.json")
        waypoint = pair["public_policy_diagnostics"]["waypoints"][-1]
        step = round(20 * waypoint["end_s"])
        traces = (run / "episode/steps.jsonl").read_text().splitlines()
        states = [json.loads(line)["robot_state"] for line in traces[step - TAIL_STEPS:step]]
        measured = [state["joint_positions"]["primary"]["$array_inline"] for state in states]
        end = measured[-1]
        target = waypoint["target_joints_rad"]
        index = max(range(len(end)), key=lambda i: abs(target[i] - end[i]))
        remaining = target[index] - end[index]
        direction = math.copysign(1, remaining)
        increments = [direction * (current[index] - previous[index])
                      for previous, current in zip(measured[:-1], measured[1:], strict=True)]
        optimistic = math.ceil(max(0., abs(remaining) - TOLERANCE_RAD) / median(increments))
        host = pair["host_evaluation"]["final"]
        rows.append({
            "slot": receipt_path.parent.name, "run_id": receipt["run_id"], "phase": waypoint["phase"],
            "phase_steps": waypoint["steps"], "joint": index + 1, "target_rad": target[index],
            "realized_rad": end[index], "remaining_rad": remaining,
            "terminal_velocity_rad_s": states[-1]["joint_velocities"]["primary"]["$array_inline"][index],
            "tail_progress_median_rad_per_step": median(increments),
            "tail_min_progress_rad_per_step": min(increments),
            "linear_extrapolation_additional_steps": optimistic,
            "linear_extrapolation_total_steps": waypoint["steps"] + optimistic,
            "native_contact_samples": len(host["contact_samples"]),
        })
    if len(rows) != 8:
        raise ValueError("Timing evidence requires the eight original G1 receipt slots")
    return {
        "policy_revision": POLICY_REVISION, "physical_worker_version": baseline.VERSION,
        "decision_question": (
            "Does tracking with the original joint tolerance reach the planned first red fingerpad contact "
            "when the approaching wrist and stage are allowed enough control ticks?"
        ),
        "parent": str(panel),
        "physical_launches": 0,
        "estimation": (
            "Use the median first difference over the final 20 recorded control states. "
            "The linear projection omits slowdown near the goal and is a timing estimate."
        ),
        "tolerance_rad": TOLERANCE_RAD,
        "hard_limits": {"control_steps": 800, "wall_s": 200},
        "motion_caps": {
            "red_stage_forward": FORWARD_STAGE_STEPS, "red_stage_back": BACK_STAGE_STEPS,
            "wrist_turn": WRIST_STEPS, "engage": ENGAGE_STEPS, "release_stage": RELEASE_STAGE_STEPS,
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-panel", type=Path, required=True)
    parser.add_argument("--report-file", type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.report_file, timing_evidence(args.g1_panel))


if __name__ == "__main__":
    main()
