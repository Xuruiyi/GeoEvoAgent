"""Audit the frozen public step paths against static target counts and parent timing."""

import argparse
import ast
import json
from pathlib import Path
from statistics import median

from cap_harness.artifacts import atomic_json
from geoevo import gate_egress_policy as policy
from geoevo.gate_egress_geometry import public
from geoevo.m3_supplement import read

PARENT = Path("outputs/gate-access-program/g/development-diagnostic/timing-1")
STEP_TOOLS = {"step", "move_to_joints", "move_to_pose", "open_gripper", "close_gripper",
              "set_gripper", "set_grippers", "go_home", "execute_trajectory"}


def action_sites(source):
    return sorted(
        (node.name, call.func.id)
        for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in STEP_TOOLS
    )


def parent_costs():
    results = []
    for receipt_path in sorted(PARENT.glob("*/receipt.json")):
        receipt = read(receipt_path)
        pair = read(PARENT / receipt["run_dir"] / "pair.json")
        phases = {row["phase"]: row for row in pair["public_policy_diagnostics"]["waypoints"]}
        results.append({
            "slot": receipt["slot"], "run_id": receipt["run_id"],
            "red_stage_steps": phases["inline_stage"]["steps"],
            "red_turn_steps": phases["inline_wrist_turn"]["steps"],
            "red_engage_steps": phases["inline_engage"]["steps"],
            "push_targets_steps": [item["steps"] for item in phases["inline_push"]["commands"]],
            "unload_targets_steps": [item["steps"] for item in phases["inline_unload"]["commands"]],
            "lift_reached_targets_steps": [
                item["steps"] for item in phases["inline_lift"]["commands"] if item["call_ok"]
            ],
        })
    return results


def timing(root):
    cfg = read(root / "pilot-registration.json")
    geometry = read(root / "geometry.json")
    sources = sorted({p for name in cfg["physical_allocation"] for p in (root / name).rglob("frozen-source/*.py")
                      if not p.name.startswith(("geoevo.", "cap_harness."))})
    programs = []
    expected = [("command_segment", "move_to_joints"), ("gripper_action", "close_gripper"),
                ("gripper_action", "open_gripper")]
    for path in sources:
        source = path.read_text()
        namespace = public(source)
        if action_sites(source) != expected:
            raise ValueError(f"Unbudgeted tool action in {path}")
        if (namespace.usable_steps, namespace.contact_cap, namespace.transit_cap,
                namespace.contact_tolerance, namespace.transit_tolerance) != (799, 13, 15, .007, .017):
            raise ValueError(f"Wrong step boundary in {path}")
        programs.append(str(path.relative_to(root)))
    if not programs:
        raise ValueError("Audit requires actual frozen programs")
    archive = parent_costs()
    representative = archive[0]
    off_prefix = representative["unload_targets_steps"]
    up_prefix = representative["lift_reached_targets_steps"]
    push_prefix = representative["push_targets_steps"]
    red_last = push_prefix[-1]
    settle = policy.SETTLE_STEPS
    nominal_total = policy.GRIPPER_STEPS + sum(policy.RED) + sum(policy.YELLOW) + settle
    used_before_settle = policy.REQUEST_STEPS - 1 - settle
    rows = []
    for row in geometry["rows"]:
        cursor = policy.GRIPPER_STEPS
        phases = []
        for color, name, limits in (("red", "handle", policy.RED), ("yellow", "release", policy.YELLOW)):
            for segment, cap in zip(row[name]["segments"], limits, strict=True):
                cursor += cap
                phase = segment["phase"]
                n = len(segment["command_points_base_m"])
                prefix = []
                short_cap = policy.CONTACT_CAP if phase == "push" else policy.TRANSIT_CAP
                if phase == "push":
                    prefix = (push_prefix + [round(median(push_prefix))] * n)[:n - 1]
                if phase == "unload":
                    prefix = (off_prefix + [round(median(off_prefix))] * n)[:n - 1]
                if phase == "lift":
                    prefix = (up_prefix + [round(median(up_prefix))] * n)[:n - 1]
                phases.append({
                    "phase": f"{color}_{phase}", "nominal": cap, "latest_end_step": min(cursor, used_before_settle),
                    "subtargets": n, "control_cap_per_subtarget": short_cap if prefix else cap,
                    "last_target_with_nominal_using_parent_prefix_proxy": max(0, min(cap - sum(prefix), short_cap))
                    if prefix else cap,
                    "saved_ticks_can_add_to_last_target_before_its_unchanged_short_cap": bool(prefix),
                    "minimum_steps_for_all_targets": n,
                })
        rows.append({k: row[k] for k in ("seed", "condition", "direction", "interpolation")} | {"phases": phases})
    recovery = policy.RECOVERY_JOINTS * 7 + policy.GRIPPER_STEPS * 3 + policy.RECOVERY_SETTLE_STEPS
    reset = sum(policy.RESET_RED)
    return {
        "passed": nominal_total == 800 and len(archive) == 2 and len(rows) == 16 and all(
            item["nominal"] >= item["subtargets"] for row in rows for item in row["phases"]
        ),
        "physical_launches": 0, "step_bearing_tool_calls": expected, "compiled_sources": programs,
        "request_horizon": 800, "terminal_tick_requires_reserve": 1, "usable": 799, "wall_s": 200, "control_hz": 20,
        "nominal_entry_total": nominal_total, "entry_motion_deadline_before_settle": used_before_settle,
        "entry_settle_calls": settle, "entry_settle_max_steps_per_call": 1,
        "entry_carry_basis": cfg["entry_time"]["carry_forward_basis"],
        "parent_native_timing": archive, "parent_positive_push_last_target_steps": red_last,
        "approach_estimate_steps": 178,
        "phase_bounds": rows,
        "full_request": {
            "common_close_and_first_red_ceiling": policy.GRIPPER_STEPS + sum(policy.RED),
            "red_reset_limits": dict(zip(policy.PHASES, policy.RESET_RED, strict=True)),
            "max_red_resets": 1, "red_reset_nominal": reset,
            "yellow_and_receive_nominal": sum(policy.YELLOW) + settle,
            "recovery_joint_targets": 7, "recovery_per_joint_ceiling": policy.RECOVERY_JOINTS,
            "recovery_gripper_actions": 3, "recovery_per_gripper": policy.GRIPPER_STEPS,
            "recovery_extra_wait": policy.RECOVERY_SETTLE_STEPS,
            "recovery_nominal": recovery, "route_without_reset_or_recovery_ceiling": nominal_total,
            "route_with_reset_ceiling_before_global_clipping": nominal_total + reset,
            "route_with_reset_and_recovery_ceiling_before_global_clipping": nominal_total + reset + recovery,
            "shared_governor_usable_steps": 799,
            "interpretation": "Each full-path action uses measured request remainder. "
                              "Recovery is reachable only after a public observation of release from the support. "
                              "Nominal budgets do not predict convergence or full request feasibility.",
        },
        "interpretation": "Static FK bounds count targets. Parent per-target steps are a timing proxy, "
                          "not a measurement of the 75-degree dynamic transition or yellow travel.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/gate-egress-program"))
    parser.add_argument("--report-file", type=Path, required=True)
    args = parser.parse_args()
    result = timing(args.root)
    atomic_json(args.report_file, result)
    print(json.dumps({key: result[key] for key in ("passed", "nominal_entry_total", "usable", "full_request")}, indent=2))


if __name__ == "__main__":
    main()
