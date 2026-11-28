"""Recompute contact tracking, unloaded opening, and public release evidence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from geoevo.m3_supplement import read
from geoevo.retainer_directional_policy import (
    CONTROL_PROFILES,
    EGRESS_CONTACT,
    LIFTED_CONTACT,
    MIN_OPEN_M,
    READOUT_MARGIN_M,
    STABLE_STEPS,
    TRACKED_EGRESS_CONTACT,
    TRACKED_EGRESS_OFFSET_X_M,
    TRACKED_EGRESS_RISE_M,
    TRACKED_EGRESS_STEPS,
    source_for,
)
from geoevo.retainer_policy import _MAIN
from geoevo.retainer_qualification import DEVELOPMENT, read_frozen
from geoevo.retainer_task import CLEAR_HAND_Z


def _inline(record):
    return record["$array_inline"]


def _pose(step):
    return _inline(step["robot_state"]["end_effector_poses"]["primary"]["position"])


def _joints(step):
    return _inline(step["robot_state"]["joint_positions"]["primary"])


def _target(step):
    return _inline(step["action"]["arms"]["primary"]["target"])


def _push(phase, steps, native, contact):
    last = round(phase["end_s"] * 20)
    first = last - phase["steps"] + 1
    path = steps[first - 1:last]
    command, actual = _target(path[-1]), _joints(path[-1])
    return {
        "phase": phase["phase"], "first_step": first, "last_step": last,
        "executed_steps": len(path), "reason": phase["reason"],
        "target_hand_m": phase["target_m"], "first_actual_hand_m": _pose(path[0]),
        "last_actual_hand_m": _pose(path[-1]),
        "target_joints_rad": command, "last_actual_joints_rad": actual,
        "end_joint_error_rad": math.dist(command, actual),
        "end_cartesian_error_m": math.dist(phase["target_m"], _pose(path[-1])),
        "first_tab_contact_step": next((i for i in range(first, last + 1) if contact[i][3]), None),
        "native_travel_at_end_m": native[last]["travel_m"],
        "native_travel_max_m": max(row["travel_m"] for row in native[first:last + 1]),
    }


def _release(diagnostics, native, *, push_end, window_start):
    last_contact = next((sample for sample in reversed(native[:window_start + 1])
                         if sample["carrier_contact"]), None)
    if push_end > window_start or last_contact is None or last_contact["step"] >= window_start:
        return None
    detached = native[last_contact["step"] + 1]
    return {
        "push_end_step": push_end, "last_contact_step": last_contact["step"],
        "detached_step": detached["step"], "detached_opening_m": detached["travel_m"],
        "minimum_unloaded_opening_m": min(sample["minimum_travel_m"]
                                          for sample in native[detached["step"]:window_start + 1]),
        "window_opening_loss_m": detached["travel_m"] - native[window_start]["travel_m"],
        "release_commands": [row for row in diagnostics["waypoints"]
                             if "_unload" in row["phase"] or "_clear" in row["phase"]],
    }


def _window(diagnostics, native):
    rows = []
    for item in diagnostics["directional_readouts"]:
        if not item["id"].startswith("opening_hold_"):
            continue
        step = item["sampled_step"]
        sample = native[step] if type(step) is int and 0 <= step < len(native) else None
        opening = sample["travel_m"] if sample else None
        rows.append({
            "id": item["id"], "sampled_step": step, "available_step": item["step"],
            "public_m": item["opening_m"], "native_m": opening,
            "native_carrier_contact": sample["carrier_contact"] if sample else None,
            "absolute_error_m": (None if opening is None or item["opening_m"] is None
                                 else abs(opening - item["opening_m"])),
        })
    start = next((row for row in rows if row["id"].endswith("_before_hold")), None)
    hold = diagnostics.get("opening_hold", {})
    end = next((row for row in reversed(rows) if row["available_step"] == hold.get("step")
                and ("observation" not in hold or row["id"] == hold["observation"])), None)
    if not start or not end or any(row["sampled_step"] != row["available_step"]
                                  or row["absolute_error_m"] is None for row in (start, end)):
        return rows, None
    begin_step, end_step = start["sampled_step"], end["sampled_step"]
    if end_step <= begin_step:
        return rows, None
    samples = native[begin_step:end_step + 1]
    return rows, {
        "begin_step": begin_step, "end_step": end_step, "available_step": end["available_step"],
        "public_m": min(start["public_m"], end["public_m"]),
        "native_m": min(start["native_m"], end["native_m"]),
        "frozen_window_absolute_error_m": abs(min(start["public_m"], end["public_m"])
                                               - min(start["native_m"], end["native_m"])),
        "maximum_sampled_frame_absolute_error_m": max(start["absolute_error_m"], end["absolute_error_m"]),
        "minimum_native_opening_m": min(row["minimum_travel_m"] for row in samples),
        "supports_payload_throughout": all(row["supported"] and not row["grasped"] for row in samples),
        "carrier_clear_throughout": all(not row["carrier_contact"] for row in samples),
    }


def _slot(row):
    pair = read(Path(row["pair"]))
    with Path(row["trace"]).open() as handle:
        steps = [json.loads(line) for line in handle]
    if [step["step_index"] for step in steps] != list(range(1, len(steps) + 1)):
        raise ValueError(f"Control trace is not contiguous: {row['run_id']}")
    final = pair["host_evaluation"]["final"]
    native = final["directional_samples"]
    contact = {item[0]: item for item in final["contact_samples"]}
    diagnostics = pair["public_policy_diagnostics"]
    hold = diagnostics.get("opening_hold", {})
    segments = [_push(phase, steps, native, contact) for phase in diagnostics["waypoints"]
                if "_push" in phase["phase"] and phase["steps"] > 0]
    readings, window = _window(diagnostics, native)
    return {
        "slot": row["slot"], "run_id": row["run_id"], "trace": row["trace"], "pair": row["pair"],
        "layout": row["assignment"]["seed"], "condition": row["condition"], "program": row["planned_u"],
        "control_profile": diagnostics.get("control_profile", "third-batch-continuous"),
        "scoring_version": row["native_score"]["scoring_version"],
        "push_segments": segments, "opening_hold": readings, "opening_window": window,
        "release": (_release(diagnostics, native, push_end=segments[-1]["last_step"],
                             window_start=window["begin_step"] if window else len(native) - 1)
                    if segments else None),
        "terminal_geometry": {"hand_world_z_m": final["hand_world_z_m"],
                              "opening_m": native[-1]["travel_m"],
                              "carrier_contact": native[-1]["carrier_contact"],
                              "payload_supported": native[-1]["supported"]},
        "public_guard_m": diagnostics.get("opening_guard_m", .004),
        "public_ready": hold.get("public_ready"), "native_held": row["native_score"]["predecessor_met"],
        "unloaded_step": final["unload_step"], "clear": final["hand_clear"],
        "peak_opening_m": final["carrier_peak_travel_m"], "success": row["success"],
        "failure_reason": row["failure_reason"], "violations": row["native_score"]["process_violations"],
    }


def _replay_public(rows, profile):
    import numpy as np

    helpers = {}
    exec(source_for("A", control_profile=profile).removesuffix(_MAIN), helpers)

    def bound(frames, phase, channel):
        prefix = phase + "_agentview_"
        camera = SimpleNamespace(
            rgb=frames[prefix + "rgb"], depth_m=frames[prefix + "depth_m"],
            intrinsics=frames[prefix + "intrinsics"],
            camera_pose=SimpleNamespace(as_matrix=lambda: frames[prefix + "pose"]),
        )
        return helpers["target_on"](SimpleNamespace(cameras={"agentview": camera}), channel)

    values = []
    for row in rows:
        pair_path = Path(row["pair"])
        pair = read(pair_path)
        native = pair["host_evaluation"]["final"]["directional_samples"]
        with np.load(pair_path.parent / pair["public_entry_frames"]) as frames:
            if "before_q_agentview_rgb" not in frames:
                continue
            entry = {"tab_origin": bound(frames, "before_q", 0), "cube_origin": bound(frames, "before_q", 1)}
            clock = {"after_u": native[-1]["step"]}
            if holds := row["opening_hold"]:
                clock.update(opening_window_begin=holds[0]["sampled_step"], opening_window_end=holds[-1]["sampled_step"])
            for phase, step in clock.items():
                if step is None or phase + "_agentview_rgb" not in frames:
                    continue
                tab, cube = (bound(frames, phase, channel) for channel in (0, 1))
                opening = helpers["opening_estimate"](entry, tab, cube)
                actual = native[step]["travel_m"]
                values.append({
                    "run_id": row["run_id"], "slot": row["slot"], "profile": profile,
                    "phase": phase, "sampled_step": step, "native_m": actual, "public_m": opening,
                    "absolute_error_m": None if opening is None else abs(actual - opening),
                    "opening_in_guarded_band": (
                        None if opening is None else
                        helpers["min_open"] + helpers["readout_margin"] <= opening
                        <= helpers["max_open"] - helpers["readout_margin"]
                    ),
                })
    return values


def _egress_replay(rows, profile):
    import numpy as np

    from geoevo.retainer_directional_fixture import _forward

    helpers = {}
    exec(source_for("A", control_profile=profile).removesuffix(_MAIN), helpers)
    results = []
    for row in rows:
        parent = LIFTED_CONTACT if profile == EGRESS_CONTACT else EGRESS_CONTACT
        if row["program"] != "A" or row["control_profile"] != parent or not row["push_segments"]:
            continue
        segment = row["push_segments"][-1]
        x, y, z = segment["target_hand_m"]
        if profile == EGRESS_CONTACT:
            target = x - .133, y, z + .169
            limit = 65
        else:
            target = x - .054 + TRACKED_EGRESS_OFFSET_X_M, y, z + .031 + TRACKED_EGRESS_RISE_M
            limit = TRACKED_EGRESS_STEPS
        current = np.array(segment["last_actual_joints_rad"])
        command = np.array(helpers["pose_joints"](*target))
        path = np.array([_forward(q) for q in np.linspace(current, command, 41)])
        native = read(Path(row["pair"]))["host_evaluation"]["final"]["directional_samples"]
        begin, end = segment["last_step"] + limit, segment["last_step"] + limit + STABLE_STEPS
        comparison = native[begin:end + 1]
        measured_window = {}
        tracking = {}
        if len(comparison) == STABLE_STEPS + 1:
            measured_window = {
                "old_trace_window_minimum_m": min(sample["minimum_travel_m"] for sample in comparison),
                "old_trace_window_unloaded_supported": all(
                    not sample["carrier_contact"] and sample["supported"] for sample in comparison
                ),
            }
        if profile == TRACKED_EGRESS_CONTACT and row["release"]:
            release = next(item for item in row["release"]["release_commands"]
                           if item["phase"] == "opening_A_unload_clear")
            with Path(row["trace"]).open() as handle:
                steps = [json.loads(line) for line in handle]
            joint_before, joint_last = (_joints(steps[index])[1] for index in (-21, -1))
            rate = abs(joint_last - joint_before) / 20.
            decay_rate = max(0., native[-21]["travel_m"] - native[-1]["travel_m"]) / 20.
            base_z = row["terminal_geometry"]["hand_world_z_m"] - release["hand_m"][2]
            extrapolated_opening = native[-1]["travel_m"] - (end - native[-1]["step"]) * decay_rate
            tracking = {
                "old_tracking_cartesian_error_m": math.dist(release["target_m"], release["hand_m"]),
                "old_terminal_q2_residual_rad": abs(_target(steps[-1])[1] - joint_last),
                "old_measured_q2_rate_rad_per_step": rate,
                "planned_q2_travel_at_measured_rate_steps": abs(command[1] - current[1]) / rate if rate else None,
                "planned_hand_world_z_m": base_z + target[2],
                "native_clearance_height_m": CLEAR_HAND_Z,
                "public_guard_m": MIN_OPEN_M + READOUT_MARGIN_M,
                "projected_native_opening_at_window_end_m": extrapolated_opening,
                "opening_decay_at_previous_end_m_per_step": decay_rate,
            }
        results.append({
            "slot": row["slot"], "run_id": row["run_id"], "nominal_target_m": target,
            "nominal_joint_interpolation_retreats_and_rises": bool(
                np.all(np.diff(path[:, 0]) < 0) and np.all(np.diff(path[:, 2]) > 0)
            ),
            "same_clock_window_steps": [begin, end],
            **measured_window, **tracking,
            "physical_evidence_for_new_egress": False,
        })
    return results


def diagnosis(archive, *, replay_profile=None):
    report = read_frozen(archive.resolve(), ["report", DEVELOPMENT])
    rows = [_slot(row) for row in report["rows"] if row.get("verified")]
    pairs = []
    by_slot = {row["slot"]: row for row in rows}
    for match in report["pairing"]["comparisons"]["A_vs_B"]["pairs"]:
        if match["state"] != "paired":
            continue
        a, b = (by_slot[match[role]["slot"]] for role in ("candidate", "control"))
        common = min(a["push_segments"][0]["last_step"], b["push_segments"][0]["last_step"])
        steps = []
        for row in (a, b):
            with Path(row["trace"]).open() as handle:
                steps.append(next(step for line in handle if (step := json.loads(line))["step_index"] == common))
        pairs.append({
            "layout": a["layout"], "condition": a["condition"], "run_ids": [a["run_id"], b["run_id"]],
            "first_different_command_step": match["actions"]["first_different_command_step"],
            "first_segment_overlap_end_step": common,
            "command_joint_delta_rad": math.dist(*map(_target, steps)),
            "actual_joint_delta_rad": math.dist(*map(_joints, steps)),
            "actual_hand_delta_m": math.dist(*map(_pose, steps)),
        })
    return {
        "registration_id": report["registration_id"], "registered": report["registered"],
        "states": report["states"], "rows": rows, "pairs": pairs,
        **({"readout_replay": _replay_public(rows, replay_profile)} if replay_profile else {}),
        **({"egress_replay": _egress_replay(rows, replay_profile)}
           if replay_profile in (EGRESS_CONTACT, TRACKED_EGRESS_CONTACT) else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--replay-profile", choices=CONTROL_PROFILES)
    args = parser.parse_args()
    print(json.dumps(diagnosis(args.archive, replay_profile=args.replay_profile), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
