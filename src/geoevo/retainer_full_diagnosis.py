"""Reconstruct registered native directional retainer trajectories for the host."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image

from geoevo import native_successor, retainer_qualification
from geoevo.m3_supplement import read
from geoevo.retainer_worker_timing import trace_timing

PUBLIC_OPEN_M = .064
PUBLIC_MAX_M = .101
NATIVE_OPEN_M = .060
TARGET = retainer_qualification.TARGET
PANELS = (
    ("d1-reference-65501", native_successor.REFERENCE),
    ("d1-reference-65502", native_successor.REFERENCE),
    ("retainer-promotion", native_successor.PROMOTION),
)


def _commands(run, diagnostics):
    """Join policy waypoint names to executed joint calls by their tick interval."""
    actions = []
    for path in sorted((run / "trace/calls").glob("*-move-to-joints")):
        output = read(path / "output.json")
        after = output["final_observation"]
        if after is not None and output["steps_executed"] > 0:
            end = round(after["timestamp_s"] * 20)
            actions.append({
                "first_step": end - output["steps_executed"] + 1, "last_step": end,
                "call": str(path.relative_to(run)), "command": read(path / "input.json"),
                "joint_error_rad": output["final_errors"].get("primary"),
            })
    commands = []
    for item in diagnostics["waypoints"]:
        if item["end_s"] is None or item["steps"] <= 0:
            continue
        end = round(item["end_s"] * 20)
        first = end - item["steps"] + 1
        moves = [call for call in actions if first <= call["first_step"] <= call["last_step"] <= end]
        steps = [step for call in moves for step in range(call["first_step"], call["last_step"] + 1)]
        if steps != list(range(first, end + 1)):
            raise ValueError(f"Waypoint is not bound to its executed joint calls: {run}/{item['phase']}")
        last = moves[-1]
        hand, target = item["hand_m"], item["target_m"]
        commands.append({
            "phase": item["phase"], "first_step": first, "last_step": end,
            "call": last["call"], "command": last["command"], "segments": moves,
            "target_m": target, "hand_m": hand, "hand_error_m": dist(hand, target) if hand is not None else None,
            "hand_error_xy_m": dist(hand[:2], target[:2]) if hand is not None else None,
            "hand_error_z_m": abs(hand[2] - target[2]) if hand is not None else None,
            "joint_error_rad": last["joint_error_rad"],
            **({key: item[key] for key in ("wrist_error_rad", "wrist_tolerance_rad")}
               if "wrist_error_rad" in item else {}),
            **({"position_tolerance_m": item["position_tolerance_m"]} if "position_tolerance_m" in item else {}),
            "reason": item["reason"],
        })
    return commands


def _gripper_events(run, pair):
    events = pair["public_gripper_events"].copy()
    for path in sorted((run / "trace/calls").glob("*-set-grippers")):
        output = read(path / "output.json")
        after = output["final_observation"]
        if after is None:
            continue
        end = round(after["timestamp_s"] * 20)
        events.append({"name": "set_grippers", "begin_step": end - output["steps_executed"], "end_step": end,
                       "ok": output["ok"], "call": str(path.relative_to(run)), "command": read(path / "input.json")})
    return sorted(events, key=lambda item: item["begin_step"])


def _color_counts(run, pair):
    """Count the same valid-depth red and green pixels as the archived controller."""
    path = pair.get("public_entry_frames")
    if path is None:
        return {}
    counts = {}
    with np.load(run / path) as archive:
        for stage in ("before_q", "opening_window_end", "after_u"):
            prefix = stage + "_agentview_"
            if prefix + "rgb" not in archive:
                continue
            rgb, depth = archive[prefix + "rgb"], archive[prefix + "depth_m"]
            counts[stage] = {
                color: int(((depth > 0) & (rgb[:, :, channel] > 1.65 * rgb[:, :, (channel + 1) % 3])
                            & (rgb[:, :, channel] > 1.65 * rgb[:, :, (channel + 2) % 3])).sum())
                for channel, color in enumerate(("red", "green"))
            }
    return counts


def _frame_keys(run, pair, prefix):
    path = pair.get("public_entry_frames")
    if path is None:
        return []
    with np.load(run / path) as archive:
        return sorted(key for key in archive.files if key.startswith(prefix))


def _sample(samples, step):
    if step is None or not 0 <= step < len(samples):
        return None
    row = samples[step]
    return {key: row[key] for key in ("step", "travel_m", "minimum_travel_m", "grasped", "carrier_contact")}


def _action_at(operations, step):
    return next((row for row in operations if row["first_step"] <= step <= row["last_step"]), None)


def _crossing(samples, after, threshold, operations):
    if after is None:
        return None
    step = next((row["step"] for row in samples[after + 1:] if row["minimum_travel_m"] < threshold), None)
    if step is None:
        return None
    action = _action_at(operations, step)
    return {**_sample(samples, step), "active_command": action["phase"] if action else None}


def _opening_reads(reads, samples):
    measured = []
    for reading in reads:
        step, available = reading["sampled_step"], reading["step"]
        native = _sample(samples, step)
        value = reading["opening_m"]
        error = None if value is None or native is None else abs(value - native["travel_m"])
        reason = reading.get("invalid_reason")
        if step is not None and (step != available or native is None):
            reason = "stale_or_unindexed"
        elif value is None and reason is None:
            reason = "unavailable_or_geometry_rejected"
        measured.append({**reading, "selected_camera": reading.get("opening_camera", "agentview"),
                         "absolute_error_m": error, "invalid_reason": reason,
                         "is_reobservation": any(word in reading["id"] for word in ("rejected", "refresh", "reopen"))})
    return measured


def _payload_centres(final, steps):
    contact = {row[0]: row for row in final["contact_samples"]}
    columns = final["contact_sample_columns"]
    fields = [columns.index(axis) for axis in ("cube_x_m", "cube_y_m", "cube_z_m")]
    return [[contact[step][field] for field in fields] for step in steps]


def _pregrasp_binding(run, pair, reads, handoff, final, samples):
    current = next((row for row in reads if row["id"] == "pickup_pregrasp_remeasure"), None)
    if current is None or handoff is None:
        return None
    begin, end = handoff["step"], current["step"]
    before, after = _payload_centres(final, (begin, end))
    a, b = handoff["payload_m"], current["payload_m"]
    evidence = {
        "handoff": handoff, "pregrasp_remeasure": current,
        "public_payload_change_base_m": [end - start for start, end in zip(a, b, strict=True)] if a and b else None,
        "native_payload_change_world_m": [end - start for start, end in zip(before, after, strict=True)],
        "native_opening_at_remeasure_m": samples[end]["travel_m"],
        "native_payload_supported_through_remeasure": all(row["supported"] for row in samples[begin:end + 1]),
        "native_payload_contact_steps": [row["step"] for row in samples[begin:end + 1] if row["payload_contact"]],
    }
    candidates = current.get("camera_candidates")
    if candidates is not None:
        chosen = candidates.get(current["opening_camera"], {})
        evidence.update({
            "selected_same_view_payload_change_base_m": chosen.get("delta_from_handoff_m"),
            "rgbd_archive": pair.get("public_entry_frames"),
            "rgbd_frame_keys": _frame_keys(run, pair, "pickup_"),
        })
    return evidence


def _payload_transport(diagnostics, commands, samples, final, handoff_read):
    reads = {row["id"]: row for row in diagnostics.get("payload_readouts", ())}
    if not reads:
        return None
    first = reads.get("lifted_payload")
    after = reads.get("transported_payload")
    move = next((row for row in commands if row["phase"] == "payload_tracking_move"), None)
    output = {"readouts": list(reads.values()), "recorded_confirmation": diagnostics.get("payload_transport_confirmed"),
              "public_following": None, "native_bilateral_at_both_reads": None}
    if not (first and after and move and handoff_read and handoff_read["payload_m"]
            and first["payload_m"] is not None and after["payload_m"] is not None):
        return output
    start_top = handoff_read["payload_m"][2]
    offsets = [tuple(cube - hand for cube, hand in zip(row["payload_m"], row["hand_m"], strict=True))
               for row in (first, after)]
    delta_y = after["payload_m"][1] - first["payload_m"][1]
    direction = 1 if move["target_m"][1] > first["hand_m"][1] else -1
    residual = dist(*offsets)
    native = [samples[row["step"]] for row in (first, after)]
    cubes = _payload_centres(final, [row["step"] for row in native])
    public_follow = (direction * delta_y >= .012 and residual <= .018
                     and all(row["sampled_step"] == row["step"] and row["payload_m"][2] >= start_top + .040
                             and dist(row["payload_m"], row["hand_m"]) <= .055 for row in (first, after)))
    return {
        **output, "public_following": public_follow, "public_payload_motion_along_track_m": direction * delta_y,
        "public_hand_payload_offset_change_m": residual, "native_bilateral_at_both_reads": all(row["grasped"] for row in native),
        "native_payload_motion_along_track_m": direction * (cubes[1][1] - cubes[0][1]),
        "native_hand_payload_offset_change_m": dist(*(row["hand_from_payload_m"] for row in native)),
    }


def _successor_physics(commands, samples):
    phases = []
    for command in commands:
        if not command["phase"].startswith(("pickup_", "payload_tracking_", "place_")):
            continue
        start, end = command["first_step"], command["last_step"]
        rows = samples[start:end + 1]
        first_contact = next((row for row in rows if row["payload_contact"]), None)
        phases.append({
            "phase": command["phase"], "first_step": start, "last_step": end,
            "payload_supported_before": samples[start - 1]["supported"],
            "payload_supported_after": samples[end]["supported"],
            "hand_from_payload_before_m": samples[start - 1]["hand_from_payload_m"],
            "hand_from_payload_after_m": samples[end]["hand_from_payload_m"],
            "hand_from_payload_at_first_contact_m": first_contact["hand_from_payload_m"] if first_contact else None,
            "opening_before_m": samples[start - 1]["travel_m"],
            "minimum_opening_m": min(row["minimum_travel_m"] for row in rows),
            "opening_after_m": samples[end]["travel_m"],
            "carrier_contact_steps": [row["step"] for row in rows if row["carrier_contact"]],
            "payload_contact_steps": [row["step"] for row in rows if row["payload_contact"]],
            "bilateral_grasp_steps": [row["step"] for row in rows if row["grasped"]],
        })
    return phases


def _failure_stage(row, score, handoff_read, commands, samples):
    if row["success"]:
        return "complete"
    if score["process_violations"]:
        return "native_process_violation"
    if row.get("termination") == "wall_timeout":
        return "worker_wall_limit"
    if row["steps"] >= row["assignment"]["max_steps"]:
        return "control_step_limit"
    phase = row["failed_phase"]
    if row["failure_reason"] == "red_tab_unobserved_after_unload":
        return "public_unload_tab_unavailable"
    if row["failure_reason"] in ("unload_opening_unobserved", "unload_public_geometry_conflict"):
        return row["failure_reason"]
    related = next((item for item in commands if item["phase"] == phase), None)
    if not score["opening_continued"] and (phase == "pickup_handoff" or
            (related and related["minimum_opening_m"] < NATIVE_OPEN_M)):
        return "native_opening_unavailable"
    if phase == "pickup_handoff" and score["native_ready"]:
        if handoff_read is None or handoff_read["opening_m"] is None:
            return "public_handoff_read_unavailable"
        if handoff_read["opening_m"] < PUBLIC_OPEN_M:
            return "public_handoff_opening_below_guard"
        return "public_handoff_gate_unready"
    if phase == "pickup_pregrasp_remeasure":
        return "public_pregrasp_payload_unavailable"
    if phase in ("pickup_pregrasp", "pickup_descend_upper", "pickup_descend") and related:
        if related["payload_contact_steps"] or related["carrier_contact_steps"]:
            return "contact_during_unreached_grasp_pose"
        return "grasp_pose_unreached_without_native_contact"
    if score["entry_step"] is not None and score["lift_step"] is None:
        return "grasp_without_lift" if any(row["grasped"] for row in samples) else "no_bilateral_grasp"
    if score["lift_step"] is not None and score["place_step"] is None:
        return "lift_without_stable_place"
    if score["place_step"] is not None and not score["final_clear"]:
        return "placed_without_final_clearance"
    return score["failure_reason"]


def _unload_visibility(run, row, commands, samples):
    if row["failure_reason"] != "red_tab_unobserved_after_unload":
        return None
    egress = next((item for item in reversed(commands) if item["phase"].endswith("_unload_clear")), None)
    if egress is None:
        return None
    files = []
    for path in sorted((run / "media/keyframes").glob("*/metadata.json")):
        frame = read(path)
        step = frame["step_index"]
        camera = frame["cameras"].get("agentview")
        if not egress["first_step"] <= step <= egress["last_step"] or camera is None:
            continue
        image_path = path.parent / camera["rgb"]
        with Image.open(image_path) as image:
            rgb = np.asarray(image, dtype=float)
        red_dominant = (rgb[:, :, 0] > 1.65 * rgb[:, :, 1]) & (rgb[:, :, 0] > 1.65 * rgb[:, :, 2])
        files.append({"step": step, "agentview_rgb": str(image_path.relative_to(run)),
                      "red_dominant_pixels_rgb_only": int(red_dominant.sum()),
                      "captured_cameras": list(frame["cameras"])})
    frames = {item["step"]: item for item in files}
    after = read(run / egress["call"] / "output.json")["final_observation"]
    last = samples[egress["last_step"]]
    return {"egress_phase": egress["phase"], "step": last["step"], "native_opening_m": last["travel_m"],
            "native_payload_supported": last["supported"], "native_carrier_contact": last["carrier_contact"],
            "observed_cameras": list(after["cameras"]),
            "measured_wrist_rad": after["robot_state"]["joint_positions"]["primary"]["$array_inline"][6],
            "egress_keyframes": list(frames.values())}


def _unload_attribution(reading, observation, native, consumed):
    """Describe the recorded candidates, physical snapshot and policy choice at one boundary."""
    observation = observation or {}
    robot = observation.get("robot_state", {})
    base = robot.get("base_frame")
    stamp = reading.get("timestamp_s")
    same_tick = (
        stamp is not None and round(stamp * 20) == reading["step"]
        and all(value is not None and abs(stamp - value) <= 1e-6
                for value in (observation.get("timestamp_s"), robot.get("timestamp_s")))
    )
    views = {}
    for name, candidate in reading.get("camera_candidates", {}).items():
        camera = observation.get("cameras", {}).get(name, {})
        frame_verified = (
            same_tick
            and base == "robot0_base" == camera.get("camera_pose", {}).get("frame")
            and robot.get("end_effector_poses", {}).get("primary", {}).get("frame") == base
            and camera.get("frame") == f"camera/{name}"
            and all(value is not None and abs(stamp - value) <= 1e-6
                    for value in (camera.get("timestamp_s"), candidate.get("timestamp_s")))
        )
        opening = candidate.get("opening_m")
        geometry_passed = (
            candidate.get("invalid_reason") is None and opening is not None
            and candidate.get("payload_m") is not None and candidate.get("tab_m") is not None
        )
        within_guard = geometry_passed and PUBLIC_OPEN_M <= opening <= PUBLIC_MAX_M
        views[name] = {
            "invalid_reason": candidate.get("invalid_reason"), "frame_verified": frame_verified,
            "geometry_passed": geometry_passed, "within_public_guard": within_guard,
            "opening_m": opening,
            "signed_error_m": opening - native["travel_m"] if frame_verified and geometry_passed else None,
        }
    available = [name for name, view in views.items() if view["frame_verified"] and view["within_public_guard"]]
    selected = reading.get("opening_camera")
    return {
        "public_readout": {"views": views, "same_tick_in_guard": available},
        "native_snapshot": {
            "opening_above_minimum": min(native["travel_m"], native["minimum_travel_m"]) >= NATIVE_OPEN_M,
            "payload_supported": native["supported"], "payload_grasped": native["grasped"],
            "carrier_contact": native["carrier_contact"], "payload_contact": native["payload_contact"],
        },
        "policy_selection": {
            "selected_camera": selected, "rejection": reading.get("invalid_reason"),
            "consumed": reading.get("frame_id") is not None and consumed == reading["frame_id"],
            "same_tick_alternatives": [name for name in available if name != selected],
        },
    }


def _unload_boundaries(run, pair, measurements, commands, samples):
    observations = [row for row in measurements if row["id"].startswith("opening_unload_")]
    if not observations:
        return []
    rgbd = pair.get("public_entry_frames")
    frame_keys = _frame_keys(run, pair, "opening_unload_")
    trace = {}
    for path in sorted((run / "trace/calls").glob("*-get-observation/output.json")):
        obs = read(path)
        if "timestamp_s" in obs:
            trace.setdefault(round(obs["timestamp_s"] * 20), []).append((path, obs))
    times = {}
    with (run / "trace/events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "span_end" and event["name"] == "move_to_joints":
                times[event["span_id"].removeprefix("span-")] = event["duration_s"]

    result = []
    decisions = (pair.get("public_policy_diagnostics") or {}).get("unload_boundaries", ())
    for reading in observations:
        step = reading["step"]
        candidates = reading.get("camera_candidates", {})
        matches = [(path, obs) for path, obs in trace.get(step, ()) if all(
            (name in obs["cameras"] or view.get("invalid_reason") == "camera_missing")
            and ("timestamp_s" not in view or view["timestamp_s"] == obs["cameras"].get(name, {}).get("timestamp_s"))
            for name, view in candidates.items()
        )]
        path, observation = matches[0] if matches else (None, None)
        frame_id = reading.get("frame_id")
        first = reading["id"].startswith("opening_unload_first")
        if first:
            decision = next((item for item in decisions if item["first"]["frame_id"] == frame_id), {})
            result.append({"candidate": decision.get("candidate"), "retest": None, "clear": None,
                           "consumed_readout": decision.get("consumed_readout")})
        boundary = result[-1]
        frame = {
            "public": reading, "host": samples[step],
            "observation_trace": str(path.relative_to(run)) if path else None,
            "robot_wrist_rad": (observation["robot_state"]["joint_positions"]["primary"]["$array_inline"][6]
                                if observation else None),
            "captured_cameras": observation["cameras"] if observation else None,
            "rgbd_archive": rgbd,
            "rgbd_frame_keys": [key for key in frame_keys if frame_id and key.startswith(frame_id + "_")],
            "attribution": _unload_attribution(reading, observation, samples[step], boundary["consumed_readout"]),
        }
        if first:
            boundary["first"] = frame
            continue
        if reading["id"].startswith("opening_unload_clear"):
            boundary["clear"] = frame
            continue
        start = boundary["first"]["public"]["step"]
        moves = [item for item in commands if "unload_retest" in item["phase"] and
                 start < item["first_step"] <= item["last_step"] <= step]
        wall = [times.get(segment["call"].split("/")[-1].split("-")[1])
                for item in moves for segment in item["segments"]]
        first_m, second_m = boundary["first"]["public"]["opening_m"], reading["opening_m"]
        boundary.update({
            "retest": frame, "retreat_commands": moves, "retest_elapsed_steps": step - start,
            "retest_elapsed_simulator_s": (step - start) / 20,
            "retreat_tool_wall_s": round(sum(wall), 6) if wall and all(value is not None for value in wall) else None,
            "native_opening_change_m": samples[step]["travel_m"] - samples[start]["travel_m"],
            "public_opening_change_m": second_m - first_m if first_m is not None and second_m is not None else None,
        })
    return result


def _pickup_closures(gripper, ingress_step):
    if ingress_step is None:
        return []
    return [item for item in gripper if item["begin_step"] >= ingress_step and (
        item["name"] == "close_gripper" or (item["name"] == "set_grippers"
        and item["command"]["args"][0].get("primary") == 0.0)
    )]


def _limit_failure(row, timing):
    wall = row.get("termination") == "wall_timeout"
    steps = row.get("steps")
    if not wall and (steps is None or steps < row["assignment"]["max_steps"]):
        return None
    return {
        "category": "worker_wall_limit" if wall else "control_step_limit",
        "step": steps, "action": timing.get("incomplete_call") if timing else None,
        "recorded_gripper_intervals": timing.get("open_gripper_intervals") if timing else None,
    }


def _first_failure(row, report, samples, operations):
    """Name the first evidenced blocker, without assigning failure to an unissued action."""
    if row["success"]:
        return None
    score = row["native_score"]
    phase, reason = row["failed_phase"], row["failure_reason"]
    public = report["public"]
    commands = public["commands"]
    command = next((item for item in reversed(commands) if item["phase"] == phase), None)
    stage = report["terminal"]["failure_stage"]
    limit = _limit_failure(row, report["timing"])
    if score["process_violations"] or (limit is not None and command is None):
        return limit if not score["process_violations"] else {"category": stage, "phase": phase, "reason": reason}

    if reason == "red_tab_unobserved_after_unload" or (reason and reason.startswith("unload_")):
        boundary = next(iter(reversed(public["unload_boundaries"])), None)
        legacy = public["unload_visibility"]
        category = {
            "unload_public_geometry_conflict": "public_unload_geometry_conflict",
            "unload_public_opening_out_of_range": "public_opening_outside_guard",
            "unload_clearance_unverified": "unload_clearance_unverified",
        }.get(reason, "unload_read_unavailable")
        observed = None
        if boundary:
            observed = ((boundary["clear"] or boundary["retest"] or boundary["first"])
                        if category != "unload_read_unavailable" else boundary["first"])
        step = observed["public"]["step"] if observed else legacy["step"] if legacy else row["steps"]
        action = {"phase": phase, "kind": "public_readout",
                  "observation_trace": observed["observation_trace"] if observed else None}
        return {"category": category, "phase": phase, "step": step, "reason": reason,
                "action": action,
                "public_readout": observed["public"] if observed else None,
                "public": boundary or legacy, "native": samples[step]}

    handoff = public["handoff"]
    reads = public["opening_measurements"]
    readout = next((item for item in reversed(reads) if item["id"] == phase), None)
    if phase == "pickup_handoff":
        readout = next((item for item in reversed(public["reads"]) if item["step"] == handoff.get("ready_step")
                        and not item["id"].endswith("_rejected")), readout)
    elif phase == "opening_hold":
        readout = next((item for item in reversed(reads) if item["id"] in ("opening_hold_A", "opening_hold_B")), None)
    elif phase == "pickup_pregrasp" or (phase and phase.startswith("pickup_descend")):
        readout = next((item for item in reversed(reads) if item["id"] == "pickup_pregrasp_remeasure"), None)
    step = command["last_step"] if command else readout["step"] if readout else row["steps"]
    physics = next((item for item in report["host"]["successor_command_physics"]
                    if command is not None and item["first_step"] == command["first_step"]), None)
    contacts = sorted(set(physics["payload_contact_steps"] + physics["carrier_contact_steps"])) if physics else []
    first_contact = contacts[0] if contacts else None
    # Score timing defines continuous opening. Stop at the first failed action or lift,
    # so a subsequent cleanup retreat cannot masquerade as the cause of an earlier failure.
    opening = score["held_open_step"] if score["predecessor_met"] else score["unloaded_step"]
    lost = None
    if opening is not None and samples[opening]["travel_m"] >= NATIVE_OPEN_M:
        through = min(step, score["lift_step"] if score["lift_step"] is not None else step)
        lost = _crossing(samples[:through + 1], opening, NATIVE_OPEN_M, operations)
    closures = report["host"]["pickup_closures"]
    category = stage
    if lost is not None and (first_contact is None or lost["step"] <= first_contact):
        category, step = "native_opening_lost", lost["step"]
        command = _action_at(operations, step)
    elif phase and phase.startswith("pickup_descend") and first_contact is not None:
        category, step = "descent_contact", first_contact
    elif command is not None and command.get("wrist_error_rad") is not None and (
        command["wrist_error_rad"] > command["wrist_tolerance_rad"]
    ):
        category = "wrist_pose_unreached"
    elif phase in ("pickup_handoff", "opening_hold") and readout and readout["opening_m"] is not None and (
        not PUBLIC_OPEN_M <= readout["opening_m"] <= PUBLIC_MAX_M
    ):
        category = "public_opening_outside_guard"
    elif phase in ("pickup_close", "pickup_lift", "pickup_regrasp_close", "pickup_regrasp_lift") and closures and (
        report["host"]["bilateral_grasp"] is None
    ):
        category = "bilateral_grasp_missing"
        command = closures[0]
        step = command["last_step"]
    elif limit is not None:
        return {**limit, "action": command}
    if command is None and readout and readout["step"] <= step:
        command = {"phase": phase, "kind": "public_readout", "readout_id": readout["id"]}
    return {
        "category": category, "phase": phase, "reason": reason, "step": step,
        "action": command, "public_readout": readout if readout and readout["step"] <= step else None,
        "native": samples[step], "native_command_physics": physics,
        "pickup_grasp_attempted": bool(closures), "any_bilateral_grasp": report["host"]["bilateral_grasp"] is not None,
    }


def _diagnose(row, partition):
    assignment = row["assignment"]
    run = Path(row["run"])
    pair = read(run / "pair.json")
    if not row["verified"] or row["run_id"] != pair["run_id"] or row["evidence_class"] != "native":
        raise ValueError(f"Missing independently verified original native identity: {assignment['slot']}")
    diagnostics = pair["public_policy_diagnostics"]
    final = pair["host_evaluation"]["final"]
    score = row["native_score"]
    samples = final["directional_samples"]
    if samples[-1]["step"] != row["steps"] or score["steps"] != row["steps"]:
        raise ValueError(f"Native time and receipt differ: {row['run_id']}")
    reads = diagnostics["directional_readouts"]
    handoff = diagnostics.get("directional_handoff") or {}
    public_handoff = [item for item in reads if item["id"].startswith("pickup_handoff")]
    handoff_read = next((item for item in reversed(public_handoff)
                         if item["step"] == handoff.get("ready_step") and not item["id"].endswith("_rejected")), None)
    initial_hold = next((item["step"] for item in reads if item["id"] in ("opening_hold_A", "opening_hold_B")), None)
    commands = _commands(run, diagnostics)
    successor_physics = _successor_physics(commands, samples)
    gripper = _gripper_events(run, pair)
    operations = [*commands, *({"phase": item["name"], "first_step": item["begin_step"] + 1,
                                "last_step": item["end_step"]} for item in gripper)]
    first_below_guard = _crossing(samples, initial_hold, PUBLIC_OPEN_M, operations)
    first_below_min = _crossing(samples, initial_hold, NATIVE_OPEN_M, operations)
    first_grasp = next((item["step"] for item in samples if item["grasped"]), None)
    ingress_start = handoff.get("ingress_start_step")
    pickup_closures = [{**item, "phase": item["name"], "first_step": item["begin_step"] + 1,
                        "last_step": item["end_step"]}
                       for item in _pickup_closures(gripper, score["entry_step"])]
    lift = score["lift_step"]
    faults = []
    if first_below_min is not None and (lift is None or first_below_min["step"] <= lift):
        faults.append("native_opening_lost")
    if public_handoff and any(item["opening_m"] is None for item in public_handoff):
        faults.append("opening_readout_missing")
    if score["native_ready"] and handoff_read and handoff_read["opening_m"] is not None:
        if handoff_read["opening_m"] < PUBLIC_OPEN_M:
            faults.append("public_opening_below_guard_at_native_ready")
        if not handoff.get("readiness", {}).get("corridor"):
            faults.append("public_corridor_rejected_at_native_ready")
    if any(item["sampled_step"] != item["step"] for item in public_handoff):
        faults.append("opening_readout_stale")
    if row["failure_reason"] == "public_lift_unconfirmed" and score["lift_step"] is not None:
        faults.append("native_lift_public_confirmation_missing")
    if str(row["failure_reason"]).startswith("joint_tracking"):
        faults.append("joint_tracking_stopped_policy")
    if row.get("failed_phase") == "pickup_descend" and any(
        item["phase"] == "pickup_descend" and item["carrier_contact_steps"] and not item["payload_contact_steps"]
        for item in successor_physics
    ):
        faults.append("carrier_contact_during_failed_descent_without_payload_contact")
    if score["process_violations"]:
        faults.append("native_process_violation")
    measurements = _opening_reads(reads, samples)
    report = {
        "partition": partition, "slot": assignment["slot"], "layout": assignment["seed"],
        "condition": assignment["condition"], "goal": assignment["goal"], "program": assignment["u"],
        "run_id": row["run_id"], "run": str(run), "receipt": row["receipt"], "scoring_version": row["scoring_version"],
        "timing": trace_timing(row),
        "policy_stop": {"phase": row["failed_phase"], "reason": row["failure_reason"]},
        "terminal": {"success": row["success"], "constraint": row["constraint"],
                     "score_reason": score["failure_reason"], "process_violations": score["process_violations"],
                     "failure_stage": _failure_stage(row, score, handoff_read, successor_physics, samples)},
        "faults": faults,
        "public": {"reads": public_handoff, "handoff": handoff, "gripper_events": gripper,
                   "opening_measurements": measurements,
                   "handoff_before_reopen": diagnostics.get("handoff_before_reopen"),
                   "recovery": diagnostics.get("fallback"),
                   "commands": commands, "entry_frame_color_counts": _color_counts(run, pair),
                   "unload_visibility": _unload_visibility(run, row, commands, samples),
                   "unload_boundaries": _unload_boundaries(run, pair, measurements, commands, samples),
                   "unload_decisions": diagnostics.get("unload_boundaries", [])},
        "payload_tracking": _payload_transport(diagnostics, commands, samples, final, handoff_read),
        "pregrasp_binding": _pregrasp_binding(run, pair, reads, handoff_read, final, samples),
        "host": {
            "successor_command_physics": successor_physics,
            "unload": _sample(samples, score["unloaded_step"]), "initial_hold": _sample(samples, initial_hold),
            "scored_hold": _sample(samples, score["held_open_step"]),
            "first_below_public_guard_after_initial_hold": first_below_guard,
            "first_below_native_minimum_after_initial_hold": first_below_min,
            "first_below_native_minimum_before_or_at_lift": (
                first_below_min if first_below_min is not None and (lift is None or first_below_min["step"] <= lift)
                else None
            ),
            "native_ready": score["native_ready"], "gate": _sample(samples, handoff.get("checked_step")),
            "opening_continued": score["opening_continued"],
            "before_ingress": _sample(samples, ingress_start - 1 if ingress_start else None),
            "ingress": _sample(samples, score["entry_step"]),
            "before_grasp": _sample(samples, first_grasp - 1 if first_grasp else None),
            "bilateral_grasp": _sample(samples, first_grasp),
            "pickup_closures": pickup_closures,
            "before_lift": _sample(samples, lift - 1 if lift else None), "lift": _sample(samples, lift),
            "transport_called": any(item["phase"] == "place_above" for item in commands),
            "placement": _sample(samples, score["place_step"]),
            "stable_placed_steps": final["placed_ticks"], "pad_support": final["payload_on_pad"],
            "clearance_at_terminal": score["final_clear"], "final": _sample(samples, row["steps"]),
        },
    }
    report["first_failure"] = _first_failure(row, report, samples, operations)
    return report


def _failure_counts(rows):
    return dict(Counter(row["first_failure"]["category"] for row in rows if row["first_failure"] is not None))


def review(archive):
    archive = archive.resolve()
    qualification = retainer_qualification.read_frozen(archive / "retainer-qualification", ["report", TARGET])
    panels = [(TARGET, qualification["rows"]),
              *((partition, native_successor.closed_rows(archive / folder, partition)) for folder, partition in PANELS)]
    denominator = [len(rows) for _, rows in panels]
    if denominator != [24, 3, 3, 2]:
        raise ValueError("Historical fault reconstruction requires the original 24 + 6 + 2 denominator")
    rows = [_diagnose(row, partition) for partition, endpoints in panels for row in endpoints]
    if len({row["run_id"] for row in rows}) != sum(denominator):
        raise ValueError("Historical fault reconstruction requires distinct original native runs")
    return {
        "archive": str(archive), "evidence_class": "historical_native", "visibility": "host_only",
        "source_effect_input": False, "original_denominator": sum(denominator),
        "fault_counts": dict(Counter(fault for row in rows for fault in row["faults"])),
        "first_failure_counts": _failure_counts(rows),
        "terminal_score_counts": dict(Counter(row["terminal"]["score_reason"] for row in rows)),
        "rows": rows,
    }


def review_successor(archive):
    archive = archive.resolve()
    config = read(archive / "registration.json")
    partition = config["partition"]
    registered = native_successor.closed_rows(archive, partition)
    budget = read(archive / "budget.json")
    rows = []
    for row in registered:
        if row["verified"]:
            rows.append(_diagnose(row, partition))
        else:
            timing = trace_timing(row)
            limit = _limit_failure(row, timing)
            rows.append({"partition": partition, "slot": row["assignment"]["slot"], "receipt": row["receipt"],
                         "run_id": row.get("run_id"), "disposition": row["disposition"],
                         "run": row.get("run"), "timing": timing, "first_failure": limit,
                         "terminal": {"failure_stage": "worker_wall_limit" if row.get("termination") == "wall_timeout"
                                      else row["disposition"]},
                         "faults": [], "native_trace_verified": False})
    return {
        "archive": str(archive), "registration_id": config["id"], "control": config["control"],
        "scoring_version": config["scoring_version"], "evidence_class": "native", "visibility": "host_only",
        "source_effect_input": False, "original_denominator": budget["registered"], "states": budget["states"],
        "decision": budget["decision"], "usage": budget["real_usage"], "released": budget["released_allocation"],
        "failure_stage_counts": dict(Counter(row["terminal"]["failure_stage"] for row in rows)),
        "first_failure_counts": _failure_counts(rows),
        "fault_counts": dict(Counter(fault for row in rows for fault in row["faults"])),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--successor-archive", type=Path, help="read one closed native successor registration")
    args = parser.parse_args()
    output = (review_successor(args.successor_archive) if args.successor_archive else
              review(args.archive or Path("outputs/v3-batch5")))
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
