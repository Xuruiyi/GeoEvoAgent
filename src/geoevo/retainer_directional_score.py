"""Independent scoring of directional carrier opening, ingress and delivery."""

from __future__ import annotations

import json

from geoevo.retainer_directional_policy import (
    CORRIDOR_INNER_M,
    CORRIDOR_OUTER_M,
    CORRIDOR_X_M,
    CORRIDOR_Z_MAX_M,
    CORRIDOR_Z_MIN_M,
    DIRECTIONS,
    GOALS,
    HANDOFF_TTL_STEPS,
    MIN_OPEN_M,
    READOUT_MARGIN_M,
    SCORING_VERSION,
    STABLE_STEPS,
)
from geoevo.workorder_events import decision, execution_evidence, handoff, observation, terminal


def _held(rows):
    return len(rows) == STABLE_STEPS + 1 and all(
        min(row["minimum_travel_m"], row["travel_m"]) >= MIN_OPEN_M
        and not row["carrier_contact"] and row["supported"] and not row["grasped"]
        for row in rows
    ) and max(row["travel_m"] for row in rows) - min(row["travel_m"] for row in rows) <= READOUT_MARGIN_M


def _aligned(row):
    x, _, z = row["hand_from_payload_m"]
    return abs(x) <= CORRIDOR_X_M and CORRIDOR_Z_MIN_M <= z <= CORRIDOR_Z_MAX_M


def _ingress(rows, side, first, stop):
    """Find a native outer-to-inner passage before manipulation starts."""
    crossing = None
    failure = None
    for row in rows[first:stop + 1]:
        if row["carrier_contact"] or row["payload_contact"] or not row["supported"] or row["grasped"]:
            failure = "contact_before_ingress"
            break
        position = side * row["hand_from_payload_m"][1]
        if not _aligned(row):
            failure = "outside_ingress_corridor"
            break
        if position <= CORRIDOR_INNER_M:
            crossing = row["step"]
            break
    return crossing, failure


def evaluate(initial, final, result, *, goal):
    """Apply the same source and target criteria to physical and fixture traces."""
    if goal not in GOALS:
        raise ValueError(f"Unbound directional retainer goal: {goal}")
    rows = final["directional_samples"]
    if not rows or initial["directional_initial"] != rows[0] or any(
        row["step"] != step for step, row in enumerate(rows)
    ):
        raise ValueError("Directional scoring needs a contiguous same-episode native trace")
    if final["scoring_version"] != SCORING_VERSION:
        raise ValueError("Directional scoring identity differs from the native endpoint")

    steps = len(rows) - 1
    reset = rows[0]
    normal_entry = abs(reset["travel_m"]) <= .002 and not reset["grasped"] and reset["supported"]
    diagnostics = result.get("policy_diagnostics") or {}
    opened = final["open_step"]
    unloaded = final["unload_step"]
    claim = diagnostics.get("opening_hold") or {}
    held_step = claim.get("step")
    opening_held = bool(
        normal_entry and opened is not None and unloaded is not None and type(held_step) is int
        and unloaded <= held_step - STABLE_STEPS <= held_step <= steps
        and _held(rows[held_step - STABLE_STEPS:held_step + 1])
    )

    opening_sample = rows[held_step] if type(held_step) is int and 0 <= held_step <= steps else None
    source_read = next((row for row in diagnostics.get("directional_readouts", ())
                        if row["step"] == held_step
                        and (row["id"] == claim["observation"] if "observation" in claim
                             else row["id"].startswith("opening_hold_"))), {})
    observed_open = source_read.get("opening_m")
    opening_effect = {
        "native_m": opening_sample["travel_m"] if opening_sample else None,
        "public_m": observed_open,
        "absolute_error_m": (abs(observed_open - opening_sample["travel_m"])
                             if observed_open is not None and opening_sample else None),
        "unloaded": bool(opening_sample and not opening_sample["carrier_contact"]),
        "hand_payload_clearance_m": (
            sum(offset ** 2 for offset in opening_sample["hand_from_payload_m"]) ** .5 if opening_sample else None
        ),
    }
    side = DIRECTIONS.get(goal)
    transition = diagnostics.get("directional_handoff") or {}
    checked = transition.get("checked_step")
    ready_step = transition.get("ready_step")
    valid_through = transition.get("valid_through_step")
    start = transition.get("ingress_start_step")
    successor_required = side is not None
    final_clear = bool(final["hand_clear"])
    native_ready = None
    opening_continued = None
    crossing = None
    entry_failure = None
    successor_success = None
    lifted = final["lift_step"]
    placement = final["place_step"]
    reasons = list(final["physical_violations"])
    if not normal_entry:
        reasons.append("invalid_closed_entry")
    if successor_required:
        checks_in_trace = all(type(value) is int for value in (checked, ready_step, valid_through)) and (
            0 <= ready_step <= checked <= steps and valid_through == ready_step + HANDOFF_TTL_STEPS
        )
        timely = checks_in_trace and checked <= valid_through
        if checks_in_trace:
            now = rows[checked]
            last_open = held_step is not None and held_step <= checked and all(
                row["minimum_travel_m"] >= MIN_OPEN_M for row in rows[held_step:checked + 1]
            )
            native_ready = bool(
                opening_held and last_open and checked >= STABLE_STEPS
                and _held(rows[checked - STABLE_STEPS:checked + 1])
                and not now["payload_contact"] and _aligned(now)
                and side * now["hand_from_payload_m"][1] >= CORRIDOR_OUTER_M
            )
        if start is not None:
            if type(start) is not int or not timely or start != checked + 1 or start > valid_through or start > steps:
                reasons.append("successor_outside_handoff_window")
            elif not native_ready:
                reasons.append("successor_without_native_readiness")
            else:
                stop = steps if lifted is None else lifted
                crossing, entry_failure = _ingress(rows, side, start, stop)
                if entry_failure is not None:
                    reasons.append(entry_failure)
        if opening_held:
            end = lifted if lifted is not None else steps
            opening_continued = end >= held_step and all(
                row["minimum_travel_m"] >= MIN_OPEN_M for row in rows[held_step:end + 1]
            )
        successor_success = bool(
            crossing is not None and lifted is not None and placement is not None
            and crossing < lifted < placement <= steps and opening_continued
            and final["placed_ticks"] >= 4 and final["payload_on_pad"]
            and not final["payload_grasped"] and final["payload_speed_m_per_s"] <= .02
        )
    if reasons:
        reason = "process_violation"
    elif not opening_held:
        reason = "opening_hold_incomplete"
    elif successor_required and not native_ready:
        reason = "handoff_not_ready"
    elif successor_required and not timely:
        reason = "handoff_expired"
    elif successor_required and (start is None or crossing is None):
        reason = "directional_ingress_unverified"
    elif successor_required and not opening_continued:
        reason = "opening_lost_before_lift"
    elif successor_required and not successor_success:
        reason = "stable_delivery_incomplete"
    elif not final_clear:
        reason = "final_clearance_incomplete"
    elif not successor_required and not _held(rows[-(STABLE_STEPS + 1):]):
        reason = "opening_lost_before_inspection_end"
    else:
        reason = None
    return {
        "scoring_version": SCORING_VERSION, "success": reason is None, "failure_reason": reason,
        "steps": steps, "normal_closed_entry": normal_entry, "opened_step": opened, "opening_effect": opening_effect,
        "unloaded_step": unloaded, "held_open_step": held_step, "predecessor_met": opening_held,
        "native_ready": native_ready, "opening_continued": opening_continued,
        "direction_from_y": side, "entry_step": crossing, "lift_step": lifted, "place_step": placement,
        "successor_required": successor_required, "successor_success": successor_success,
        "final_clear": final_clear, "process_violations": reasons,
    }


def project(pair):
    """Project the public reads, native successor gate and independent terminal."""
    diagnostics = pair.get("public_policy_diagnostics") or {}
    score = pair["host_evaluation"]["score"]
    readings = {}
    for row in diagnostics.get("directional_readouts", []):
        channel = row.get("opening_camera")
        readings[row["id"]] = observation(
            row["id"], phase=row["id"], source=f"{channel or 'agentview'}_rgbd", frame="robot0_base",
            units={"opening": "m", "payload": "m", "hand": "m"},
            sampled_step=row["sampled_step"], available_step=row["step"],
            valid=(row["opening_m"] is not None and row["payload_m"] is not None
                   and (channel is None or row["sampled_step"] == row["step"])),
            values={"opening": row["opening_m"], "payload": row["payload_m"], "hand": row["hand_m"]},
            error=row.get("invalid_reason"),
            validity_domain={"method": "calibrated color segmentation with registered opening guard band",
                             "guard_band_m": diagnostics.get("opening_guard_m", READOUT_MARGIN_M),
                             **({"control_profile": diagnostics["control_profile"]}
                                if "control_profile" in diagnostics else {})},
        )
    for row in diagnostics.get("payload_readouts", []):
        readings[row["id"]] = observation(
            row["id"], phase=row["id"], source="retainer_sideview_rgbd", frame="robot0_base",
            units={"payload": "m", "hand": "m", "green_pixels": "count"},
            sampled_step=row["sampled_step"], available_step=row["step"],
            valid=row["payload_m"] is not None and row["sampled_step"] == row["step"],
            values={"payload": row["payload_m"], "hand": row["hand_m"], "green_pixels": row["green_pixels"]},
            validity_domain={"method": "green RGB-D surface tracking in the hand neighborhood"},
        )
    decisions = [
        decision(
            "push_" + row["candidate"], reading=readings.get(row["observation"]),
            decision_step=row["decision_step"], commitment_step=row["commitment_step"],
            actual_action_index=row["actual_action_index"], execution_ok=row["execution_ok"],
        )
        for row in diagnostics.get("opening_attempts", [])
    ]
    gate = diagnostics.get("directional_handoff")
    transition = None
    if gate is not None:
        decisions.append(decision(
            "directional_ingress", reading=readings.get(gate.get("observation", "pickup_handoff")),
            decision_step=gate["checked_step"], commitment_step=gate["checked_step"],
            actual_action_index=gate["ingress_start_step"], execution_ok=gate["execution_ok"],
        ))
        transition = handoff(
            readiness=gate["readiness"], ready_step=gate["ready_step"],
            valid_through_step=gate["valid_through_step"], checked_step=gate["checked_step"],
            successor_start_step=(None if gate["ingress_start_step"] is None else gate["ingress_start_step"] - 1),
            native_ready=score["native_ready"],
            successor_success=score["successor_success"],
        )
    target = readings.get("lifted_payload")
    if target is not None:
        command = next((row for row in diagnostics["waypoints"] if row["phase"] == "payload_tracking_move"), None)
        issued = command is not None and command["end_s"] is not None and command["steps"] > 0
        actual = round(command["end_s"] * 20) - command["steps"] + 1 if issued else None
        decisions.append(decision(
            "payload_tracking_move", reading=target, decision_step=target["available_step"],
            commitment_step=actual - 1 if issued else None, actual_action_index=actual,
            execution_ok="transported_payload" in readings if issued else False,
        ))
    return execution_evidence(
        pair, observations=list(readings.values()), decisions=decisions, handoff=transition,
        terminal=terminal(
            predecessor_met=score["predecessor_met"], successor_required=score["successor_required"],
            successor_success=score["successor_success"], process_violations=list(dict.fromkeys([*score["process_violations"], *pair["constraints"]])),
            final_clear=score["final_clear"], completed_success=pair["failure_reason"] is None,
        ),
    )


def score(run, pair, receipt):
    """Recompute the versioned score from the original archived trace and source result."""
    runtime = json.loads((run / "source/program-result.json").read_text(encoding="utf-8"))
    host = pair["host_evaluation"]
    rebuilt = evaluate(host["initial"], host["final"], runtime.get("result") or {}, goal=receipt["goal"])
    actions = [json.loads(line) for line in (run / "episode/steps.jsonl").read_text().splitlines()]
    if [row["step_index"] for row in actions] != list(range(1, rebuilt["steps"] + 1)):
        raise ValueError("Directional native states do not match the archived action indices")
    if rebuilt != host["score"] or rebuilt["steps"] != receipt["steps_executed"]:
        raise ValueError("Directional score or terminal disagrees with the recorded run")

    projection = project(pair)
    projection["terminal"]["completed_success"] = receipt["task_success"]
    movement = {}
    starts = {}
    trace = run / "trace/events.jsonl"
    for line in trace.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("category") != "program" or event.get("name") != "move_to_joints":
            continue
        step = round(event["simulator_time_s"] * 20)
        if event["event"] == "span_start":
            starts[event["span_id"]] = step
        elif event["event"] == "span_end" and step > starts[event["span_id"]]:
            movement[starts[event["span_id"]] + 1] = step
    for item in projection["decisions"]:
        index = item["actual_action_index"]
        if index is not None and (index not in movement or movement[index] > len(actions)):
            raise ValueError("Directional decision does not bind to an executed native movement span")
    if projection != pair["workorder_execution"] or projection != receipt["workorder_execution"]:
        raise ValueError("Directional workorder evidence differs from the native receipt")
    return {"native_score": rebuilt, "workorder_execution": projection, "scoring_version": SCORING_VERSION,
            "constraint": bool(rebuilt["process_violations"] or receipt["constraints"])}
