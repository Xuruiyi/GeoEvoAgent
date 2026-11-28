"""Common public decision evidence and independent, same-run handoff results."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

SCHEMA = "geoevo-workorder-execution-v1"
CONTROL_HZ = 20


def _step(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Expected a nonnegative control step or unknown")
    return value


def observation(
    observation_id, *, phase, source, frame, units, sampled_step, available_step, valid,
    values=None, error=None, validity_domain=None,
):
    """Describe a public reading on the run's native control clock."""
    sampled_step, available_step = _step(sampled_step), _step(available_step)
    if sampled_step is not None and available_step is not None and sampled_step > available_step:
        raise ValueError("A public reading cannot be available before it is sampled")
    if valid is True and (not frame or not units or (error is None and validity_domain is None)):
        raise ValueError("Valid observations require a frame, units and measurement scope")
    return {
        "id": observation_id, "phase": phase, "source": source, "frame": frame, "units": units,
        "sampled_step": sampled_step, "available_step": available_step, "valid": valid,
        "values": values, "error": error, "validity_domain": validity_domain,
    }


def decision(phase, *, reading, decision_step, commitment_step, actual_action_index, execution_ok, attempted=False):
    """Associate the reading used with the planned boundary and observed native action."""
    decision_step, commitment_step, actual_action_index = map(
        _step, (decision_step, commitment_step, actual_action_index),
    )
    if actual_action_index == 0 or (
        actual_action_index is not None and commitment_step is not None
        and actual_action_index <= commitment_step
    ):
        raise ValueError("The native action index must follow its commitment boundary")
    available = reading["available_step"] if reading else None
    if reading is None or reading["valid"] is False:
        read_status = "missing_read"
    elif available is None or decision_step is None or reading["valid"] is None:
        read_status = "unverified"
    elif available > decision_step or (commitment_step is not None and decision_step > commitment_step):
        read_status = "late"
    else:
        read_status = "timely"
    if execution_ok is False:
        action_status = "execution_failed" if actual_action_index is not None or attempted else "not_reached"
    elif actual_action_index is None:
        action_status = "not_reached" if execution_ok is not None or commitment_step is None else "unverified"
    else:
        action_status = "executed" if execution_ok is True else "unverified"
    return {
        "phase": phase, "observation_id": reading["id"] if reading else None,
        "decision_step": decision_step, "commitment_step": commitment_step,
        "actual_action_index": actual_action_index, "read_status": read_status,
        "action_status": action_status,
    }


def handoff_gate(ready, ready_step, valid_through_step, checked_step):
    """Return public eligibility before the successor issues any motion."""
    if ready is False:
        return "not_ready"
    if ready is None or any(value is None for value in (ready_step, valid_through_step, checked_step)):
        return "unverified"
    if not ready_step <= checked_step <= valid_through_step:
        return "expired"
    return "ready"


PUBLIC_HANDOFF_SOURCE = inspect.getsource(handoff_gate)


def handoff(
    *, readiness, ready_step, valid_through_step, checked_step, successor_start_step,
    native_ready, successor_success,
):
    """Check the public gate against the same execution's physical predecessor and successor."""
    ready_step, valid_through_step, checked_step, successor_start_step = map(
        _step, (ready_step, valid_through_step, checked_step, successor_start_step),
    )
    predicates = list(readiness.values())
    public_ready = False if any(value is False for value in predicates) else (
        True if predicates and all(value is True for value in predicates) else None
    )
    gate = handoff_gate(public_ready, ready_step, valid_through_step, checked_step)
    if public_ready is True and native_ready is False:
        status = "false_ready"
    elif gate == "ready" and successor_start_step is not None and (
        checked_step > successor_start_step or successor_start_step > valid_through_step
    ):
        status = "expired"
    elif gate != "ready":
        status = gate
    elif native_ready is None:
        status = "unverified"
    elif successor_start_step is None:
        status = "not_reached"
    elif successor_success is False:
        status = "successor_failed"
    else:
        status = "completed" if successor_success is True else "started"
    return {
        "readiness": dict(readiness), "public_ready": public_ready, "native_ready": native_ready,
        "ready_step": ready_step, "valid_through_step": valid_through_step, "checked_step": checked_step,
        "successor_start_step": successor_start_step, "gate_status": gate, "status": status,
    }


def terminal(
    *, predecessor_met, successor_required, successor_success, process_violations, final_clear,
    completed_success=None,
):
    """Keep predecessor, successor, violations and final clearance independently visible."""
    predicates = (predecessor_met, final_clear, not process_violations)
    if successor_required:
        predicates += (successor_success,)
    success = False if any(value is False for value in predicates) else (
        True if all(value is True for value in predicates) else None
    )
    return {
        "predecessor_met": predecessor_met, "successor_required": successor_required,
        "successor_success": successor_success, "process_violations": list(process_violations),
        "final_clear": final_clear, "success": success, "completed_success": completed_success,
    }


def execution_evidence(pair, *, observations, decisions, handoff, terminal):
    """Point decisions and physical predicates at a single native run."""
    return {
        "schema": SCHEMA, "case_id": pair["case_id"], "run_id": pair["run_id"],
        "clock": {"unit": "control_step", "frequency_hz": CONTROL_HZ},
        "action_trace": "episode/steps.jsonl", "observations": list(observations),
        "decisions": list(decisions), "handoff": handoff, "terminal": terminal,
        "failed_phase": pair.get("failed_phase"), "failure_reason": pair.get("failure_reason"),
    }


def _at_step(stamp):
    return None if stamp is None else round(stamp * CONTROL_HZ)


def _alignment_values(reading):
    return {key: reading.get(key) for key in (
        "position_error_m", "yaw_error_rad", "center_m", "datum_m", "receiver_m", "grasp_ready",
    )}


def _alignment_reading(label, reading, *, sampled_step=None, error=None):
    if reading is None:
        return None
    return observation(
        label, phase=label, source="agentview RGB-D fiducials", frame=reading.get("frame"),
        units={"position": "m", "yaw": "rad"}, sampled_step=sampled_step,
        available_step=reading.get("step"), valid=reading.get("valid"),
        values=_alignment_values(reading), error=error, validity_domain="calibrated visible fiducials",
    )


def _claim(diagnostics, fallback):
    public = diagnostics.get("workorder_handoff")
    if public is None:
        return fallback, None, None, None
    return public["readiness"], public["ready_step"], public["valid_through_step"], public["checked_step"]


def gripper_events(run: Path):
    """Read the recorded span boundaries without inspecting command-private data."""
    spans = {}
    with (run / "trace/events.jsonl").open(encoding="utf-8") as trace:
        for line in trace:
            event = json.loads(line)
            if event.get("name") not in ("open_gripper", "close_gripper"):
                continue
            step = _at_step(event["simulator_time_s"])
            if event["event"] == "span_start":
                spans[event["span_id"]] = {
                    "name": event["name"], "begin_step": step, "end_step": None, "ok": None,
                }
            elif event["event"] == "span_end" and event["span_id"] in spans:
                spans[event["span_id"]].update(end_step=step, ok=event["ok"])
    return list(spans.values())


def _successful_receipt(receipt):
    return receipt.get("task_success") if receipt is not None else None


def project_alignment(pair, receipt=None, score=None):
    """Project verified alignment milestones or a current structured worker result."""
    from geoevo.alignment_score import (
        RECEIVER_TOLERANCE_M,
        STABLE_STEPS,
        _clear,
        _local_effect,
        _planar_distance,
        _steady,
    )

    host = pair["host_evaluation"]
    native = score or host["score"]
    public = native.get("public_information") or {}
    diagnostics = pair.get("public_policy_diagnostics") or {}
    declared = diagnostics.get("decision") or {}
    entry = public.get("entry_readout") or declared.get("readout")
    rebound = declared.get("rebound_readout")
    entry_reading = _alignment_reading(
        "entry", entry, sampled_step=_at_step((entry or {}).get("camera_timestamp_s")),
        error={"position_m": .007, "yaw_rad": .065, "kind": "configured_margin"},
    )
    rebound_reading = _alignment_reading(
        "entry_rebind", rebound, sampled_step=_at_step((rebound or {}).get("camera_timestamp_s")),
        error={"position_m": .007, "yaw_rad": .065, "kind": "configured_margin"},
    )
    contact = native.get("actual_first_contact") or {}
    command = next((row for row in diagnostics.get("commands", [])
                    if row["role"] in {"alignment", "align_grasp", "correction", "push"}), None)
    commitment = public.get("commitment_step")
    if commitment is None and command is not None:
        commitment = command["begin_step"]
    failed_phase = pair.get("failed_phase")
    final_samples = host["final"].get("alignment_samples") or []
    acted = command is not None and command["begin_step"] < command["end_step"]
    executed = (not failed_phase or native.get("native_handoff") is not None) if commitment is not None else False
    entry_decision = decision(
        "alignment_action", reading=rebound_reading or entry_reading,
        decision_step=rebound.get("step") if rebound else declared.get("step"),
        commitment_step=commitment, actual_action_index=commitment + 1 if acted and commitment is not None else None,
        execution_ok=executed, attempted=command is not None,
    )
    entry_decision["actual_contact_step"] = contact.get("step")
    entry_decision["controller"] = {
        "selected": declared.get("selected"), "candidate": declared.get("candidate"),
        "actual_contact_action": contact.get("action"),
    }
    selector = declared.get("selector")
    if selector is not None:
        entry_decision["controller"]["frozen_selection"] = {
            "observation_id": entry_reading["id"] if entry_reading else None,
            "action": selector["action"], "reason": selector["reason"],
            "fallback_to_C": selector["action"] == "C" and selector["reason"] != "supported",
        }
    if "recovery_from" in diagnostics:
        entry_decision["controller"]["recovery_from"] = diagnostics["recovery_from"]
    handoff_diag = diagnostics.get("handoff") or {}
    claim = diagnostics.get("workorder_handoff") or {}
    handoff_data = claim.get("reading") or public.get("final_alignment_readout") or handoff_diag.get("readout")
    handoff_reading = _alignment_reading(
        "alignment_handoff", handoff_data,
        sampled_step=_at_step((handoff_data or {}).get("camera_timestamp_s")),
        error=public.get("final_alignment_measurement_error"),
    )
    native_handoff = native.get("native_handoff") or {}
    reached = native_handoff.get("qualified", False)
    successor = native.get("successor") or {}
    pickup = successor.get("pickup_start_step")
    attempted = claim.get("successor_start_step")
    if pickup is None and attempted is not None and len(final_samples) > attempted + 1:
        pickup = attempted
    lift_step = successor.get("lift_step")
    final_window = final_samples[-STABLE_STEPS:]
    receiver = host["final"].get("receiver_m")
    placed = bool(
        lift_step is not None and receiver is not None and len(final_window) == STABLE_STEPS
        and final_window[0]["step"] > lift_step
        and all(row["receiver_contact"] and not row["grasp"] and _steady(row)
                and _planar_distance(row["position_m"], receiver) <= RECEIVER_TOLERANCE_M for row in final_window)
    )
    needs_successor = pair["planned"]["goal"] != "alignment_source"
    readiness, ready, deadline, checked = _claim(diagnostics, {
        "stable": handoff_diag.get("stable"),
        "clear": handoff_diag.get("clear"),
        "geometry_valid": handoff_diag.get("valid"),
    })
    verified_state = native_handoff
    if checked is not None and checked < len(final_samples) and native_handoff:
        verified_state = _local_effect(final_samples, checked, host["final"], pair["planned"]["goal"])
    gate = handoff(
        readiness=readiness, ready_step=ready if ready is not None else handoff_diag.get("step"),
        valid_through_step=deadline, checked_step=checked, successor_start_step=pickup,
        native_ready=verified_state.get("qualified", False), successor_success=placed,
    )
    gate["physical_evidence"] = verified_state or None
    gate["runtime_gate_recorded"] = "workorder_handoff" in diagnostics
    final_clear = (len(final_window) == STABLE_STEPS and all(map(_clear, final_window))) if final_samples else None
    pickup_decision = decision(
        "alignment_successor", reading=handoff_reading, decision_step=checked if checked is not None else pickup,
        commitment_step=pickup, actual_action_index=pickup + 1 if pickup is not None and
        len(final_samples) > pickup + 1 else None,
        execution_ok=placed if pickup is not None else False, attempted=attempted is not None,
    )
    evidence = execution_evidence(
        pair, observations=[data for data in (entry_reading, rebound_reading, handoff_reading) if data is not None],
        decisions=[entry_decision, pickup_decision] if needs_successor else [entry_decision], handoff=gate,
        terminal=terminal(
            predecessor_met=reached, successor_required=needs_successor, successor_success=placed,
            process_violations=native.get("physical_violations", []), final_clear=final_clear,
            completed_success=_successful_receipt(receipt),
        ),
    )
    evidence["terminal"]["native_successor_evidence"] = {**successor, "stable_receiver_placement": placed}
    return evidence


def _by_phase(diagnostics, key, name):
    return next((row for row in diagnostics.get(key, []) if row["phase"] == name), {})


def _retainer_trace(final):
    return {row[0]: dict(zip(final["contact_sample_columns"], row, strict=True))
            for row in final.get("contact_samples", [])}


def _retainer_reading(label, values, *, frame, sampled_step, available_step):
    return observation(
        label, phase=label, source="agentview RGB-D segmented colors", frame=frame,
        units={"tab": "m", "payload": "m"}, sampled_step=sampled_step, available_step=available_step,
        valid=values.get("payload") is not None, values=values,
        validity_domain="visible depth support for segmented colors",
    )


def project_retainer(pair, receipt=None, score=None):
    """Project legacy opening, unload, actual pickup and release using native milestones."""
    host = pair["host_evaluation"]
    final = host["final"]
    diagnostics = pair.get("public_policy_diagnostics") or {}
    restored = (score or {}).get("retainer_evidence", {})
    timing = restored.get("timing", {})
    grip = pair.get("public_gripper_events", [])
    native_run = (score or {}).get("native_run")
    if native_run is not None:
        grip = gripper_events(Path(native_run))
    trace = _retainer_trace(final)
    opening = _by_phase(diagnostics, "pushes", "u_open")
    offload = _at_step(opening.get("offload_s"))
    pickup = diagnostics.get("pickup_target_m")
    rebound = (
        pickup is not None and pickup == opening.get("offload_cube_m") and pair.get("actual_u") == "feedback"
    )
    if timing:
        rebound = timing["feedback_rebind_matches_unloaded_cube"]
    declared = diagnostics.get("workorder_handoff") or {}
    checking = declared.get("reading") or {}
    read_step = checking.get("available_step", offload)
    offload_sample = pair.get("public_samples", {}).get("after_stroke", {})
    frame = checking.get("frame") or offload_sample.get("frame")
    camera_tick = checking.get("sampled_step")
    if camera_tick is None and _at_step(offload_sample.get("timestamp_s")) == offload:
        camera_tick = _at_step(offload_sample.get("camera_timestamp_s"))
    reading = _retainer_reading("retainer_handoff", {
        "tab": checking.get("tab_m", opening.get("offload_tab_m")),
        "payload": checking.get("cube_m", opening.get("offload_cube_m")),
    }, frame=frame or "robot0_base", sampled_step=camera_tick, available_step=read_step)
    verified_binding = checking.get("cube_m") == pickup if checking else rebound
    attempted = declared.get("successor_start_step")
    first_open = next((
        item for item in grip
        if item["name"] == "open_gripper" and read_step is not None and item["begin_step"] >= read_step
    ), None)
    start = first_open["begin_step"] if first_open else None
    physical = trace.get(read_step, {})
    preceding = final.get("open_step") is not None and final.get("unload_step") is not None
    native_ready = bool(
        physical and preceding and final["unload_step"] <= read_step and physical.get("cube_on_tray")
        and physical.get("carrier_contact") is False and physical.get("bilateral_grasp") is False
    )
    successor_success = bool(
        final.get("lift_step") is not None and final.get("place_step") is not None
        and final.get("placed_ticks", 0) >= 4 and final.get("payload_on_pad") is True
        and final.get("payload_grasped") is False
    )
    readiness, ready, deadline, checked = _claim(diagnostics, {
        "rebound_payload": rebound if opening else None, "tool_offloaded": None,
    })
    gate = handoff(
        readiness=readiness, ready_step=ready if ready is not None else offload, valid_through_step=deadline,
        checked_step=checked, successor_start_step=start,
        native_ready=native_ready if physical else None, successor_success=successor_success,
    )
    retained_open = physical.get("carrier_m")
    grasp_step = next((step for step, row in trace.items() if start is not None
                       and step > start and row["bilateral_grasp"]), None)
    retained = (all(trace[step]["carrier_m"] >= .060 for step in range(read_step, grasp_step + 1))
                if physical and grasp_step is not None and grasp_step >= read_step else None)
    lift = final.get("lift_step")
    release_step = next((
        event["end_step"] for event in grip if event["name"] == "open_gripper" and event["ok"] is True
        and lift is not None and event["begin_step"] >= lift
    ), restored.get("release_step"))
    gate["physical_evidence"] = {
        "open_step": final.get("open_step"), "unload_step": final.get("unload_step"),
        "read_step": read_step, "supported_at_read": physical.get("cube_on_tray"),
        "carrier_clear_at_read": (not physical["carrier_contact"] if physical else None),
        "carrier_travel_at_read_m": retained_open,
        "open_at_read": retained_open >= .060 if retained_open is not None else None,
        "open_held_through_grasp": retained,
        "native_approach_end_step": timing.get("waypoint_end_steps", {}).get(
            "pick_descend", _at_step(_by_phase(diagnostics, "waypoints", "pick_descend").get("end_s")),
        ),
        "bilateral_grasp_step": grasp_step,
    }
    gate["runtime_gate_recorded"] = "workorder_handoff" in diagnostics
    evidence = execution_evidence(
        pair, observations=[reading], decisions=[
            decision(
                "retainer_successor", reading=reading if verified_binding else None,
                decision_step=checked if checked is not None else start, commitment_step=start,
                actual_action_index=start + 1 if start is not None and start + 1 in trace else None,
                execution_ok=successor_success if start is not None else False, attempted=attempted is not None,
            ),
        ], handoff=gate,
        terminal=terminal(
            predecessor_met=preceding,
            successor_required=True, successor_success=successor_success,
            process_violations=[
                {"name": name, "step": location[0], "substep": location[1]}
                for name, location in final.get("physical_violations", {}).items()
            ],
            final_clear=final.get("hand_clear"),
            completed_success=_successful_receipt(receipt),
        ),
    )
    evidence["terminal"]["native_successor_evidence"] = {
        "lift_step": lift, "place_step": final.get("place_step"),
        "placed_ticks": final.get("placed_ticks"), "release_step": release_step,
    }
    return evidence
