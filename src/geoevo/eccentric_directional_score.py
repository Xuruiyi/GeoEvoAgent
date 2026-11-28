"""Host-only route and complete-delivery scoring for eccentric docking."""

from __future__ import annotations

import math

SCORING_VERSION = "eccentric-docking-host-v1"
LEFT = "dock_from_negative_x"
RIGHT = "dock_from_positive_x"
SOURCE = "dock_from_either_side"
GOAL_SIDES = {LEFT: -1, RIGHT: 1}
DOCK_SIDE_X_M = .055
DOCK_CENTER_X_M = .025
DOCK_Y_M = .040
DOCK_Z_M = .075
READOUT_ERROR_M = .020
EFFECT_MIN_M = .050


def score(initial, final, goal, *, expected_steps=None):
    from geoevo import eccentric_task as beam

    columns = final["sample_columns"]
    samples = [dict(zip(columns, raw, strict=True)) for raw in final["samples"]]
    expected = len(samples) if expected_steps is None else expected_steps
    if [row["step"] for row in samples] != list(range(1, expected + 1)):
        raise ValueError("Incomplete or discontinuous native docking samples")
    if initial["samples"] or initial["pad_xy_m"] != final["pad_xy_m"]:
        raise ValueError("Native docking station changed during the run")
    px, py = final["pad_xy_m"]
    lift = final["lift_native"]
    staged = None
    approach = None
    contact = None
    stable_ticks = 0
    for row in samples:
        step = row["step"]
        x, y, z = row["x_m"] - px, row["y_m"] - py, row["z_m"]
        lifted = lift is not None and step >= lift[0]
        if lifted and contact is None:
            if row["on_pad"]:
                contact = step
            elif row["bilateral"] and not row["supported"] and abs(y) <= DOCK_Y_M and z >= beam.PAD_Z_M + DOCK_Z_M:
                if abs(x) >= DOCK_SIDE_X_M:
                    side = 1 if x > 0 else -1
                    if staged is None or staged["side_x"] != side or abs(x) > abs(staged["offset_m"]):
                        staged = {"step": step, "side_x": side, "offset_m": x}
                    approach = None
                elif abs(x) <= DOCK_CENTER_X_M and staged is not None and approach is None:
                    approach = {**staged, "center_step": step}
            else:
                staged = None
                # Preserve an already completed route during loaded descent in the center.
                if not row["bilateral"] or abs(y) > DOCK_Y_M or abs(x) > DOCK_CENTER_X_M:
                    approach = None
        inside = abs(x) <= beam.PLACEMENT_XY_M[0] and abs(y) <= beam.PLACEMENT_XY_M[1]
        stable = (lifted and row["on_pad"] and not row["hand_contact"] and inside
                  and row["tilt_rad"] <= beam.PLACEMENT_PITCH_RAD and row["speed_mps"] <= beam.PLACEMENT_SPEED_MPS)
        stable_ticks = stable_ticks + 1 if stable else 0
    if stable_ticks != final["stable_ticks"]:
        raise ValueError("Native docking stability duration disagrees with the control samples")
    # A contact-free delivery with an empty hand is independently measured by the environment.
    cleared = bool(samples and samples[-1]["hand_z_m"] >= beam.CLEAR_Z_M and not samples[-1]["hand_contact"])
    if samples and cleared != final["hand_clear"]:
        raise ValueError("Native docking clearance disagrees with the terminal control sample")
    placed = stable_ticks >= beam.PLACEMENT_TICKS
    required_side = GOAL_SIDES[goal] if goal != SOURCE else 0
    route_ok = approach is not None and (required_side == 0 or approach["side_x"] == required_side)
    violations = dict(final["physical_violations"])
    if contact is not None and not route_ok:
        violations["receiver_entry_outside_assigned_lane"] = contact
    result = {
        "scoring_version": SCORING_VERSION, "required_side_x": required_side, "bilateral_lift": lift,
        "approach": approach, "first_pad_contact_step": contact, "stable_ticks": stable_ticks,
        "stable_placement": placed, "hand_clear": cleared, "violations": violations,
    }
    reason = next(iter(violations), None)
    if reason is None:
        reason = next((name for passed, name in (
            (lift is not None, "bilateral_lift_missing"), (route_ok, "loaded_docking_incomplete"),
            (placed, "stable_placement_incomplete"), (cleared, "release_clearance_incomplete"),
        ) if not passed), None)
    return {**result, "success": reason is None, "failure_reason": reason}


def score_receipt(_run, pair, receipt):
    from geoevo import eccentric_task as beam

    evaluation = pair["host_evaluation"]
    initial, final = evaluation["initial"], evaluation["final"]
    sign = -1 if receipt["condition"] == beam.CONDITIONS[0] else 1
    source, pad = beam.layout(receipt["seed"])
    for state in (initial, final):
        if (state["condition"] != receipt["condition"] or state["mass_kg"] != beam.MASS_KG
                or not math.isclose(state["com_body_m"][0], sign * beam.COM_OFFSET_M, abs_tol=1e-9)
                or tuple(state["source_xy_m"]) != source or tuple(state["pad_xy_m"]) != pad):
            raise ValueError("Native eccentric scene differs from its registered assignment")
    result = score(initial, final, receipt["goal"], expected_steps=receipt["steps_executed"])
    if (result != evaluation["score"] or result["success"] != evaluation["endpoint_success"]
            or receipt["workorder"] != pair["public_task_context"]["metadata"]["public_workorder"]):
        raise ValueError("Independent docking score or public work order differs from the worker result")
    diagnostics = pair["public_policy_diagnostics"] or {}
    route = diagnostics.get("route")
    stage = route.get("stage_step") if route else None
    if stage is not None:
        x_column = final["sample_columns"].index("x_m")
        native_offset = final["samples"][stage - 1][x_column] - pad[0]
        public_offset = route.get("public_stage_offset_m")
        route = {**route, "native_stage_offset_m": native_offset,
                 "stage_readout_error_m": None if public_offset is None else public_offset - native_offset}
    return {"docking": result, "public_route": route,
            "public_readouts": diagnostics.get("readouts", []),
            "public_grasps": diagnostics.get("grasps", []),
            "public_waypoints": diagnostics.get("waypoints", []),
            "native_contact_events": final["contact_events"], "scoring_version": SCORING_VERSION}


def project(pair):
    from geoevo.workorder_events import decision, execution_evidence, observation, terminal

    native = pair["host_evaluation"]["score"]
    diagnostics = pair["public_policy_diagnostics"] or {}
    route = diagnostics.get("route")
    observations, decisions = [], []
    if route is not None:
        step = route["decision_step"]
        confirmed = route["pad_confirmed"]
        pad = observation("docking_receiver", phase="docking", source="agentview RGB-D",
                          frame="robot_base", units={"position": "m"}, sampled_step=step if confirmed else 0,
                          available_step=step, valid=route["pad_m"] is not None,
                          values={"pad_m": route["pad_m"]}, validity_domain="static receiving pad")
        waypoints = [row for row in diagnostics["waypoints"] if row["phase"].startswith("carry_docking_")]
        moved = bool(waypoints and waypoints[0]["steps"] > 0)
        observations.append(pad)
        decisions.append(decision("loaded_docking", reading=pad, decision_step=step,
                                  commitment_step=step if moved else None,
                                  actual_action_index=step + 1 if moved else None, execution_ok=moved))
    end = terminal(predecessor_met=bool(native["bilateral_lift"] and native["approach"]
                                        and native["stable_placement"]),
                   successor_required=False, successor_success=native["stable_placement"],
                   process_violations=native["violations"], final_clear=native["hand_clear"])
    return execution_evidence(pair, observations=observations, decisions=decisions, handoff=None, terminal=end)
