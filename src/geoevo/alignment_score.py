"""Independently score complete tabletop alignment requests from native state."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from geoevo.alignment_observations import (
    CAMERA,
    CONTROL_HZ,
    GOALS,
    STABLE_STEPS,
    WORKORDERS,
    read_camera,
)

SCORING_VERSION = "alignment-host-v2"
SUPPORTED_SCORING_VERSIONS = {"alignment-host-v1", SCORING_VERSION}
CLEAR_HAND_Z_M = 0.94
STABLE_LINEAR_SPEED_M_S = 0.012
STABLE_ANGULAR_SPEED_RAD_S = 0.15
MIN_UPRIGHT = 0.96
RECEIVER_TOLERANCE_M = 0.028
RECEIVER_LIFT_M = 0.053
SOURCE_GOAL = GOALS[0]
ALIGNMENT_ROLES = {"alignment", "align_grasp", "correction", "push"}
CONTACT_FIELDS = ("contact", "grasp", "supported", "receiver_contact")
GEOMETRY_FIELDS = ("datum_m", "datum_yaw_rad", "receiver_m")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value: list | tuple) -> bool:
    return len(value) == 3 and all(_finite(item) for item in value)


def _planar_distance(position, reference) -> float:
    return math.hypot(position[0] - reference[0], position[1] - reference[1])


def _yaw_error(angle: float, reference: float) -> float:
    return math.remainder(angle - reference, 2 * math.pi)


def _read_native(initial: dict, final: dict) -> tuple[list[dict], list[dict]]:
    version = final["scoring_version"]
    _require(initial["scoring_version"] == version and version in SUPPORTED_SCORING_VERSIONS,
             "The native scoring version differs from the registered version")
    _require(all(initial[field] == final[field] for field in GEOMETRY_FIELDS)
             and _vector(final["datum_m"]) and _vector(final["receiver_m"])
             and _finite(final["datum_yaw_rad"]), "The native layout references changed during execution")
    samples = final["alignment_samples"]
    _require(bool(samples) and initial["alignment_samples"] == samples[:1],
             "The native trace has no matching reset state")
    origin = samples[0]["time_s"]
    for index, sample in enumerate(samples):
        _require(sample["step"] == index and _finite(sample["time_s"])
                 and math.isclose(sample["time_s"] - origin, index / CONTROL_HZ, abs_tol=1e-6)
                 and _vector(sample["position_m"]) and _vector(sample["hand_m"])
                 and all(_finite(sample[key]) for key in (
                     "yaw_rad", "up_z", "linear_speed_m_s", "angular_speed_rad_s",
                 )) and sample["linear_speed_m_s"] >= 0 and sample["angular_speed_rad_s"] >= 0
                 and all(type(sample[key]) is bool for key in CONTACT_FIELDS),
                 f"Missing or invalid native control state at step {index}")
    contacts = final["contact_events"]
    preceding = (-1, -1)
    for item in contacts:
        step, substep = item["step"], item["substep"]
        index = (step, substep)
        _require(0 <= step < len(samples) and (substep == 0 if step == 0 else substep > 0)
                 and index > preceding
                 and _finite(item["time_s"])
                 and origin + (step - 1) / CONTROL_HZ - 1e-6 <= item["time_s"]
                 <= origin + step / CONTROL_HZ + 1e-6
                 and all(type(item[key]) is bool for key in CONTACT_FIELDS),
                 f"Missing or invalid native contact event at {index}")
        preceding = index
    return samples, contacts


def _clear(row: dict) -> bool:
    return row["hand_m"][2] >= CLEAR_HAND_Z_M and not row["contact"] and not row["grasp"]


def _steady(row: dict) -> bool:
    return (
        row["supported"] and row["up_z"] >= MIN_UPRIGHT
        and row["linear_speed_m_s"] <= STABLE_LINEAR_SPEED_M_S
        and row["angular_speed_rad_s"] <= STABLE_ANGULAR_SPEED_RAD_S
    )


def _window(samples: list[dict], step: int) -> list[dict]:
    return samples[max(0, step - STABLE_STEPS + 1):step + 1]


def _local_effect(samples: list[dict], step: int, layout: dict, goal: str) -> dict:
    window = _window(samples, step)
    workorder = WORKORDERS[goal]
    position_limit = workorder["position_tolerance_m"]
    yaw_limit = workorder["yaw_tolerance_rad"]
    stable = len(window) == STABLE_STEPS and all(_steady(row) for row in window)
    clear = len(window) == STABLE_STEPS and all(_clear(row) for row in window)
    position = [_planar_distance(row["position_m"], layout["datum_m"]) for row in window]
    yaw = [_yaw_error(row["yaw_rad"], layout["datum_yaw_rad"]) for row in window]
    off_receiver = all(not row["receiver_contact"] for row in window)
    connected = stable and clear and off_receiver
    within = max(position) <= position_limit and max(map(abs, yaw)) <= yaw_limit
    return {
        "step": step, "position_error_m": position[-1], "yaw_error_rad": yaw[-1],
        "stable": stable, "clear": clear, "connected": connected,
        "within_tolerance": within, "qualified": connected and within,
    }


def _resolve_commands(diagnostics: dict, steps: int) -> list[dict]:
    commands = diagnostics.get("commands", [])
    previous_end = 0
    for command in commands:
        begin, end = command["begin_step"], command["end_step"]
        _require(type(begin) is int and type(end) is int and previous_end <= begin <= end <= steps
                 and isinstance(command["action"], str) and isinstance(command["role"], str),
                 "Invalid public command window")
        previous_end = end
    return commands


def _contact_command(contact: dict | None, commands: list[dict]) -> dict | None:
    if contact is None:
        return None
    owner = next((command for command in commands
                  if command["begin_step"] < contact["step"] <= command["end_step"]), None)
    return {**contact, "action": None if owner is None else owner["action"],
            "command": owner}


def _handoff_steps(diagnostics: dict, steps: int) -> list[int]:
    handoffs = diagnostics.get("handoffs", [])
    handoff = diagnostics.get("handoff")
    if handoff is not None and handoff not in handoffs:
        handoffs = [*handoffs, handoff]
    indices = []
    for item in handoffs:
        step = item["step"]
        _require(type(step) is int and 0 <= step <= steps, "Invalid public handoff step")
        if not indices or indices[-1] != step:
            _require(not indices or indices[-1] < step, "Public handoffs are out of order")
            indices.append(step)
    return indices


def _successor(samples: list[dict], commands: list[dict], handoff: dict | None, receiver) -> dict:
    pickup_start = next((command["begin_step"] for command in commands if command["role"] == "pickup"), None)
    lift_step = None
    if handoff is not None and pickup_start is not None and pickup_start >= handoff["step"]:
        lift_step = next((row["step"] for row in samples[pickup_start + 1:]
                          if row["grasp"] and row["position_m"][2] >= receiver[2] + RECEIVER_LIFT_M), None)
    final_window = samples[-STABLE_STEPS:]
    placement = bool(
        lift_step is not None and len(final_window) == STABLE_STEPS
        and final_window[0]["step"] > lift_step
        and all(row["receiver_contact"] and _steady(row) and _clear(row)
                and _planar_distance(row["position_m"], receiver) <= RECEIVER_TOLERANCE_M
                for row in final_window)
    )
    return {"pickup_start_step": pickup_start, "lift_step": lift_step, "placed_and_clear": placement}


def evaluate(initial: dict, final: dict, result: dict, *, goal: str) -> dict:
    """Score native state, using public milestones only to locate phase boundaries."""
    _require(goal in WORKORDERS, f"Unknown alignment goal: {goal}")
    samples, contacts = _read_native(initial, final)
    diagnostics = result.get("policy_diagnostics") or {}
    steps = len(samples) - 1
    commands = _resolve_commands(diagnostics, steps)
    onset = next((item for item in contacts if item["step"] > 0 and item["contact"]), None)
    first_contact = _contact_command(onset, commands)
    handoffs = _handoff_steps(diagnostics, steps)
    pickup_start = next((command["begin_step"] for command in commands if command["role"] == "pickup"), steps)
    alignment_contact = bool(first_contact and first_contact["command"]
                             and first_contact["command"]["role"] in ALIGNMENT_ROLES)
    eligible = [step for step in handoffs if alignment_contact and first_contact["step"] < step <= pickup_start]
    common = _local_effect(samples, eligible[0], final, goal) if eligible else None
    handoff = _local_effect(samples, eligible[-1], final, goal) if eligible else None
    successor = _successor(samples, commands, handoff, final["receiver_m"])
    terminal = _local_effect(samples, steps, final, goal) if goal == SOURCE_GOAL else None
    physical_violations = final["violation_events"]
    reached = handoff is not None and handoff["qualified"]
    if physical_violations:
        reason = "physical_violation"
    elif not alignment_contact:
        reason = "alignment_contact_unverified"
    elif not reached:
        reason = "alignment_handoff_incomplete"
    elif goal == SOURCE_GOAL and not terminal["qualified"]:
        reason = "source_terminal_incomplete"
    elif goal != SOURCE_GOAL and not successor["placed_and_clear"]:
        reason = "receiver_delivery_incomplete"
    else:
        reason = None
    return {
        "scoring_version": final["scoring_version"], "success": reason is None, "failure_reason": reason,
        "steps": steps, "physical_violations": physical_violations,
        "actual_first_contact": first_contact, "native_effect": common, "native_handoff": handoff,
        "successor": successor, "source_terminal": terminal,
    }


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _native_actions(run: Path, expected: int) -> dict[int, dict]:
    actions = {}
    with (run / "episode/steps.jsonl").open(encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            step = row["step_index"]
            if row["ok"]:
                _require(step == len(actions) + 1 and row["action"] is not None,
                         "Native action trace has a missing or duplicate successful control")
                actions[step] = row["action"]
            else:
                _require(step == len(actions), "Invalid native failed control index")
            _require(math.isclose(row["simulator_time_s"], step / CONTROL_HZ, abs_tol=1e-6),
                     "Native control trace clock differs from the scoring clock")
    _require(len(actions) == expected, "Native control trace does not cover the entire request")
    return actions


def _archived_readout(frames, runtime: dict, phase: str) -> dict | None:
    if phase not in runtime:
        return None
    observation = runtime[phase]
    available = observation["timestamp_s"]
    camera = observation["cameras"][CAMERA]
    stamp = camera["timestamp_s"]
    _require(_finite(stamp) and _finite(available) and stamp <= available + 1e-6,
             f"Invalid public camera or availability time at {phase}")
    prefix = f"{phase}_{CAMERA}"
    _require(frames is not None and all(f"{prefix}_{key}" in frames for key in (
        "rgb", "depth_m", "intrinsics", "pose",
    )), f"Missing calibrated RGB-D evidence at {phase}")
    intrinsics = frames[f"{prefix}_intrinsics"]
    _require(np.array_equal(intrinsics, camera["intrinsics"]), f"Public calibration differs at {phase}")
    readout = read_camera(
        frames[f"{prefix}_rgb"], frames[f"{prefix}_depth_m"], intrinsics,
        frames[f"{prefix}_pose"], frame=observation["robot_state"]["base_frame"], timestamp_s=available,
    )
    step = round(available * CONTROL_HZ)
    _require(math.isclose(available, step / CONTROL_HZ, abs_tol=1e-6), f"Off-grid public time at {phase}")
    return {**readout, "camera_timestamp_s": stamp, "availability_s": available, "step": step}


def _check_readout(recorded: dict, replayed: dict, phase: str) -> None:
    for field in ("valid", "context", "frame", "position_error_m", "yaw_error_rad", "center_m", "datum_m"):
        old, new = recorded.get(field), replayed.get(field)
        if isinstance(new, (list, tuple)) and isinstance(old, (list, tuple)):
            matches = bool(np.allclose(old, new, rtol=0, atol=1e-8))
        elif _finite(new) and _finite(old):
            matches = math.isclose(old, new, rel_tol=0, abs_tol=1e-8)
        else:
            matches = old == new
        _require(matches, f"Archived public {phase} differs from runtime readout for {field}")


def _public_evidence(run: Path, pair: dict, runtime: dict, native: dict) -> dict:
    diagnostics = runtime.get("policy_diagnostics") or {}
    entry_name = pair.get("public_entry_frames")
    phases = ("before_q", "after_stroke", "after_alignment")
    if entry_name is not None:
        _require(entry_name == "episode/public-entry.npz", "Unexpected alignment RGB-D evidence location")
        with np.load(run / entry_name, allow_pickle=False) as frames:
            before, after, final = (_archived_readout(frames, runtime, phase) for phase in phases)
    else:
        before, after, final = (_archived_readout(None, runtime, phase) for phase in phases)
    decision = diagnostics.get("decision")
    handoffs = diagnostics.get("handoffs", [])
    handoff = diagnostics.get("handoff")
    common = handoffs[0] if handoffs else handoff
    for phase, replayed, source in (
        ("decision", before, decision), ("common handoff", after, common), ("final alignment", final, handoff),
    ):
        if replayed is not None and source is not None:
            if source.get("readout") is not None:
                _check_readout(source["readout"], replayed, phase)
            if phase != "decision":
                _require(source["step"] == replayed["step"], f"Published {phase} is bound to a different image")
    first_contact = native["actual_first_contact"]
    first_window = next((command for command in diagnostics.get("commands", [])
                         if command["role"] in ALIGNMENT_ROLES), None)
    decision_step = decision.get("step") if decision is not None else None
    if decision_step is not None:
        _require(type(decision_step) is int and 0 <= decision_step <= native["steps"],
                 "Public decision step does not occur in this run")
    commitment = first_window["begin_step"] if first_window else None
    timely = bool(before and before["valid"] and decision_step is not None and commitment is not None
                  and before["step"] <= decision_step <= commitment
                  and (first_contact is None or commitment < first_contact["step"]))
    return {
        "decision": decision, "entry_readout": before, "handoff_readout": after,
        "final_alignment_readout": final if final is not None else after,
        "commitment_step": commitment, "timely": timely,
        "measurement_error": _measurement_error(after, native["native_effect"]),
        "final_alignment_measurement_error": _measurement_error(
            final if final is not None else after, native["native_handoff"],
        ),
    }


def _measurement_error(readout: dict | None, native: dict | None) -> dict | None:
    if not readout or not readout["valid"] or not native or readout["step"] != native["step"]:
        return None
    return {
        "position_m": abs(readout["position_error_m"] - native["position_error_m"]),
        "yaw_rad": abs(_yaw_error(readout["yaw_error_rad"], native["yaw_error_rad"])),
    }


def _learning_effect(receipt: dict, runtime: dict, native: dict, public: dict) -> dict:
    diagnostics = runtime.get("policy_diagnostics") or {}
    sampling = receipt.get("sampling") or {}
    decision = public["decision"] or {}
    before, after = public["entry_readout"], public["handoff_readout"]
    first_contact, local = native["actual_first_contact"], native["native_effect"]
    handoffs = diagnostics.get("handoffs", [])
    handoff = handoffs[0] if handoffs else diagnostics.get("handoff") or {}
    action = first_contact.get("action") if first_contact else None
    planned = decision.get("candidate", receipt["u"])
    if local is None:
        status = "not_reached" if public["commitment_step"] is None else "action_failed"
    elif not after or not after["valid"] or after["step"] != local["step"]:
        status = "missing_read"
    else:
        status = "observed"
    if status == "observed":
        position = after["position_error_m"]
        yaw = after["yaw_error_rad"]
        stable = handoff.get("stable") is True
        clear = handoff.get("clear") is True
    else:
        position = yaw = stable = clear = None
    start = decision.get("step", public["commitment_step"])
    cost = None if start is None else (local["step"] if local else native["steps"]) - start
    context = before["context"] if before and before["valid"] else sampling.get("context", receipt["condition"])
    return {
        "run_id": receipt["run_id"],
        "layout_id": sampling.get("layout_id", f"{receipt['condition']}:{receipt['seed']}"),
        "pair_id": sampling.get("pair_id", f"{receipt['partition']}:{receipt['seed']}:{receipt['goal']}"),
        "action": action or planned, "actual_action": action, "context": context, "status": status,
        "position_error_m": position, "yaw_error_rad": yaw, "stable": stable, "clear": clear,
        "connected": (stable and clear and after["grasp_ready"]) if stable is not None else None,
        "cost_steps": cost,
        "source_compliant": receipt["goal"] == SOURCE_GOAL and receipt["task_success"] is True,
    }


def score(run: Path, pair: dict, receipt: dict) -> dict:
    """Apply the frozen host scorer to a verified native comparison endpoint."""
    runtime = _json(run / "source/program-result.json").get("result")
    runtime = runtime if isinstance(runtime, dict) else {}
    host = pair["host_evaluation"]
    native = evaluate(host["initial"], host["final"], runtime, goal=receipt["goal"])
    _require(native["steps"] == receipt["steps_executed"], "Native trace does not cover the receipt steps")
    _require(native["success"] is host["endpoint_success"], "Recomputed host endpoint differs from the receipt")
    native_success = native["success"] and receipt["program_ok"] is True and not receipt["constraints"]
    _require(native_success is receipt["task_success"], "Recomputed complete task outcome differs from the receipt")
    actions = _native_actions(run, native["steps"])
    public = _public_evidence(run, pair, runtime, native)
    first_contact = native["actual_first_contact"]
    if first_contact is not None:
        first_contact["native_control"] = actions[first_contact["step"]]
    return {
        **native, "success": native_success,
        "failure_reason": None if native_success else receipt.get("failure_reason") or native["failure_reason"],
        "public_information": public,
        "effect": _learning_effect(receipt, runtime, native, public),
    }
