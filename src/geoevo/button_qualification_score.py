"""Score actual button travel and align the public decisions with native actions."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np

from geoevo import decision_window_b3_score as v6
from geoevo.button_qualification_policy import (
    CAMERAS,
    PUBLIC_PROXY,
    SIDE_CAMERA,
    SIDE_CAP,
    STOP_CAMERAS,
    STOP_PROXY,
    proxy_travel,
    side_cap_bottom,
)
from geoevo.decision_window_b3 import _jsonl
from geoevo.m3_bounded_button import RELEASE_TRAVEL_M
from geoevo.m3_supplement import read

VERSION = "button-qualification-integrated-v1"
STOP_VERSION = "button-public-stop-timeline-v1"
STIFFNESS = {"button-low": 90.0, "button-high": 1600.0}
# Meter-scale depth is stored as float64, but the original 128 px public view
# contributes a separate conservative 0.5 mm quantization term per difference.
RESOLUTION_M = 0.0005
# At the far edge of the registered side camera's view, one row represents
# under 0.75 mm. A difference of two independently quantized heights uses
# up to one full row of vertical uncertainty.
SIDE_CAP_RESOLUTION_M = 0.00075
DECISIONS = {"prepress", "press", "rebind", "legacy-shallow"}


def score(native, controls, steps, old, *, condition, button_position) -> dict:
    """Reuse the original continuity and trajectory projection after checking stiffness."""
    expected = STIFFNESS[condition]
    if native["model"]["button_stiffness_n_per_m"] != expected:
        raise ValueError("Button spring differs from the registered dual-stiffness condition")
    # The frozen v6 verifier binds only the hard spring. Its trajectory and old
    # endpoint verification are stiffness-independent after our model check.
    comparable = {**native, "model": {**native["model"], "button_stiffness_n_per_m": 1600.0}}
    result = v6.score(comparable, controls, steps, old, button_position=button_position)
    opened = result["first_open"]
    first_loaded_after_open = None
    first_slider_contact = None
    for control in controls:
        for index, integration in enumerate(control["integrations"], 1):
            t0, _, slider, _, _, _, slider_contact, _, normal, _ = integration
            event = {"step": control["step"], "substep": index, "time_s": t0}
            if slider_contact and first_slider_contact is None:
                first_slider_contact = event
            if (first_loaded_after_open is None and opened and t0 > opened["time_s"]
                    and slider >= v6.OPEN_M and normal > 0.0):
                first_loaded_after_open = event
    released = not native["final"]["button_contact"] and abs(
        result["terminal_button_travel_m"]
    ) <= RELEASE_TRAVEL_M
    success = bool(result["new_endpoint_success"] and released and first_slider_contact and first_loaded_after_open)
    if result["first_overtravel"]:
        failure = "button_travel_gt_15mm"
    elif not opened or not first_slider_contact or native["final"]["slider_travel_m"] < v6.OPEN_M:
        failure = "slider_not_open_or_not_contacted"
    elif not result["first_9mm"]:
        failure = "no_9mm_loaded_press_after_open"
    elif not released or not result["terminal_clear"]:
        failure = "button_not_released_or_hand_not_clear"
    else:
        failure = None
    return {
        **result, "version": VERSION, "button_stiffness_n_per_m": expected,
        "first_slider_contact": first_slider_contact, "first_loaded_after_open": first_loaded_after_open,
        "terminal_released": released, "success": success, "failure_reason": failure,
    }


def _calls(run: Path) -> list[dict]:
    events = [event for event in _jsonl(run / "trace/events.jsonl")
              if event["category"] == "program" and event["parent_id"] is None]
    directories = sorted((run / "trace/calls").iterdir())
    if len(events) != 2 * len(directories):
        raise ValueError("Tool call records do not have matched submission and return spans")
    calls = []
    for index, (path, start, end) in enumerate(zip(directories, events[::2], events[1::2], strict=True), 1):
        if (start["event"] != "span_start" or end["event"] != "span_end"
                or start["span_id"] != end["span_id"] or start["name"] != end["name"]
                or not path.name.endswith(start["name"].replace("_", "-"))):
            raise ValueError("Tool span and call artifact identities differ")
        calls.append({"index": index, "path": path, "tool": start["name"], "start": start, "end": end,
                      "input": read(path / "input.json")})
    return calls


def _legacy_samples(calls: list[dict], diagnostics: dict) -> list[tuple[dict, dict]]:
    if "first_press_visible_travel_m" not in diagnostics:
        return []
    call = next(call for call in reversed(calls) if call["tool"] == "get_observation"
                and call["input"]["args"] == ["buttonview"])
    output = read(call["path"] / "output.json")
    time_s = output["cameras"]["buttonview"]["timestamp_s"]
    pose = output["robot_state"]["end_effector_poses"]["primary"]
    reading = diagnostics["first_press_visible_travel_m"]
    return [(call, {"phase": "legacy-shallow", "sample_sim_s": time_s, "estimate_m": reading,
                    "selected_camera": "buttonview" if reading is not None else None,
                    "hand_m": pose["position"]["$array_inline"],
                    "p_m": diagnostics["button_target_m"][2] - pose["position"]["$array_inline"][2],
                    "next": "press" if reading is None or reading < .010 else "release"})]


def _event(call: dict, boundary: str) -> dict:
    event = call[boundary]
    return {"call": call["index"], "tool": call["tool"], "order": event["event_index"],
            "sim_s": event["simulator_time_s"], "wall_utc": event["timestamp"]}


def _consumption(call: dict, records: list[dict], controls: list[dict]) -> tuple[dict, list]:
    begin = round(call["start"]["simulator_time_s"] / v6.CONTROL_S)
    end = round(call["end"]["simulator_time_s"] / v6.CONTROL_S)
    if begin == end:
        return None, []
    if not 0 <= begin < end <= len(records) == len(controls):
        raise ValueError("Motion interval falls outside the native control trace")
    expected = call["input"]["args"][0]
    first = records[begin]
    actual = first["action"]["arms"]["primary"]["target"]["$array_inline"]
    if first["step_index"] != begin + 1 or actual != expected:
        raise ValueError("Submitted joint goal differs from the first actual command")
    integrations = [row for control in controls[begin:end] for row in control["integrations"]]
    return {"step": begin + 1, "substep": 1, "sim_s": integrations[0][0], "joints_rad": actual}, integrations


def _brake(integrations: list, sample_travel: float) -> dict | None:
    if not integrations:
        return None
    # Use every integrator position through the release/retreat command, including
    # cached travel before the first control tick and any rebound before it returns.
    peak = max(sample_travel, *(row[5] for row in integrations))
    last_down = max((index for index, row in enumerate(integrations)
                     if row[5] > row[3] + 1e-7 or
                     (index > 0 and row[9] < integrations[index - 1][9] - 1e-6)), default=-1)
    if last_down == len(integrations) - 1:
        return None
    return {"sim_s": integrations[last_down + 1][0], "positive_extra_m": peak - sample_travel}


def _verify_proxy(sample: dict, observation: dict, diagnostics: dict, camera_time: float) -> float:
    state = observation["robot_state"]
    sampled = state["timestamp_s"]
    velocity = state["joint_velocities"]["primary"]["$array_inline"][1]
    synchronized = v6._clock(sampled, camera_time)
    expected_p = diagnostics["button_target_m"][2] - sample["hand_m"][2]
    p_m = sample["p_m"]
    velocity = velocity if synchronized else None
    estimate = proxy_travel(p_m, sample["command_depth_m"], velocity)
    if ((p_m is not None and p_m != expected_p) or velocity != sample["joint2_velocity_rad_s"]
            or estimate != sample["estimate_m"] or sample["selected_camera"] is not None):
        raise ValueError("Proxy differs from its frozen same-frame hand state and press depth")
    return sampled


def _verify_stop_sample(sample, observation, estimator, frames, prefix, anchor, diagnostics):
    state = observation["robot_state"]
    sampled = state["timestamp_s"]
    synchronized = all(v6._clock(sampled, camera["timestamp_s"]) for camera in observation["cameras"].values())
    edge, width = side_cap_bottom(*(frames[f"{prefix}_{name}"]
                                    for name in ("rgb", "depth_m", "intrinsics", "pose")))
    estimate, selected = None, None
    if sample["phase"] in ("press", "press-repeat"):
        velocity = state["joint_velocities"]["primary"]["$array_inline"][1] if synchronized else None
        expected_p = diagnostics["button_target_m"][2] - sample["hand_m"][2]
        if (sample.get("estimate_source") != estimator
                or sample["joint2_velocity_rad_s"] != velocity
                or sample["p_m"] not in (None, expected_p)):
            raise ValueError("Contact sample differs from its frozen public inputs")
        if estimator == SIDE_CAP and synchronized and edge is not None and anchor is not None:
            estimate, selected = max(0.0, anchor - edge), SIDE_CAMERA
        elif estimator == STOP_PROXY:
            estimate = proxy_travel(sample["p_m"], sample["command_depth_m"], velocity)
    if (sample["side_edge_z_m"], sample["side_edge_columns"], sample["side_reference_z_m"],
            sample["estimate_m"], sample["selected_camera"]) != (edge, width, anchor, estimate, selected):
        raise ValueError("Public side-edge readback differs from the archived RGB-D and camera projection")
    if sample["phase"] == "reference" and synchronized:
        anchor = edge
    return sampled, anchor, synchronized


def _stop_action(call, controls, consumption, sample_step, travel, sample_hand_z):
    """Bind a release decision to the consumed clearing action and its native arrest."""
    if not consumption or call["input"]["kwargs"].get("max_steps") != 112:
        return None
    returned = _event(call, "end")
    finish = round(returned["sim_s"] / v6.CONTROL_S)
    # Include every integration after sampling, even when queued motion started
    # before the release was consumed. Use native time to associate every stage.
    segment = [row for control in controls[sample_step:finish] for row in control["integrations"]]
    arrest = _brake(segment, travel)
    if (not arrest or not segment or segment[-1][7] or
            segment[-1][9] <= sample_hand_z or arrest["sim_s"] < consumption["sim_s"] - 1e-8):
        return None
    stop = next((record for record in segment if v6._clock(record[0], arrest["sim_s"])), None)
    return {"kind": "lift_clear", "return": returned, "effective": arrest,
            "native_travel_at_effective_m": stop[3], "native_contact_at_effective": stop[7],
            "release_final_contact": segment[-1][7], "release_final_hand_z_m": segment[-1][9]}


def timing(run: Path, pair: dict, controls: list[dict], *, stop_estimator=None,
           retains_side_reference=False) -> list[dict]:
    """Recover sample, availability, submission, consumption and effective brake."""
    with ExitStack() as stack:
        frames = (stack.enter_context(np.load(run / pair["public_entry_frames"], allow_pickle=False))
                  if stop_estimator and "button_samples" in (pair["public_policy_diagnostics"] or {}) else None)
        return _timing(run, pair, controls, stop_estimator, frames, retains_side_reference)


def _timing(run, pair, controls, stop_estimator, frames, retains_side_reference):
    calls = _calls(run)
    diagnostics = pair["public_policy_diagnostics"] or {}
    if "button_samples" in diagnostics:
        camera_set = STOP_CAMERAS if stop_estimator else CAMERAS
        samples = [(call, sample) for call, sample in zip(
            (call for call in calls if call["tool"] == "get_observation"
             and call["input"]["args"] == [list(camera_set)]), diagnostics["button_samples"], strict=True,
        )]
    else:
        samples = _legacy_samples(calls, diagnostics)
    stages = _jsonl(run / "episode/steps.jsonl")
    times = {item["step"]: item["integrations"][-1] for item in controls}
    rows = []
    anchor = None
    for sample_number, (call, sample) in enumerate(samples):
        observation = read(call["path"] / "output.json")
        view = sample["selected_camera"] or "buttonview"
        sampled = observation["cameras"][view]["timestamp_s"]
        if stop_estimator:
            # The original batch-six prototype stored the rest edge in the
            # seed dictionary, then returned a different binding dictionary.
            # Keep its actual missing estimate while replaying the stored pixels.
            reference = anchor if retains_side_reference or sample["phase"] == "reference-repeat" else None
            sampled, observed_anchor, synchronized = _verify_stop_sample(
                sample, observation, stop_estimator, frames,
                f"button_sample_{sample_number}_{SIDE_CAMERA}", reference, diagnostics,
            )
            if sample["phase"] == "reference":
                anchor = observed_anchor
        elif sample.get("estimate_source") == PUBLIC_PROXY:
            sampled = _verify_proxy(sample, observation, diagnostics, sampled)
        available = _event(call, "end")
        acquisition = _event(call, "start")
        index = round(sampled / v6.CONTROL_S)
        if (not v6._clock(sample["sample_sim_s"], sampled) or not v6._clock(sampled, times[index][1])
                or sampled > available["sim_s"] + 1e-8 or not available["wall_utc"]
                or observation["robot_state"]["end_effector_poses"]["primary"]["frame"] != "robot0_base"
                or list(sample["hand_m"]) != observation["robot_state"]["end_effector_poses"]["primary"]["position"]["$array_inline"]):
            raise ValueError("Public sample does not bind to the matching native clock and frame")
        next_call = next((item for item in calls[call["index"]:] if item["tool"] == "move_to_joints"), None)
        submission, consumption, stop = None, None, None
        native_travel = times[index][5]
        if next_call is not None and sample.get("next"):
            submission = _event(next_call, "start")
            consumption, segment = _consumption(next_call, stages, controls)
            # A downward continuation deliberately changes displacement. The
            # release/retreat observations independently measure braking lag.
            if sample["next"].startswith(("release", "rebind")):
                stop = _brake(segment, native_travel)
        ready = bool(submission and consumption and acquisition["order"] < available["order"] < submission["order"]
                     and sampled <= available["sim_s"] + 1e-8
                     and available["sim_s"] <= consumption["sim_s"] + 1e-8)
        row = {**sample, "frame": "robot0_base", "metrology_call": call["path"].name,
               "sampling": acquisition, "available": available, "submission": submission,
               "consumption": consumption, "downward_stop": stop, "ready_before_motion": ready,
               "native_travel_m": native_travel, "native_button_touch": times[index][7]}
        if stop_estimator:
            action = (_stop_action(next_call, controls, consumption, index, native_travel, times[index][9])
                      if ready and sample.get("next", "").startswith("release") else None)
            row.update(stop_action=action, downward_stop=action["effective"] if action else stop)
            if sample["phase"] in ("press", "press-repeat"):
                edge = sample["side_edge_z_m"]
                shadow = max(0., anchor - edge) if synchronized and edge is not None and anchor is not None else None
                row.update(side_reference_binding_lost=anchor is not None and reference is None,
                           counterfactual_side_estimate_m=shadow if not retains_side_reference else None)
        rows.append(row)
    return rows


def calibration_envelope(rows: list[dict], *, stop_estimator=None) -> dict:
    """Take worst error, repeated-read span, and residual travel across the fixed panel."""
    selected_samples = [(item, sample) for item in rows for sample in item.get("timing", [])
                        if sample["phase"] in DECISIONS]
    valid = [(item, sample) for item, sample in selected_samples
             if sample["estimate_m"] is not None and sample["ready_before_motion"]]
    errors = [abs(sample["estimate_m"] - sample["native_travel_m"]) for _, sample in valid]
    repeats = defaultdict(list)
    for item in rows:
        for sample in item.get("timing", []):
            if sample.get("estimate_m") is not None:
                repeats[item["slot"], sample["sample_sim_s"], sample["selected_camera"]].append(sample["estimate_m"])
    spans = [max(values) - min(values) for values in repeats.values() if len(values) > 1]
    stops = [(item, sample) for item, sample in selected_samples
             if sample["ready_before_motion"] and sample["downward_stop"] is not None]
    resolution = SIDE_CAP_RESOLUTION_M if stop_estimator == SIDE_CAP else RESOLUTION_M
    e = max(*errors, *spans, resolution) if errors else None
    b = max((sample["downward_stop"]["positive_extra_m"] for _, sample in stops), default=None)
    margin = 2 * e + b if e is not None and b is not None else None
    stop_cases = {item["slot"] for item, _ in stops}
    visible_cases = {item["slot"] for item, sample in valid
                     if sample["native_button_touch"] and sample["phase"] == "press"}
    window = [(item["slot"], sample["metrology_call"]) for item, sample in valid
              if e is not None and b is not None and sample["native_button_touch"]
              and sample["estimate_m"] - e >= v6.PRESS_M and sample["estimate_m"] + e + b <= v6.LIMIT_M]
    valid_count = len(valid)
    proxy = any(sample.get("estimate_source") == PUBLIC_PROXY for _, sample in selected_samples)
    actual_stop_windows = []
    if proxy:
        actual_stop_windows = [
            (item["slot"], sample["metrology_call"]) for item, sample in stops
            if sample.get("estimate_source") == PUBLIC_PROXY and item["status"] == "compliant"
            and (item["slot"], sample["metrology_call"]) in window and sample["next"] == "release"
        ]
    if stop_estimator:
        actual_stop_windows = [
            (item["slot"], sample["metrology_call"]) for item, sample in stops
            if sample.get("estimate_source") == stop_estimator and item["status"] == "compliant"
            and (item["slot"], sample["metrology_call"]) in window and sample["next"] == "release"
            and sample.get("stop_action")
        ]
    passed = bool(margin is not None and math.isfinite(margin) and margin < v6.LIMIT_M - v6.PRESS_M
                  and len(stop_cases) == len(visible_cases) == len(rows) and window
                  and (not proxy or actual_stop_windows))
    result = {"status": "passed" if passed else "failed", "sampled_decisions": len(selected_samples),
            "timely_visible_decisions": valid_count, "e_m": e, "b_m": b, "two_e_plus_b_m": margin,
            "same_time_visual_repeat_spans_m": spans, "quantization_term_m": resolution,
            "cases_with_visible_contact": sorted(visible_cases), "cases_with_measured_stop": sorted(stop_cases),
            "usable_window_samples": window}
    if proxy:
        result.update(
            estimate_source=PUBLIC_PROXY,
            timely_proxy_decisions=sum(sample.get("estimate_source") == PUBLIC_PROXY for _, sample in valid),
            contact_decisions=sum(sample["native_button_touch"] for _, sample in selected_samples),
            action_linked_stop_windows=actual_stop_windows,
        )
    if stop_estimator:
        linked_cases = {slot for slot, _ in actual_stop_windows}
        passed = passed and len(linked_cases) == len(rows)
        result.update(status="passed" if passed else "failed", timeline_version=STOP_VERSION,
                      estimate_source=stop_estimator, action_linked_stop_windows=actual_stop_windows)
    return result
