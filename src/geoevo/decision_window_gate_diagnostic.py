"""Shared gate-control correction after the first panel's blocked approaches."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

from robosuite.controllers import load_controller_config

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo import decision_window_gate_policy as baseline
from geoevo.decision_window_gate_task import (
    CAMERA_SIZE,
    CONDITIONS,
    GOAL,
    MAX_STEPS,
    PUBLIC_SNAPSHOTS,
    TASK,
    TIMEOUT_S,
    DecisionWindowDiversionGate,
    host_constraints,
)
from geoevo.experiments import ExperimentRequest, execute_episode

__all__ = ("GOAL", "MAX_STEPS", "TIMEOUT_S", "make_adapter", "source_for")

VERSION = "diversion-gate-v2-approach"
WORKER_MODULE = "geoevo.decision_window_gate_diagnostic"
APPROACH_SHIFT_M = .070


def shift_interfaces(model):
    root = model.worldbody.find("./body[@name='diversion_fixture']")
    # The prior near approach at base X=.39 m blocked descent. Move only the
    # contact interfaces into the demonstrated .45 m approach corridor.
    for tag, name in (
        ("body", "gate_handle"), ("body", "release_handle"),
        ("geom", "gate_base"), ("geom", "gate_base_visual"),
        ("geom", "release_base"), ("geom", "release_base_visual"),
    ):
        element = root.find(f"./{tag}[@name='{name}']")
        x, y, z = map(float, element.get("pos").split())
        element.set("pos", f"{x + APPROACH_SHIFT_M} {y} {z}")


class ReachableHandleDiversionGate(DecisionWindowDiversionGate):
    def _load_model(self):
        super()._load_model()
        shift_interfaces(self.model)


_PUSH = '''
def push(report, name, displacement, phase):
    origin = report["origins"][name]
    current = visible(get_observation("agentview"), name)
    if current is None:
        fail(report, phase + "_binding", name + "_unobserved")
        return None, None
    x, y, top = current
    target = origin[0] + displacement
    direction = 1 if target >= x else -1
    near = x - direction * 0.060
    high = top + 0.113
    contact_z = top - 0.023
    if waypoint(report, phase + "_stage", (near, y, high), max_steps=55) is None:
        return None, None
    if waypoint(report, phase + "_engage", (near, y, contact_z), max_steps=55) is None:
        return None, None
    loaded = waypoint(
        report, phase + "_push", (target - direction * 0.012, y, contact_z),
        contact=True, max_steps=52,
    )
    if loaded is None:
        return None, None
    # Lift directly from the measured position before traversing away. The v1
    # low return path could push a slide in the opposite direction.
    hand = hand_xyz(loaded)
    lifted = waypoint(report, phase + "_lift", (hand[0], hand[1], high), max_steps=38)
    if lifted is None:
        return loaded, None
    away = 0.080 if name == "handle" else -0.080
    clear = waypoint(report, phase + "_clear", (near, y + away, high), max_steps=35)
    if clear is None:
        return loaded, None
    readings = report["policy_diagnostics"].setdefault("push_readouts", [])
    readings.append({
        "phase": phase, "direction": direction, "requested_slide_displacement_m": displacement,
        "load_s": loaded.timestamp_s, "clear_s": clear.timestamp_s,
        "loaded_chute_y_delta_m": chute_response(report, loaded),
        "clear_chute_y_delta_m": chute_response(report, clear),
        "loaded_handle_m": visible(loaded, name), "clear_handle_m": visible(clear, name),
    })
    mark(report, phase + "_loaded", loaded)
    mark(report, phase + "_withdrawn", clear)
    return loaded, clear
'''


def source_for(q, u, **kwargs):
    source = baseline.source_for(q, u, **kwargs)
    start = source.index("def push(")
    end = source.index("def gate_motion(", start)
    return source[:start] + _PUSH + "\n\n" + source[end:]


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown diversion gate assignment")

    def make_environment(metadata):
        return ReachableHandleDiversionGate(
            condition=condition, seed=seed, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE, camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return RobosuiteAdapter(
        registry=RobosuiteTaskRegistry((TASK,)), env_factory=make_environment, run_observer=recorder,
        camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE, horizon=max_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
    snapshots = PUBLIC_SNAPSHOTS + tuple(
        f"{prefix}_{phase}"
        for prefix in ("inline", "control_first", "control_redirect", "release")
        for phase in ("loaded", "withdrawn")
        if (prefix, phase) != ("inline", "loaded")
    )
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=snapshots, host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
