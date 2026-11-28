"""Versioned docking orders on the eccentric beam's common Panda scene."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

from robosuite.controllers import load_controller_config

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo import eccentric_task as beam
from geoevo.eccentric_directional_score import (
    DOCK_CENTER_X_M,
    DOCK_SIDE_X_M,
    DOCK_Y_M,
    DOCK_Z_M,
    GOAL_SIDES,
    SOURCE,
    project,
    score,
)
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.m3_supplement import read
from geoevo.workorder import PublicWorkOrderAdapter, bind_workorder, make_workorder

VERSION = "eccentric-docking-v1"
REVISED_VERSION = "eccentric-docking-v2"
WORKER_MODULE = "geoevo.eccentric_directional"
CONDITIONS = beam.CONDITIONS
MAX_STEPS = 1100
TIMEOUT_S = 210
TASK = replace(beam.TASK, task_name="eccentric_docking")


def public_workorder(goal):
    if goal not in (*GOAL_SIDES, SOURCE):
        raise ValueError("Unknown eccentric docking work order")
    side = GOAL_SIDES.get(goal, 0)
    direction = {-1: "the negative X side", 1: "the positive X side", 0: "either side"}[side]
    return make_workorder(
        WORKER_MODULE, goal,
        objects={"payload": "grey beam with red and green tips", "receiver": "blue pad"},
        reference={"frame": "robot_base", "origin": "receiver_center", "units": "m"},
        targets=[{"kind": "loaded_docking", "side_x": side, "stage_abs_x_min_m": DOCK_SIDE_X_M,
                  "station_abs_y_max_m": DOCK_Y_M, "center_abs_x_max_m": DOCK_CENTER_X_M,
                  "beam_height_above_pad_min_m": DOCK_Z_M},
                 {"kind": "place_flat_centered", "xy_tolerance_m": list(beam.PLACEMENT_XY_M),
                  "tilt_tolerance_rad": beam.PLACEMENT_PITCH_RAD}],
        limits=[{"kind": "source_putback_allowed"}, {"kind": "no_drop_or_work_area_exit"}],
        stability={"ticks": beam.PLACEMENT_TICKS, "linear_speed_max_mps": beam.PLACEMENT_SPEED_MPS},
        successor={"stages": ["bilateral_lift", "loaded_docking", "stable_placement", "release", "clear"]},
        clearance=[{"kind": "raise_empty_hand", "height_above_pad_min_m": beam.CLEAR_Z_M - beam.PAD_Z_M}],
        instruction=(
            f"Deliver the marked beam to the blue pad through {direction}. While holding it above the pad, "
            f"stage the beam at least {DOCK_SIDE_X_M:.3f} m to that side and move it laterally into the "
            "center of the station while remaining in the docking strip. Lower only after entering the "
            "center from that lane. Put the beam flat and centered on the pad, release it and raise the empty hand."
        ),
        source=VERSION,
    )


class DockingEnvironment(beam.EccentricPickPlace):
    def endpoint(self):
        endpoint = super().endpoint()
        # Episode entry and exit must describe different points in the same trace.
        return {**endpoint, "samples": list(endpoint["samples"]), "contact_events": list(self.events),
                "physical_violations": dict(self.violations)}


class DockingAdapter(PublicWorkOrderAdapter, RobosuiteAdapter):
    pass


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, public_workorder=None):
    order = bind_workorder(WORKER_MODULE, goal, public_workorder)
    if condition not in CONDITIONS or invalid_sensor:
        raise ValueError("Unknown eccentric docking assignment")
    metadata = replace(TASK, language=order["instruction"])

    def make_environment(task):
        return DockingEnvironment(
            condition=condition, seed=seed, robots=task.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=task.camera_names, camera_heights=beam.CAMERA_SIZE, camera_widths=beam.CAMERA_SIZE,
            camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return DockingAdapter(
        registry=RobosuiteTaskRegistry((metadata,)), env_factory=make_environment, run_observer=recorder,
        camera_height=beam.CAMERA_SIZE, camera_width=beam.CAMERA_SIZE, horizon=max_steps, public_workorder=order,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest.from_dict(read(args.output_root / "request.json"))
    if request.version not in (VERSION, REVISED_VERSION) or request.workorder is None:
        raise ValueError("The docking worker requires its versioned structured work order")
    order = bind_workorder(WORKER_MODULE, request.goal, request.workorder)
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        public_workorder=order, save_public_entry=True,
        save_public_stages=("before_q", "after_stroke", "route_decision", "docking_stage", "after_u"),
        host_constraint_events=beam.host_constraints,
        host_evaluate=lambda initial, final, _result: score(initial, final, request.goal),
        host_project=project if request.version == REVISED_VERSION else None,
    )


if __name__ == "__main__":
    main()
