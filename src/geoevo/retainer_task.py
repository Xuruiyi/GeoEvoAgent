"""Robosuite load-bearing sliding tray followed by physical pick and place."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import random
from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.retainer_policy import (
    INITIAL_QS,
    INITIAL_US,
    PUBLIC_API,
    SHARED_FREE_SOURCE,
    compile_free,
    compile_route,
    public_helpers,
)
from geoevo.robosuite_bridge import CAMERA, CAMERA_SIZE, TABLE_OFFSET, TABLE_SIZE
from geoevo.workorder import PublicWorkOrderAdapter, bind_workorder, make_workorder

__all__ = (
    "INITIAL_QS", "INITIAL_US", "PUBLIC_API", "SHARED_FREE_SOURCE",
    "compile_free", "compile_route", "public_helpers",
)

VERSION = "sliding-retainer-pick-place-v1"
WORKER_MODULE = "geoevo.retainer_task"
QUALIFICATION_MODULE = "geoevo.retainer_report"
GOAL = "unload_carrier_pick_place"
MAX_STEPS = 1100
TIMEOUT_S = 210
CONDITIONS = ("retained", "returning")
PASSIVE_SETTINGS = {"retained": (0.0, 4.5), "returning": (48.0, 0.12)}
CONSTRAINTS = (
    "payload_displaced_before_pick", "carrier_overtravel", "payload_carried_before_unload",
)
OPEN_TRAVEL = 0.060
MAX_TRAVEL = 0.105
PAYLOAD_LIFT_Z = 0.90
CLEAR_HAND_Z = 0.995
PLACEMENT_XY_TOLERANCE = 0.023
DECK_Z = 0.812
PAYLOAD_HALF = 0.020
TASK = RobosuiteTaskMetadata(
    task_name="retainer_pick_and_place",
    environment="SlidingRetainerPickPlace",
    language=(
        "From the closed position, push the red tab to open the payload carrier by at least "
        "60 mm. Move the gripper off the carrier, then pick up the green cube from wherever "
        "the carrier leaves it. Place it on the center of the blue pad, release it and lift "
        "clear. Do not push the tray beyond 105 mm or knock the cube off its support."
    ),
    robots=("Panda",),
    camera_names=(CAMERA,),
    family="geoevo_mechanism",
)
SAMPLE_COLUMNS = (
    "step", "carrier_m", "carrier_velocity_m_per_s", "tab_contact", "carrier_contact",
    "cube_x_m", "cube_y_m", "cube_z_m", "cube_on_tray", "bilateral_grasp", "pad_contact",
    "hand_z_m", "cube_speed_m_per_s",
)
PUBLIC_EVIDENCE = (
    "Public observations contain timestamp, hand position and visible red tab. Public diagnostics "
    "contain the last two push and release events [phase, command, load time, unload time, "
    "loaded tab position, unloaded tab position, unloaded green cube position], the pickup "
    "target, and the last three public waypoints with joint tracking outcome."
)


def public_diagnostics(report, label, number, numbers):
    return {
        "push_release": [
            [label(row.get("phase")), number(row.get("stroke_command_m")), number(row.get("load_s")),
             number(row.get("offload_s")), numbers(row.get("load_tab_m")),
             numbers(row.get("offload_tab_m")), numbers(row.get("offload_cube_m"))]
            for row in report.get("pushes", [])[-2:] if isinstance(row, dict)
        ],
        "pickup_target_m": numbers(report.get("pickup_target_m")),
        "waypoints": [
            [label(row.get("phase")), numbers(row.get("target_m")), numbers(row.get("hand_m")),
             number(row.get("steps")), label(row.get("reason"))]
            for row in report.get("waypoints", [])[-3:] if isinstance(row, dict)
        ],
    }


def _xml(values):
    return " ".join(map(str, values))


def layout(seed):
    variation = random.Random(seed)
    return (
        (-0.051 + variation.uniform(-0.009, 0.009), variation.uniform(-0.012, 0.012)),
        (0.045 + variation.uniform(-0.010, 0.010), 0.161 + variation.uniform(-0.012, 0.012)),
    )


class SlidingRetainerPickPlace(SingleArmEnv):
    """The same visible carrier either holds by friction or returns on a spring."""

    def __init__(self, *, condition, seed, **kwargs):
        self.condition = condition
        self.carrier_xy, self.pad_xy = layout(seed)
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
        arena.set_camera(CAMERA, pos=[0.02, 0.025, 1.47], quat=[1, 0, 0, 0])
        stiffness, frictionloss = PASSIVE_SETTINGS[self.condition]
        self.tray = BoxObject(
            name="carrier", size=[0.068, 0.084, 0.007], rgba=[0.27, 0.27, 0.27, 1],
            density=850, friction=[1.25, 0.015, 0.002],
            joints=[{
                "type": "slide", "axis": "1 0 0", "limited": "true", "range": "0 0.098",
                "damping": "7", "frictionloss": str(frictionloss), "stiffness": str(stiffness),
                "solreflimit": "0.004 1", "solimplimit": "0.97 0.995 0.001",
            }],
        )
        tray = self.tray.get_obj()
        tray.set("pos", _xml((*self.carrier_xy, DECK_Z)))
        tab = {"type": "box", "pos": "0.017 -0.061 0.049", "size": "0.017 0.018 0.042"}
        SubElement(tray, "geom", name="carrier_push_collision", **tab,
                   mass="0.10", group="0", friction="1.0 0.005 0.0001")
        SubElement(tray, "geom", name="carrier_push_visual", **tab, rgba="0.92 0.04 0.04 1",
                   mass="0", group="1", contype="0", conaffinity="0")
        self.cube = BoxObject(
            name="payload", size=[PAYLOAD_HALF] * 3, rgba=[0.04, 0.82, 0.10, 1],
            density=550, friction=[1.30, 0.012, 0.002],
        )
        self.cube_start = (self.carrier_xy[0] - 0.013, self.carrier_xy[1] + 0.021,
                           DECK_Z + 0.007 + PAYLOAD_HALF + 0.0004)
        self.cube.get_obj().set("pos", _xml(self.cube_start))
        self.pad = BoxObject(
            name="receiving_pad", size=[0.048, 0.045, 0.005], rgba=[0.04, 0.16, 0.91, 1],
            joints=None, friction=[0.9, 0.008, 0.001],
        )
        self.pad.get_obj().set("pos", _xml((*self.pad_xy, 0.805)))
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=robot, mujoco_objects=[self.tray, self.cube, self.pad],
        )

    def _setup_references(self):
        super()._setup_references()
        self.cube_id = self.sim.model.body_name2id(self.cube.root_body)
        self.tray_joint = self.sim.model.joint_name2id(self.tray.joints[0])
        self.tray_dof = int(self.sim.model.jnt_dofadr[self.tray_joint])

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.data.set_joint_qpos(self.tray.joints[0], 0.0)
        self.sim.data.set_joint_qpos(self.cube.joints[0], (*self.cube_start, 1, 0, 0, 0))
        self.samples = []
        self.open_step = self.unload_step = self.lift_step = self.place_step = None
        self.unloaded_ticks = self.placed_ticks = 0
        self.peak_open_m = 0.0
        self.violations = {}

    def reward(self, action=None):
        return 0.0

    def _read(self):
        sim = self.sim
        gripper = self.robots[0].gripper
        tab = self.check_contact(gripper, ["carrier_push_collision"])
        cube_xyz = tuple(map(float, sim.data.body_xpos[self.cube_id]))
        return (
            self.timestep, float(sim.data.get_joint_qpos(self.tray.joints[0])),
            float(sim.data.get_joint_qvel(self.tray.joints[0])), bool(tab),
            bool(tab or self.check_contact(gripper, self.tray)), *cube_xyz,
            bool(self.check_contact(self.cube, self.tray)),
            bool(self._check_grasp(gripper, self.cube)),
            bool(self.check_contact(self.cube, self.pad)), float(self._eef_xpos[2]),
            float(np.linalg.norm(sim.data.get_joint_qvel(self.cube.joints[0])[:3])),
        )

    def _check_motion_limits(self, travel, substep):
        self.peak_open_m = max(self.peak_open_m, travel)
        if travel > MAX_TRAVEL:
            self.violations.setdefault("carrier_overtravel", (self.timestep, substep))

    def step(self, action):
        native_step = self.sim.step
        substep = 0

        def integrate():
            nonlocal substep
            native_step()
            substep += 1
            self._check_motion_limits(float(self.sim.data.get_joint_qpos(self.tray.joints[0])), substep)

        self.sim.step = integrate
        try:
            result = super().step(action)
        finally:
            del self.sim.step
        sample = self._read()
        self.samples.append(sample)
        step, travel, _, tab, carrier, x, y, z, supported, grasp, on_pad, _, speed = sample
        if tab and travel >= OPEN_TRAVEL and self.open_step is None:
            self.open_step = step
        if self.open_step is not None and self.unload_step is None:
            self.unloaded_ticks = 0 if carrier else self.unloaded_ticks + 1
            if self.unloaded_ticks >= 3:
                self.unload_step = step
        if grasp and z >= PAYLOAD_LIFT_Z:
            if self.unload_step is None:
                self.violations.setdefault("payload_carried_before_unload", (step, None))
            elif self.lift_step is None:
                self.lift_step = step
        if (self.lift_step is None and not supported and not grasp and z < DECK_Z + 0.023
                and (abs(x - self.carrier_xy[0] - travel) > 0.063 or abs(y - self.carrier_xy[1]) > 0.079)):
            self.violations.setdefault("payload_displaced_before_pick", (step, None))
        centered = max(abs(x - self.pad_xy[0]), abs(y - self.pad_xy[1])) <= PLACEMENT_XY_TOLERANCE
        placed = self.lift_step is not None and on_pad and not grasp and centered and speed <= 0.02
        self.placed_ticks = self.placed_ticks + 1 if placed else 0
        if self.placed_ticks >= 4 and self.place_step is None:
            self.place_step = step
        return result

    def endpoint(self):
        _, travel, velocity, _, carrier, x, y, z, supported, grasp, on_pad, hand_z, speed = self._read()
        cube_contact = bool(self.check_contact(self.robots[0].gripper, self.cube))
        return {
            "carrier_condition": self.condition, "carrier_travel_m": travel,
            "native_carrier_passive": {
                "stiffness_n_per_m": float(self.sim.model.jnt_stiffness[self.tray_joint]),
                "frictionloss_n": float(self.sim.model.dof_frictionloss[self.tray_dof]),
            },
            "carrier_velocity_m_per_s": velocity, "carrier_peak_travel_m": self.peak_open_m,
            "slider_open": self.open_step is not None, "open_step": self.open_step,
            "unload_step": self.unload_step, "lift_step": self.lift_step, "place_step": self.place_step,
            "payload_world_m": (x, y, z), "payload_speed_m_per_s": speed,
            "payload_on_tray": supported, "payload_on_pad": on_pad,
            "payload_grasped": grasp, "payload_hand_contact": cube_contact,
            "payload_pad_error_m": (x - self.pad_xy[0], y - self.pad_xy[1]),
            "hand_world_z_m": hand_z,
            "hand_clear": hand_z >= CLEAR_HAND_Z and not carrier and not cube_contact,
            "placed_ticks": self.placed_ticks, "physical_violations": self.violations,
            "contact_sample_columns": SAMPLE_COLUMNS, "contact_samples": self.samples,
        }

    def _check_success(self):
        scores = self.endpoint()
        return bool(self.placed_ticks >= 4 and scores["hand_clear"] and not self.violations)


def host_constraints(endpoint):
    yield from endpoint["physical_violations"]


class RetainerAdapter(PublicWorkOrderAdapter, RobosuiteAdapter):
    pass


def public_workorder(goal):
    if goal != GOAL:
        raise ValueError(f"Unknown retainer goal: {goal}")
    return make_workorder(
        WORKER_MODULE, goal,
        objects={"carrier": "sliding_carrier", "tab": "red_tab", "payload": "green_cube",
                 "receiver": "blue_pad", "hand": "primary_gripper"},
        reference={"role": "carrier", "frame": RobosuiteAdapter.BASE_FRAME, "origin": "closed_reset"},
        targets=[{"metric": "opening_travel_under_load", "object": "carrier", "bound": "min",
                  "value": OPEN_TRAVEL, "unit": "m"}],
        limits=[
            {"metric": "carrier_travel", "object": "carrier", "bound": "max", "value": MAX_TRAVEL, "unit": "m"},
            {"metric": "payload_displaced_before_pick", "expected": False},
            {"metric": "payload_carried_before_unload", "expected": False},
        ],
        stability={"steps": 3, "unit": "control_step", "predicates": ["no_hand_carrier_contact"]},
        successor={
            "kind": "pick_place", "object": "payload", "destination": "receiver",
            "placement_tolerance": {"value": PLACEMENT_XY_TOLERANCE, "unit": "m", "norm": "max_axis"},
            "placement_stability": {"steps": 4, "unit": "control_step"},
        },
        clearance=[
            {"metric": "hand_height", "object": "hand", "frame": "world",
             "bound": "min", "value": CLEAR_HAND_Z, "unit": "m"},
            {"metric": "carrier_hand_contact", "expected": False},
            {"metric": "payload_hand_contact", "expected": False},
        ],
        instruction=TASK.language,
    )


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, public_workorder=None):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown retainer assignment")
    if public_workorder is not None:
        public_workorder = bind_workorder(WORKER_MODULE, goal, public_workorder)

    def make_environment(metadata):
        return SlidingRetainerPickPlace(
            condition=condition, seed=seed, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE, camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return RetainerAdapter(
        public_workorder=public_workorder,
        registry=RobosuiteTaskRegistry((TASK,)), env_factory=make_environment, run_observer=recorder,
        camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE, horizon=max_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest.from_dict(json.loads((args.output_root / "request.json").read_text()))
    workorder_options = {}
    if request.workorder is not None:
        from geoevo.workorder_events import project_retainer

        workorder_options = {"public_workorder": request.workorder, "host_project": project_retainer}
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=("before_q", "after_q", "after_stroke", "after_u"),
        host_constraint_events=host_constraints,
        **workorder_options,
    )


if __name__ == "__main__":
    main()
