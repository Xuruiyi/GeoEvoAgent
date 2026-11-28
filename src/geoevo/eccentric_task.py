"""Panda pick and place with an externally identical, eccentric payload."""

from __future__ import annotations

import argparse
from functools import partial
import math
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
from geoevo.m3_supplement import read
from geoevo.robosuite_bridge import CAMERA, CAMERA_SIZE, TABLE_OFFSET, TABLE_SIZE

VERSION = "eccentric-pick-place-v1"
WORKER_MODULE = "geoevo.eccentric_task"
GOAL = "place_eccentric_payload"
CONDITIONS = ("ballast_red", "ballast_green")
MASS_KG = 1.08
COM_OFFSET_M = 0.056
MARKER_X_M = 0.068
HALF_M = (0.094, 0.018, 0.020)
START_Z_M = .8204
PAD_Z_M = .810
CARRY_Z_M = .91
CLEAR_Z_M = .995
PLACEMENT_PITCH_RAD = .10
PLACEMENT_XY_M = (.025, .020)
PLACEMENT_SPEED_MPS = .02
PLACEMENT_TICKS = 4
SOURCE_SUPPORT = "table_collision"
CONTROL_HZ = 20
TASK = RobosuiteTaskMetadata(
    task_name="eccentric_pick_place",
    environment="EccentricPickPlace",
    language=(
        "Pick up the marked beam from the tabletop and place it flat and centered on the "
        "blue pad. Release and clear the beam. A shallow supported test lift and put-back "
        "are allowed. Keep the beam in the work area and do not drop it in transport."
    ),
    robots=("Panda",), camera_names=(CAMERA,), family="geoevo_mechanism",
)


def layout(seed):
    rng = random.Random(seed)
    return ((-.025 + rng.uniform(-.012, .012), -.03 + rng.uniform(-.012, .012)),
            (.035 + rng.uniform(-.012, .012), .151 + rng.uniform(-.012, .012)))


def _xml(values):
    return " ".join(map(str, values))


def scene_objects(seed, condition):
    """Build identical visible geometry with mirror-image inertial offsets."""
    table = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
    table.set_camera(CAMERA, pos=[.02, -.507, 1.52], quat=[.94765, .31931, 0, 0])
    source, target = layout(seed)
    beam = BoxObject(name="payload", size=HALF_M, rgba=[.24, .24, .24, 1],
                     friction=[1.0, .006, .0001])
    body = beam.get_obj()
    body.set("pos", _xml((*source, START_Z_M)))
    # Approximate a 0.26 kg shell plus a 0.82 kg internal insert near one end.
    # The same principal moments apply when the insert is mirrored.
    signed_offset = -COM_OFFSET_M if condition == CONDITIONS[0] else COM_OFFSET_M
    SubElement(body, "inertial", pos=_xml((signed_offset, 0, 0)), mass=str(MASS_KG),
               diaginertia=".00019 .00200 .00209")
    for color, x, rgba in (("red", -MARKER_X_M, ".96 .035 .035 1"),
                           ("green", MARKER_X_M, ".035 .92 .035 1")):
        SubElement(body, "geom", name=f"payload_marker_{color}", type="box",
                   pos=_xml((x, 0, HALF_M[2] + .0003)), size=".020 .016 .0003",
                   rgba=rgba, mass="0", group="1", contype="0", conaffinity="0")
    pad = BoxObject(name="receiving_pad", size=[.125, .061, .005], rgba=[.04, .14, .93, 1],
                    joints=None, friction=[.9, .008, .001])
    pad.get_obj().set("pos", _xml((*target, PAD_Z_M - .005)))
    return table, beam, pad


class EccentricPickPlace(SingleArmEnv):
    def __init__(self, *, condition, seed, **kwargs):
        self.condition, self.seed = condition, seed
        self.source_xy, self.pad_xy = layout(seed)
        super().__init__(control_freq=CONTROL_HZ, **kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena, self.beam, self.pad = scene_objects(self.seed, self.condition)
        self.model = ManipulationTask(arena, robot, [self.beam, self.pad])

    def _setup_references(self):
        super()._setup_references()
        self.beam_id = self.sim.model.body_name2id(self.beam.root_body)
        self.source_id = self.sim.model.geom_name2id(SOURCE_SUPPORT)
        self.pad_ids = {self.sim.model.geom_name2id(name) for name in self.pad.contact_geoms}
        self.beam_ids = {self.sim.model.geom_name2id(name) for name in self.beam.contact_geoms}
        gripper = self.robots[0].gripper
        self.hand_ids = {self.sim.model.geom_name2id(name) for name in gripper.contact_geoms}
        self.finger_ids = tuple(
            {self.sim.model.geom_name2id(name) for name in gripper.important_geoms[key]}
            for key in ("left_fingerpad", "right_fingerpad")
        )

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.data.set_joint_qpos(self.beam.joints[0], (*self.source_xy, START_Z_M, 1, 0, 0, 0))
        self.events = []
        self.samples = []
        self.violations = {}
        self.contact_state = None
        self.lift_tick = None
        self.stable = 0

    def reward(self, action=None):
        return 0.0

    def _read(self):
        data = self.sim.data
        contacts = set()
        for contact in data.contact[:data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.beam_ids:
                contacts.add(b)
            elif b in self.beam_ids:
                contacts.add(a)
        beam = data.body_xpos[self.beam_id]
        rotation = data.body_xmat[self.beam_id].reshape(3, 3)
        pitch = math.asin(float(np.clip(rotation[2, 0], -1, 1)))
        # Long-axis pitch diagnoses the decision. Full tilt also bounds placement roll.
        tilt = math.acos(float(np.clip(rotation[2, 2], -1, 1)))
        speed = float(np.linalg.norm(data.get_joint_qvel(self.beam.joints[0])[:3]))
        state = (self.source_id in contacts, bool(contacts & self.pad_ids),
                 all(contacts & group for group in self.finger_ids), bool(contacts & self.hand_ids))
        return beam, pitch, tilt, speed, state

    def _native(self, substep):
        beam, pitch, tilt, _, state = self._read()
        supported, on_pad, grasp, _ = state
        if state != self.contact_state:
            self.events.append({"step": self.timestep, "substep": substep,
                                "simulator_s": float(self.sim.data.time),
                                "supported": supported, "on_pad": on_pad, "bilateral": grasp,
                                "hand_contact": state[3], "beam_world_m": beam.tolist(),
                                "pitch_rad": pitch, "tilt_rad": tilt})
            self.contact_state = state
        if grasp and not supported and beam[2] >= CARRY_Z_M and self.lift_tick is None:
            self.lift_tick = (self.timestep, substep)
        if max(abs(beam[0]), abs(beam[1])) > .275 or beam[2] < .793:
            self.violations.setdefault("payload_outside_work_area", (self.timestep, substep))
        if self.lift_tick is not None and supported and not grasp and not on_pad:
            self.violations.setdefault("payload_dropped_in_transport", (self.timestep, substep))
        # A dislodged beam before transport is a violation only after real
        # displacement at the source. Normal pitch during a put-back is allowed.
        if self.lift_tick is None and supported and not grasp and math.dist(
                beam[:2], self.source_xy) > .035:
            self.violations.setdefault("payload_dislodged_from_source", (self.timestep, substep))

    def step(self, action):
        native_step = self.sim.step
        substep = 0

        def integrate():
            nonlocal substep
            native_step()
            substep += 1
            self._native(substep)

        self.sim.step = integrate
        try:
            result = super().step(action)
        finally:
            del self.sim.step
        beam, pitch, tilt, speed, state = self._read()
        hand_z = float(self._eef_xpos[2])
        self.samples.append([self.timestep, *map(float, beam), pitch, tilt, speed, *state, hand_z])
        centered = all(abs(point - target) <= limit for point, target, limit in
                       zip(beam[:2], self.pad_xy, PLACEMENT_XY_M, strict=True))
        self.stable = self.stable + 1 if (
            self.lift_tick is not None and state[1] and not state[3] and centered
            and tilt <= PLACEMENT_PITCH_RAD and speed <= PLACEMENT_SPEED_MPS
        ) else 0
        return result

    def endpoint(self):
        beam, pitch, tilt, speed, state = self._read()
        hand_z = float(self._eef_xpos[2])
        return {
            "condition": self.condition, "source_xy_m": self.source_xy, "pad_xy_m": self.pad_xy,
            "mass_kg": float(self.sim.model.body_mass[self.beam_id]),
            "com_body_m": self.sim.model.body_ipos[self.beam_id].tolist(),
            "beam_world_m": beam.tolist(), "pitch_rad": pitch, "tilt_rad": tilt, "speed_mps": speed,
            "source_support": state[0], "pad_contact": state[1], "bilateral": state[2],
            "lift_native": self.lift_tick, "stable_ticks": self.stable,
            "slider_open": self.lift_tick is not None,  # Shared legacy failure reporting.
            "hand_world_z_m": hand_z, "hand_clear": hand_z >= CLEAR_Z_M and not state[3],
            "physical_violations": self.violations, "contact_events": self.events,
            "control_period_s": self.control_timestep, "integrator_period_s": self.model_timestep,
            "sample_columns": ["step", "x_m", "y_m", "z_m", "pitch_rad", "tilt_rad", "speed_mps",
                               "supported", "on_pad", "bilateral", "hand_contact", "hand_z_m"],
            "samples": self.samples,
        }

    def _check_success(self):
        return (self.stable >= PLACEMENT_TICKS and self._eef_xpos[2] >= CLEAR_Z_M
                and not self.violations)


def host_constraints(endpoint):
    return endpoint["physical_violations"].keys()


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown eccentric payload assignment")

    def make_environment(metadata):
        return EccentricPickPlace(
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
    request = ExperimentRequest(**read(args.output_root / "request.json"))
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=("before_q", "after_q", "after_stroke", "after_u"),
        host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
