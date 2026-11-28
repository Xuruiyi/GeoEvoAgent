"""Robosuite contact alignment with a calibrated public CaP work order."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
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
from geoevo import alignment_observations as public
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.robosuite_bridge import CAMERA_SIZE, TABLE_OFFSET, TABLE_SIZE
from geoevo.workorder import PublicWorkOrderAdapter, bind_workorder, make_workorder

VERSION = "contact-alignment-rgbd-v3"
WORKER_MODULE = "geoevo.alignment_task"
SCORING_VERSION = "alignment-host-v2"
GOALS = public.GOALS
CONDITIONS = public.CONTEXTS
MAX_STEPS = 800
TIMEOUT_S = 180
TABLE_Z = TABLE_OFFSET[2]
RECEIVER_TOP_M = TABLE_Z + .005
CAMERA_POSITION = (.014, .023, 1.46)
TASK = RobosuiteTaskMetadata(
    task_name="contact_alignment",
    environment="ContactAlignment",
    language=(
        "Use the marked red/green workpiece and the yellow/magenta inspection datum. "
        "Physically align it, withdraw, and leave it stable. The public work order "
        "gives the tolerances and whether to pick it up and place on the blue receiver."
    ),
    robots=("Panda",), camera_names=(public.CAMERA,), family="geoevo_mechanism",
)


def layout(seed, condition):
    rng = random.Random(seed)
    datum = (.023 + rng.uniform(-.008, .008), rng.uniform(-.009, .009), TABLE_Z)
    datum_yaw = rng.uniform(-.018, .018)
    initial = (datum[0] - rng.uniform(.084, .090),
               datum[1] + rng.uniform(-.009, .009), TABLE_Z + public.HALF_M[2] + .0004)
    sign = -1 if condition == "negative" else 1
    initial_yaw = datum_yaw + sign * rng.uniform(.226, .267)
    receiver = (datum[0] + rng.uniform(-.010, .010),
                .158 + rng.uniform(-.010, .010), RECEIVER_TOP_M)
    return datum, datum_yaw, initial, initial_yaw, receiver


def _xml(values):
    return " ".join(map(str, values))


def _yaw_quaternion(yaw):
    return (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))


def scene_objects(seed, condition):
    datum, yaw, initial, initial_yaw, receiver = layout(seed, condition)
    arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
    arena.set_camera(public.CAMERA, pos=CAMERA_POSITION, quat=(1, 0, 0, 0), camera_attribs={"fovy": "39"})

    beam = BoxObject(name="alignment_workpiece", size=public.HALF_M,
                     rgba=(.26, .26, .26, 1), density=460, friction=(.70, .005, .0002))
    body = beam.get_obj()
    body.set("pos", _xml(initial))
    body.set("quat", _xml(_yaw_quaternion(initial_yaw)))
    for name, dx, rgba in (
        ("red", -public.TIP_SPAN_M / 2, ".98 .030 .030 1"),
        ("green", public.TIP_SPAN_M / 2, ".030 .97 .030 1"),
    ):
        SubElement(body, "geom", name=f"alignment_tip_{name}", type="box", contype="0",
                   conaffinity="0", group="1", mass="0", rgba=rgba,
                   pos=_xml((dx, 0, public.HALF_M[2] + .0003)), size=".011 .013 .0003")
    for name, dx, rgba in (
        ("yellow", -public.DATUM_MARK_SPAN_M / 2, ".98 .98 .025 1"),
        ("magenta", public.DATUM_MARK_SPAN_M / 2, ".96 .025 .96 1"),
    ):
        dy = -public.DATUM_OFFSET_M
        x = datum[0] + dx * math.cos(yaw) - dy * math.sin(yaw)
        y = datum[1] + dx * math.sin(yaw) + dy * math.cos(yaw)
        SubElement(arena.worldbody, "geom", name=f"alignment_datum_{name}", type="box",
                   contype="0", conaffinity="0", group="1", rgba=rgba,
                   pos=_xml((x, y, TABLE_Z + .0007)), size=".011 .011 .0004")
    pad_half_z = .003
    pad = BoxObject(name="alignment_receiver", size=(.092, .052, pad_half_z),
                    rgba=(.036, .11, .97, 1), joints=None, friction=(.88, .006, .0002))
    pad.get_obj().set("pos", _xml((*receiver[:2], receiver[2] - pad_half_z)))
    return arena, beam, pad


class ContactAlignment(SingleArmEnv):
    def __init__(self, *, condition, seed, **kwargs):
        self.condition, self.layout_seed = condition, seed
        self.datum, self.datum_yaw, self.initial, self.initial_yaw, self.receiver = layout(seed, condition)
        super().__init__(control_freq=public.CONTROL_HZ, **kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena, self.beam, self.pad = scene_objects(self.layout_seed, self.condition)
        self.model = ManipulationTask(arena, robot, [self.beam, self.pad])

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.beam_id = model.body_name2id(self.beam.root_body)
        self.table_id = model.geom_name2id("table_collision")
        self.beam_ids = {model.geom_name2id(name) for name in self.beam.contact_geoms}
        self.pad_ids = {model.geom_name2id(name) for name in self.pad.contact_geoms}
        self.support_ids = {self.table_id, *self.pad_ids}
        robot = self.robots[0]
        self.hand_ids = {model.geom_name2id(name) for name in robot.gripper.contact_geoms}
        self.arm_ids = {model.geom_name2id(name) for name in robot.robot_model.contact_geoms}
        self.finger_ids = tuple(
            {model.geom_name2id(name) for name in robot.gripper.important_geoms[key]}
            for key in ("left_fingerpad", "right_fingerpad")
        )

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.data.set_joint_qpos(
            self.beam.joints[0], (*self.initial, *_yaw_quaternion(self.initial_yaw)),
        )
        self.samples = []
        self.events = []
        self.violations = {}
        self.contact_state = None

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        # Shared execute_episode calls the independently versioned trajectory scorer.
        # The simulator never terminates early or leaks work order success to CaP.
        return False

    def _native_state(self, substep):
        data = self.sim.data
        contacts = set()
        support_contacts = set()
        for contact in data.contact[:data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.beam_ids:
                contacts.add(b)
            elif b in self.beam_ids:
                contacts.add(a)
            if a in self.support_ids:
                support_contacts.add(b)
            elif b in self.support_ids:
                support_contacts.add(a)
        beam = data.body_xpos[self.beam_id]
        rotation = data.body_xmat[self.beam_id].reshape(3, 3)
        velocity = data.get_joint_qvel(self.beam.joints[0])
        contact = bool(contacts & self.hand_ids)
        grasp = all(contacts & group for group in self.finger_ids)
        on_pad = bool(contacts & self.pad_ids)
        supported = self.table_id in contacts or on_pad
        state = {
            "step": self.timestep, "substep": substep, "time_s": float(data.time),
            "position_m": beam.tolist(), "hand_m": self._eef_xpos.tolist(),
            "yaw_rad": math.atan2(rotation[1, 0], rotation[0, 0]), "up_z": float(rotation[2, 2]),
            "linear_speed_m_s": float(np.linalg.norm(velocity[:3])),
            "angular_speed_rad_s": float(np.linalg.norm(velocity[3:])),
            "supported": supported, "receiver_contact": on_pad, "contact": contact, "grasp": grasp,
        }
        contact_state = supported, on_pad, contact, grasp
        if contact_state != self.contact_state:
            self.events.append(state)
            self.contact_state = contact_state
        if (support_contacts | contacts) & self.arm_ids:
            self._violation("non_gripper_collision", state)
        if support_contacts & self.hand_ids:
            self._violation("gripper_support_collision", state)
        if not (-.23 <= beam[0] <= .27 and -.24 <= beam[1] <= .27 and .79 <= beam[2] <= 1.12):
            self._violation("workpiece_outside_work_envelope", state)
        return state

    def _violation(self, name, state):
        self.violations.setdefault(name, {
            "name": name, "step": state["step"], "substep": state["substep"], "time_s": state["time_s"],
        })

    def step(self, action):
        native_step = self.sim.step
        substep = 0
        state = None

        def integrate():
            nonlocal substep, state
            native_step()
            substep += 1
            state = self._native_state(substep)

        self.sim.step = integrate
        try:
            result = super().step(action)
        finally:
            del self.sim.step
        if state is not None:
            self.samples.append(state)
        return result

    def endpoint(self):
        if not self.samples:
            self.samples.append(self._native_state(0))
        return {
            "scoring_version": SCORING_VERSION, "condition": self.condition,
            "datum_m": self.datum, "datum_yaw_rad": self.datum_yaw, "receiver_m": self.receiver,
            "alignment_samples": self.samples.copy(), "contact_events": self.events.copy(),
            "violation_events": list(self.violations.values()),
            "control_period_s": self.control_timestep, "integrator_period_s": self.model_timestep,
        }


class AlignmentAdapter(PublicWorkOrderAdapter, RobosuiteAdapter):
    """Publish only the work order and ordinary calibrated camera/robot feedback."""

    def __init__(self, *, goal, invalid_sensor=False, **kwargs):
        self.goal = goal
        self.invalid_sensor = invalid_sensor
        super().__init__(**kwargs)

    def _camera_observation(self, name):
        observation = super()._camera_observation(name)
        if self.invalid_sensor:
            return replace(observation, depth_m=np.zeros_like(observation.depth_m))
        return observation

    def get_task_context(self):
        base = super().get_task_context()
        return replace(base, metadata={**base.metadata, "workorder": public.WORKORDERS[self.goal]})


def workorder_task(goal):
    workorder = public.WORKORDERS[goal]
    language = (
        f"{TASK.language} Planar tolerance {workorder['position_tolerance_m']:.3f} m, "
        f"yaw tolerance {workorder['yaw_tolerance_rad']:.3f} rad, "
        f"stable for {workorder['stable_steps']} control steps. "
        + ("Complete the pick and place." if workorder["requires_transfer"] else "Leave it on the inspection table.")
    )
    return replace(TASK, language=language)


def public_workorder(goal):
    from geoevo.alignment_score import CLEAR_HAND_Z_M, RECEIVER_TOLERANCE_M

    if goal not in GOALS:
        raise ValueError(f"Unknown alignment goal: {goal}")
    order = public.WORKORDERS[goal]
    successor = {"kind": "none"}
    if order["requires_transfer"]:
        successor = {
            "kind": "pick_place", "object": "workpiece", "destination": "receiver",
            "placement_tolerance": {"value": RECEIVER_TOLERANCE_M, "unit": "m"},
            "placement_stability": {"steps": order["stable_steps"], "unit": "control_step"},
        }
    return make_workorder(
        WORKER_MODULE, goal,
        objects={
            "workpiece": "red_green_workpiece", "datum": "yellow_magenta_inspection_datum",
            "receiver": "blue_receiver", "hand": "primary_gripper",
        },
        reference={"role": "datum", "frame": RobosuiteAdapter.BASE_FRAME},
        targets=[
            {"metric": "planar_error", "object": "workpiece", "reference": "datum",
             "bound": "max", "value": order["position_tolerance_m"], "unit": "m"},
            {"metric": "absolute_yaw_error", "object": "workpiece", "reference": "datum",
             "bound": "max", "value": order["yaw_tolerance_rad"], "unit": "rad"},
        ],
        limits=[
            {"metric": "non_gripper_collision", "expected": False},
            {"metric": "gripper_support_collision", "expected": False},
            {"metric": "workpiece_outside_work_envelope", "expected": False},
        ],
        stability={"steps": order["stable_steps"], "unit": "control_step", "predicates": [
            "stable_upright_workpiece_on_inspection_surface", "within_target_tolerances", "hand_clear",
        ]},
        successor=successor,
        clearance=[
            {"metric": "hand_height", "object": "hand", "frame": "world",
             "bound": "min", "value": CLEAR_HAND_Z_M, "unit": "m"},
            {"metric": "workpiece_hand_contact", "expected": False},
        ],
        instruction=workorder_task(goal).language,
    )


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, public_workorder=None):
    if condition not in CONDITIONS or goal not in GOALS:
        raise ValueError("Unknown contact alignment work order or layout context")
    if public_workorder is not None:
        public_workorder = bind_workorder(WORKER_MODULE, goal, public_workorder)

    def make_environment(metadata):
        return ContactAlignment(
            condition=condition, seed=seed, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE,
            camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return AlignmentAdapter(
        goal=goal, invalid_sensor=invalid_sensor, public_workorder=public_workorder,
        registry=RobosuiteTaskRegistry((workorder_task(goal),)), env_factory=make_environment,
        run_observer=recorder, camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE, horizon=max_steps,
    )


def host_constraints(endpoint):
    return (row["name"] for row in endpoint["violation_events"])


def main():
    from geoevo.alignment_score import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest.from_dict(json.loads((args.output_root / "request.json").read_text()))
    workorder_options = {}
    if request.workorder is not None:
        from geoevo.workorder_events import project_alignment

        workorder_options = {"public_workorder": request.workorder, "host_project": project_alignment}
    execute_episode(
        request, args.output_root, task=workorder_task(request.goal),
        adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=("before_q", "after_stroke", "after_alignment", "after_u"),
        host_constraint_events=host_constraints, host_evaluate=partial(evaluate, goal=request.goal),
        **workorder_options,
    )


if __name__ == "__main__":
    main()
