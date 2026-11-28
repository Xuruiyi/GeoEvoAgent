"""A passive signed linkage diverts a rolling workpiece after a separate release."""

from __future__ import annotations

import argparse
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
from robosuite.models.objects import BallObject
from robosuite.models.tasks import ManipulationTask

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.decision_window_gate_policy import (
    INITIAL_QS,
    INITIAL_US,
    PUBLIC_API,
    PUBLIC_EVIDENCE,
    SHARED_FREE_SOURCE,
    compile_free,
    compile_route,
    public_diagnostics,
    public_helpers,
)
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.robosuite_bridge import CAMERA, CAMERA_SIZE, TABLE_OFFSET, TABLE_SIZE

__all__ = (
    "INITIAL_QS", "INITIAL_US", "PUBLIC_API", "PUBLIC_EVIDENCE", "SHARED_FREE_SOURCE",
    "compile_free", "compile_route", "public_diagnostics", "public_helpers",
)

VERSION = "diversion-gate-v1"
WORKER_MODULE = "geoevo.decision_window_gate_task"
QUALIFICATION_MODULE = "geoevo.decision_window_gate_report"
GOAL = "release_to_marked_receiver"
MAX_STEPS = 800
TIMEOUT_S = 200
CONDITIONS = ("linked", "reversed")
LINKAGE = {"linked": 10.5, "reversed": -10.5}
RADIUS = 0.013
STABLE_STEPS = 8
STABLE_SPEED = 0.025
PROBE_FLOOR_M = 0.006
TARGET_Y = 0.052
RECEIVER_X = 0.154
SUPPORT_EDGE_X = 0.003
GATE_EXIT_X = 0.100
DIVERGENCE_X = 0.109
GATE_MAX_M = 0.046
RELEASE_MAX_M = 0.072
CLEAR_Z = 1.00
TASK = RobosuiteTaskMetadata(
    task_name="decision_window_diversion_gate",
    environment="DecisionWindowDiversionGate",
    language=(
        "Set the magenta chute with the red reversible handle. Move the yellow release "
        "handle, let the green workpiece enter the blue receiver, and move the hand clear. "
        "You may test and redirect the chute before release, and recover a released "
        "workpiece with the arm when reachable. Leave the workpiece stable in the receiver."
    ),
    robots=("Panda",),
    camera_names=(CAMERA,),
    family="geoevo_mechanism",
)
PUBLIC_SNAPSHOTS = (
    "before_q", "q_loaded", "after_q", "inline_loaded", "gate_first_setting",
    "gate_final_setting", "before_release", "after_stroke", "recovery_binding", "after_u",
)
SAMPLE_COLUMNS = (
    "step", "native_s", "gate_handle_m", "chute_rad", "release_handle_m", "stopper_m",
    "workpiece_x_m", "workpiece_y_m", "workpiece_z_m", "speed_m_per_s", "ramp_contact",
    "chute_contact", "target_contact", "other_contact", "robot_payload_contact",
    "robot_gate_contact", "robot_release_contact", "hand_z_m", "hand_clear",
)
DARK = "0.29 0.31 0.31 1"
BLUE = "0.07 0.22 0.85 1"
RED = "0.91 0.05 0.04 1"
YELLOW = "0.92 0.77 0.05 1"
MAGENTA = "0.93 0.06 0.85 1"


def layout(seed):
    rng = random.Random(seed)
    return rng.uniform(-0.010, 0.010), rng.uniform(-0.014, 0.014)


def _xml(values):
    return " ".join(map(str, values))


def _body(parent, name, xyz):
    return SubElement(parent, "body", name=name, pos=_xml(xyz))


def _box(body, name, xyz, half, *, color=DARK, moving=False, angle=0.0, collision=True):
    # Mechanism parts see the robot and workpiece, but do not collide through
    # the hidden joint coupling and designed overlapping fixture seams.
    mask = "4" if moving else "8"
    shape = dict(type="box", pos=_xml(xyz), size=_xml(half), euler=_xml((0, angle, 0)))
    if collision:
        SubElement(
            body, "geom", name=name, group="0", density="650", contype=mask, conaffinity="1",
            friction="0.46 0.008 0.0006", solref="0.006 1", **shape,
        )
    SubElement(
        body, "geom", name=name + "_visual", group="1", rgba=color,
        mass="0", contype="0", conaffinity="0", **shape,
    )


def _slide(body, name, axis, bounds, *, resistance, damping):
    return SubElement(
        body, "joint", name=name, type="slide", axis=axis, limited="true", range=bounds,
        frictionloss=str(resistance), damping=str(damping), armature="0.03",
        solreflimit="0.004 1", solimplimit="0.97 0.995 0.001",
    )


def _couple(model, dependent, source, ratio):
    SubElement(
        model.equality, "joint", name=dependent + "_coupling", joint1=dependent,
        joint2=source, polycoef=f"0 {ratio} 0 0 0", solref="0.004 1",
        solimp="0.98 0.999 0.0001",
    )


def _fixtures(model, offset, ratio):
    root = _body(model.worldbody, "diversion_fixture", (*offset, 0))
    # Entry ramp and physical lip support the workpiece until it enters the chute.
    pitch = math.radians(13)
    _box(root, "support_ramp", (-0.059, 0, 0.895), (.064, .030, .006), angle=pitch)
    for sign in (-1, 1):
        _box(root, f"support_rail_{sign}", (-.059, sign * .031, .913),
             (.064, .004, .013), angle=pitch)
    _box(root, "entry_backwall", (-.117, 0, .921), (.006, .030, .018))

    # A separately movable transverse stop is pushed clear by the yellow
    # release slide. It carries no programmed actuator or state transition.
    stop = _body(root, "stopper", (-.050, 0, .923))
    _slide(stop, "stopper_q", "0 1 0", "-.100 .001", resistance=0.025, damping=0.3)
    _box(stop, "stopper_bar", (0, 0, 0), (.006, .025, .015), moving=True)
    release = _body(root, "release_handle", (-.127, -.122, .884))
    _slide(release, "release_q", "1 0 0", "-.001 .065", resistance=3.0, damping=4.0)
    _box(release, "release_tab", (0, 0, 0), (.014, .019, .046), color=YELLOW, moving=True)
    _box(root, "release_base", (-.087, -.122, .816), (.083, .034, .012))
    _couple(model, "stopper_q", "release_q", -1.45)

    handle = _body(root, "gate_handle", (-.124, .115, .884))
    _slide(handle, "handle_q", "1 0 0", "-.042 .042", resistance=3.2, damping=4.5)
    _box(handle, "handle_tab", (0, 0, 0), (.014, .020, .046), color=RED, moving=True)
    _box(root, "gate_base", (-.124, .115, .816), (.083, .034, .012))

    chute = _body(root, "diversion_chute", (0, 0, .879))
    SubElement(
        chute, "joint", name="chute_q", type="hinge", axis="0 0 1",
        limited="true", range="-.465 .465", damping="0.05", armature="0.002",
    )
    # A curved sweep shifts the real chute outlet to the selected side. Its
    # own floor and walls physically constrain the rolling trajectory.
    pitch = math.radians(19)
    _box(chute, "chute_floor", (.048, 0, -.012), (.063, .029, .006),
         moving=True, angle=pitch)
    for sign in (-1, 1):
        _box(chute, f"chute_rail_{sign}", (.048, sign * .030, .006),
             (.063, .004, .015), moving=True, angle=pitch)
    _box(chute, "chute_marker", (.095, 0, .018), (.014, .012, .004),
         color=MAGENTA, moving=True, collision=False)
    _couple(model, "chute_q", "handle_q", ratio)

    for sign, key, color in ((1, "target", BLUE), (-1, "other", DARK)):
        y = sign * TARGET_Y
        _box(root, key + "_floor", (RECEIVER_X, y, .814), (.055, .046, .008), color=color)
        _box(root, key + "_back", (.206, y, .836), (.006, .046, .015))
        _box(root, key + "_outer", (RECEIVER_X, y + sign * .046, .836), (.055, .004, .015))
    _box(root, "receiver_divider", (RECEIVER_X, 0, .840), (.045, .005, .018))


class DecisionWindowDiversionGate(SingleArmEnv):
    def __init__(self, *, condition, seed, **kwargs):
        self.condition = condition
        self.offset = layout(seed)
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
        arena.set_camera(CAMERA, pos=[-.005, .005, 1.49], quat=[1, 0, 0, 0])
        self.piece = BallObject(
            name="workpiece", size=[RADIUS], rgba=[.06, .82, .12, 1],
            density=1100, friction=[.65, .004, .0002],
        )
        x0, y0 = self.offset
        self.piece_start = (x0 - .072, y0, .9184)
        self.piece.get_obj().set("pos", _xml(self.piece_start))
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=robot, mujoco_objects=self.piece,
        )
        _fixtures(self.model, self.offset, LINKAGE[self.condition])

    def _setup_references(self):
        super()._setup_references()
        geom_id = self.sim.model.geom_name2id
        def ids(names):
            return {geom_id(name) for name in names}
        self.part_geoms = ids(self.piece.contact_geoms)
        self.robot_geoms = ids(self.robots[0].gripper.contact_geoms)
        self.gate_geoms = ids(("chute_floor", "chute_rail_-1", "chute_rail_1"))
        self.fixture_geoms = self.gate_geoms | ids((
            "support_ramp", "support_rail_-1", "support_rail_1", "entry_backwall",
            "receiver_divider", "target_floor", "other_floor", "stopper_bar",
            "target_back", "other_back", "target_outer", "other_outer", "gate_base", "release_base",
            "handle_tab", "release_tab",
        ))
        self.surface_ids = tuple(geom_id(name) for name in (
            "support_ramp", "target_floor", "other_floor", "handle_tab", "release_tab",
        ))

    def _reset_internal(self):
        super()._reset_internal()
        for name in ("handle_q", "release_q", "stopper_q", "chute_q"):
            self.sim.data.set_joint_qpos(name, 0)
        self.sim.data.set_joint_qpos(self.piece.joints[0], (*self.piece_start, 1, 0, 0, 0))
        self.events = {}
        self.violations = {}
        self.samples = []
        self.stable_ticks = 0
        self.target_entry_recorded = False
        self.support_seen = False
        self.prev_support = False
        self.previous_on_gate = False

    def reward(self, action=None):
        return 0.0

    def _native_sample(self):
        data = self.sim.data
        x, y, z = map(float, data.get_joint_qpos(self.piece.joints[0])[:3])
        vel = data.get_joint_qvel(self.piece.joints[0])[:3]
        controls = tuple(float(data.get_joint_qpos(name)) for name in
                         ("handle_q", "chute_q", "release_q", "stopper_q"))
        touched_by_arm, touched_by_piece = set(), set()
        for contact in data.contact[:data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.robot_geoms:
                touched_by_arm.add(b)
            if b in self.robot_geoms:
                touched_by_arm.add(a)
            if a in self.part_geoms:
                touched_by_piece.add(b)
            if b in self.part_geoms:
                touched_by_piece.add(a)
        ramp, target, other, gate_handle, release_handle = self.surface_ids
        robot_payload = not touched_by_arm.isdisjoint(self.part_geoms)
        robot_gate = gate_handle in touched_by_arm
        robot_release = release_handle in touched_by_arm
        hand_z = float(self._eef_xpos[2])
        hand_clear = (hand_z >= CLEAR_Z and not robot_payload
                      and touched_by_arm.isdisjoint(self.fixture_geoms))
        return (
            self.timestep, float(data.time), *controls, x, y, z, float(np.linalg.norm(vel)),
            ramp in touched_by_piece, not touched_by_piece.isdisjoint(self.gate_geoms),
            target in touched_by_piece, other in touched_by_piece,
            robot_payload, robot_gate, robot_release, hand_z, hand_clear,
        )

    def _read_events(self, sample, substep):
        step, clock, handle, chute, release, stopper, x, y, z, _, ramp, gate, target, other, hold, h, r, _, _ = sample
        local_x, local_y = x - self.offset[0], y - self.offset[1]
        stamp = {
            "step": step, "substep": substep, "native_s": clock, "part_world_m": (x, y, z),
            "handle_m": handle, "release_m": release, "stopper_m": stopper, "chute_rad": chute,
        }
        if ramp:
            self.support_seen = True
        if h:
            self.events.setdefault("handle_contact", stamp)
        if r:
            self.events.setdefault("release_contact", stamp)
        if stopper <= -.039 and self.support_seen:
            self.events.setdefault("stopper_cleared", stamp)
        if self.support_seen and self.prev_support and not ramp and local_x >= SUPPORT_EDGE_X - RADIUS:
            self.events.setdefault("support_departure", stamp)
        if gate and self.support_seen and "stopper_cleared" in self.events:
            self.events.setdefault("guided", stamp)
            self.events["last_on_chute"] = stamp
        if (self.previous_on_gate and not gate and local_x >= GATE_EXIT_X - RADIUS
                and "guided" in self.events):
            self.events.setdefault("chute_exit", stamp)
        if local_x >= DIVERGENCE_X and "guided" in self.events:
            branch = "target" if local_y > .015 else "other" if local_y < -.015 else "center"
            self.events.setdefault("passed_fork", {**stamp, "branch": branch})
        if target:
            self.events.setdefault("target_contact", stamp)
        if other:
            self.events.setdefault("other_contact", stamp)
        if hold:
            if "support_departure" in self.events:
                self.events.setdefault("recovery_contact", stamp)
            else:
                self.violations.setdefault("payload_contact_before_release", stamp)
        if abs(handle) > GATE_MAX_M:
            self.violations.setdefault("gate_handle_overtravel", stamp)
        if release > RELEASE_MAX_M:
            self.violations.setdefault("release_handle_overtravel", stamp)
        if z < .81 and (local_x > .225 or abs(local_y) > .116):
            self.violations.setdefault("payload_outside_fixture", stamp)
        self.prev_support, self.previous_on_gate = ramp, gate

    def step(self, action):
        native_step = self.sim.step
        substep = 0
        sample = None

        def integrate():
            nonlocal substep, sample
            native_step()
            substep += 1
            sample = self._native_sample()
            self._read_events(sample, substep)

        self.sim.step = integrate
        try:
            result = super().step(action)
        finally:
            del self.sim.step
        if sample is None:
            raise RuntimeError("Missing native diversion sample")
        self.samples.append(sample)
        step, clock, _, _, _, _, x, y, _, speed, _, _, target, _, held, _, _, _, clear = sample
        x_error = x - self.offset[0] - RECEIVER_X
        y_error = y - self.offset[1] - TARGET_Y
        stable = target and not held and speed <= STABLE_SPEED and abs(x_error) <= .046 and abs(y_error) <= .039
        self.stable_ticks = self.stable_ticks + 1 if stable else 0
        if self.stable_ticks >= STABLE_STEPS and "passed_fork" in self.events:
            self.events.setdefault("stable_receiver", {"step": step, "native_s": clock})
        if clear and "stable_receiver" in self.events:
            self.events.setdefault("hand_clear_after_stable", {"step": step, "native_s": clock})
        return result

    def _check_success(self):
        return bool(
            self.stable_ticks >= STABLE_STEPS and self.samples and self.samples[-1][-1]
            and "support_departure" in self.events and "passed_fork" in self.events
            and "stable_receiver" in self.events and not self.violations
        )

    def endpoint(self):
        sample = dict(zip(SAMPLE_COLUMNS, self._native_sample(), strict=True))
        return {
            **sample, "condition": self.condition, "fixture_offset_m": self.offset,
            "linkage_rad_per_m": LINKAGE[self.condition],
            "slider_open": "support_departure" in self.events,
            "stable_ticks": self.stable_ticks, "native_events": dict(self.events),
            "physical_violations": dict(self.violations), "sample_columns": SAMPLE_COLUMNS,
            "native_samples": list(self.samples),
        }


def host_constraints(endpoint):
    yield from endpoint["physical_violations"]


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown diversion gate assignment")

    def make_environment(metadata):
        return DecisionWindowDiversionGate(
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
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=PUBLIC_SNAPSHOTS,
        host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
