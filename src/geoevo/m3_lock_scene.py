"""Robosuite blind-branch rail with a passive lock and a button under the closed slider."""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import random
from xml.etree.ElementTree import SubElement

from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.stop_scene import (
    CAMERA,
    CAMERA_SIZE,
    CONDITIONS,
    FACES,
    PIN,
    PIN_RADIUS_M,
    PIN_Z_M,
    STOP,
    WRONG_RELEASE_V_M,
    WRONG_STOP_NORMAL_THRESHOLD_N,
    _add_keyway,
    _add_push_faces,
    _xml_numbers,
)

VERSION = "stop-lock-press-v1"
WORKER_MODULE = "geoevo.m3_lock_scene"
GOAL = "open_lock_press"
MAX_STEPS = 650
TIMEOUT_S = 165
BUTTON_CAMERA = "buttonview"
TASK = RobosuiteTaskMetadata(
    task_name="slider_lock_and_press_button",
    environment="SliderLockAndPressButton",
    language=(
        "Push the red slider open until it latches. Let go of the slider, "
        "press the revealed blue button fully, then lift clear."
    ),
    robots=("Panda",),
    camera_names=(CAMERA, BUTTON_CAMERA),
    family="geoevo_mechanism",
)

PAWL = "stop_lock_pawl"
PAWL_JOINT = "stop_lock_pawl_down"
PAWL_FACE_M = {"negative": 0.073, "positive": 0.087}
RETURN_SPRING_N_PER_M = 45.0
LATCH_FORCE_N = 0.35
LATCH_HOLD_STEPS = 3
PRESS_TRAVEL_M = 0.009
CONTACT_SAMPLE_COLUMNS = (
    "step", "slider_u_m", "slider_v_m", "pawl_down_m", "pawl_normal_force_n",
    "button_travel_m", "slider_contact", "button_contact", "wrong_stop_normal_force_n",
)


def fixture_center(seed: int) -> tuple[float, float]:
    """Place both the rail and the successor at one seeded fixture translation."""
    variation = random.Random(seed)
    return 0.02 + variation.uniform(-0.004, 0.004), variation.uniform(-0.004, 0.004)


def _add_pawl(model, start_xy, sign, face_m):
    """The rising face yields downwards and the square back face arrests return."""
    vertices = [
        (u, v, z)
        for v in (-0.014, 0.014)
        for u, z in ((-0.018, -0.011), (0, -0.011), (0, 0))
    ]
    SubElement(
        model.asset,
        "mesh",
        name=PAWL,
        vertex=_xml_numbers(coordinate for point in vertices for coordinate in point),
    )
    diagonal = face_m * math.sqrt(0.5)
    body = SubElement(
        model.worldbody,
        "body",
        name=PAWL,
        pos=_xml_numbers((start_xy[0] + diagonal, start_xy[1] + sign * diagonal, PIN_Z_M)),
        euler=_xml_numbers((0, 0, sign * math.pi / 4)),
    )
    SubElement(
        body,
        "joint",
        name=PAWL_JOINT,
        type="slide",
        axis="0 0 -1",
        limited="true",
        range="0 0.015",
        springref="-0.003",
        stiffness="340",
        damping="0.7",
        solreflimit="0.004 1",
        solimplimit="0.95 0.99 0.001",
    )
    SubElement(
        body,
        "geom",
        name=PAWL,
        type="mesh",
        mesh=PAWL,
        mass="0.030",
        group="0",
        contype="0",
        conaffinity="2",
        rgba="0 0 0 0",
        condim="1",
        solref="0.006 1",
        solimp="0.95 0.99 0.001",
    )


def make_adapter(
    recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, reach_evidence=False,
):
    """Run one reset with native contact and displacement evidence on the host."""
    import mujoco
    import numpy as np
    from robosuite.controllers import load_controller_config
    from robosuite.models.objects import BoxObject

    from geoevo.robosuite_bridge import (
        OPEN_TRAVEL_M,
        RobosuiteAdapter,
        SliderInvalidDepthAdapter,
        SliderOpenAndClear,
    )

    if condition not in CONDITIONS or goal != GOAL:
        raise ValueError(f"unknown locking rail assignment {(condition, goal)}")
    start_xy = fixture_center(seed)
    sign = 1 if condition == "positive" else -1
    face_m = PAWL_FACE_M[condition]

    class SliderLockAndPressButton(SliderOpenAndClear):
        def _load_model(self):
            super()._load_model()
            slider = self.slider.get_obj()
            # Keep the old red top and gripper shoulders and make room below
            # the closed slider for the separately actuated blue cap.
            for geom in slider.findall("geom"):
                geom.set("pos", "0 0 0.020")
                geom.set("size", "0.025 0.035 0.055")
            self.blind_joint = _add_keyway(slider, self.model.worldbody, start_xy, sign)
            slider.find("joint").set("stiffness", str(RETURN_SPRING_N_PER_M))
            _add_push_faces(slider)
            _add_pawl(self.model, start_xy, sign, face_m)

            self.button = BoxObject(
                name="blue_button",
                size=[0.014, 0.014, 0.005],
                rgba=[0.04, 0.11, 0.95, 1.0],
                joints=[{
                    "type": "slide",
                    "axis": "0 0 -1",
                    "limited": "true",
                    "range": "0 0.015",
                    "solreflimit": "0.004 1",
                    "solimplimit": "0.95 0.99 0.001",
                    "damping": "0.8",
                    "stiffness": "450",
                }],
            )
            self.button.get_obj().set("pos", _xml_numbers((*start_xy, 0.829)))
            self.model.merge_objects([self.button])
            self.model.mujoco_objects.append(self.button)
            SubElement(
                self.model.worldbody,
                "camera",
                name=BUTTON_CAMERA,
                pos="0.02 -0.48 1.27",
                quat="0.913 0.407 0 0",
            )

        def _setup_references(self):
            super()._setup_references()
            self.slider_contacts = self.slider.contact_geoms + list(FACES)
            self.slider_body = self.sim.model.body_name2id(self.slider.root_body)
            self.contact_force = np.zeros(6)
            pin = self.sim.model.geom_name2id(PIN)
            self.stop_pair = frozenset((pin, self.sim.model.geom_name2id(STOP)))
            self.pawl_pair = frozenset((pin, self.sim.model.geom_name2id(PAWL)))
            if reach_evidence:
                model = self.sim.model
                gripper = self.robots[0].gripper
                self.slider_geom_ids = {model.geom_name2id(name) for name in self.slider_contacts}
                self.button_geom_ids = {model.geom_name2id(name) for name in self.button.contact_geoms}
                self.gripper_geom_ids = {model.geom_name2id(name) for name in gripper.contact_geoms}
                self.arm_geom_ids = {
                    model.geom_name2id(name) for name in self.robots[0].robot_model.contact_geoms
                }
                self.wrist_geom_ids = {
                    geom for geom in self.arm_geom_ids
                    if model.body_id2name(model.geom_bodyid[geom]).endswith(("link6", "link7"))
                }
                if not self.wrist_geom_ids:
                    raise ValueError("Panda wrist collision meshes could not be bound")

        def _reset_internal(self):
            super()._reset_internal()
            self.gripper_contact_steps = 0
            self.first_gripper_contact_step = None
            self.first_wrong_contact_step = None
            self.wrong_stop_steps = 0
            self.max_wrong_stop_normal_force_n = 0.0
            self.wrong_branch_peak_m = 0.0
            self.wrong_branch_backoff_m = 0.0
            self.first_wrong_unload_step = None
            self.first_native_open_step = None
            self.open_peak_m = 0.0
            self.peak_pawl_down_m = 0.0
            self.first_pawl_contact_step = None
            self.peak_pawl_normal_force_n = 0.0
            self.lock_streak = 0
            self.first_latched_open_step = None
            self.locked_steps = 0
            self.button_contact_steps = 0
            self.first_button_contact_step = None
            self.first_button_contact_while_locked_step = None
            self.press_peak_m = 0.0
            self.press_peak_while_locked_m = 0.0
            self.first_press_step = None
            self.lock_loss_after_press_steps = 0
            self.contact_samples = []
            self.reach_samples = []
            self.first_arm_recontact = None
            self.first_bearing_loss_step = None

        def _observe_reach_contacts(self):
            model, data = self.sim.model, self.sim.data
            robot_geoms = self.gripper_geom_ids | self.arm_geom_ids
            for index in range(data.ncon):
                contact = data.contact[index]
                geom_a, geom_b = contact.geom1, contact.geom2
                if geom_a not in robot_geoms:
                    geom_a, geom_b = geom_b, geom_a
                if geom_a in robot_geoms and geom_b in self.slider_geom_ids:
                    if self.first_arm_recontact is None:
                        self.first_arm_recontact = {
                            "step": self.timestep,
                            "simulator_s": float(data.time),
                            "robot_geom": model.geom_id2name(geom_a),
                            "slider_geom": model.geom_id2name(geom_b),
                        }
                if geom_a in self.gripper_geom_ids and geom_b in self.button_geom_ids:
                    self.action_button_peak_m = max(self.action_button_peak_m, self._joint(self.button.joints[0]))

        def _pre_action(self, action, policy_step=False):
            if reach_evidence:
                if policy_step:
                    self.action_button_peak_m = 0.0
                if self.first_latched_open_step is not None:
                    self._observe_reach_contacts()
            return super()._pre_action(action, policy_step)

        def _slider_clearance(self, robot_geoms):
            model, data = self.sim.model._model, self.sim.data._data
            return min(
                mujoco.mj_geomDistance(model, data, robot, slider, 0.25, None)
                for robot in robot_geoms for slider in self.slider_geom_ids
            )

        def _touching_slider(self):
            return self.check_contact(self.robots[0].gripper, self.slider_contacts)

        def _joint(self, name):
            return float(self.sim.data.get_joint_qpos(name))

        def _contact_forces(self):
            """Return summed native normal loads for the blind stop and pawl."""
            stop_force = pawl_force = 0.0
            for index in range(self.sim.data.ncon):
                contact = self.sim.data.contact[index]
                pair = {contact.geom1, contact.geom2}
                if pair not in (self.stop_pair, self.pawl_pair):
                    continue
                mujoco.mj_contactForce(self.sim.model._model, self.sim.data._data, index, self.contact_force)
                if pair == self.stop_pair:
                    stop_force += self.contact_force[0]
                else:
                    pawl_force += self.contact_force[0]
            return float(stop_force), float(pawl_force)

        def _unloaded_lock(self, u, pawl_down, pawl_force, touching):
            # The pin must be on the square side of the raised pawl, bearing
            # the spring load after the arm has stopped touching the slider.
            return bool(
                u >= max(OPEN_TRAVEL_M, face_m + PIN_RADIUS_M - 0.003)
                and pawl_down <= 0.002
                and pawl_force >= LATCH_FORCE_N
                and not touching
            )

        def _post_action(self, action):
            touching = self._touching_slider()
            if touching:
                self.gripper_contact_steps += 1
                if self.first_gripper_contact_step is None:
                    self.first_gripper_contact_step = self.timestep

            u, v = self._joint(self.slider.joints[0]), self._joint(self.blind_joint)
            stop_force, pawl_force = self._contact_forces()
            self.wrong_branch_peak_m = max(self.wrong_branch_peak_m, v)
            if stop_force >= WRONG_STOP_NORMAL_THRESHOLD_N:
                self.wrong_stop_steps += 1
                self.max_wrong_stop_normal_force_n = max(self.max_wrong_stop_normal_force_n, stop_force)
                if self.first_wrong_contact_step is None:
                    self.first_wrong_contact_step = self.timestep
            if self.first_wrong_contact_step is not None and self.first_native_open_step is None:
                self.wrong_branch_backoff_m = max(self.wrong_branch_backoff_m, self.wrong_branch_peak_m - v)
                if not touching and v <= WRONG_RELEASE_V_M and self.first_wrong_unload_step is None:
                    self.first_wrong_unload_step = self.timestep
            self.open_peak_m = max(self.open_peak_m, u)
            if u >= OPEN_TRAVEL_M and self.first_native_open_step is None:
                self.first_native_open_step = self.timestep

            pawl_down = self._joint(PAWL_JOINT)
            self.peak_pawl_down_m = max(self.peak_pawl_down_m, pawl_down)
            self.peak_pawl_normal_force_n = max(self.peak_pawl_normal_force_n, pawl_force)
            if self.first_pawl_contact_step is None and pawl_force >= LATCH_FORCE_N:
                self.first_pawl_contact_step = self.timestep
            unloaded_lock = self._unloaded_lock(u, pawl_down, pawl_force, touching)
            self.lock_streak = self.lock_streak + 1 if unloaded_lock else 0
            if unloaded_lock:
                self.locked_steps += 1
            locked = self.lock_streak >= LATCH_HOLD_STEPS
            was_latched = self.first_latched_open_step is not None
            if locked and self.first_latched_open_step is None:
                self.first_latched_open_step = self.timestep
            if self.first_press_step is not None and not locked:
                self.lock_loss_after_press_steps += 1

            button_touching = self.check_contact(self.robots[0].gripper, self.button)
            stroke = self._joint(self.button.joints[0])
            if reach_evidence and self.first_latched_open_step is not None:
                if was_latched:
                    self._observe_reach_contacts()
                if not unloaded_lock and self.first_bearing_loss_step is None:
                    self.first_bearing_loss_step = self.timestep
                self.reach_samples.append((
                    self.timestep, pawl_force, unloaded_lock,
                    self._slider_clearance(self.gripper_geom_ids),
                    self._slider_clearance(self.wrist_geom_ids),
                    self.action_button_peak_m,
                ))
            if self.gripper_contact_steps or button_touching:
                self.contact_samples.append((
                    self.timestep, u, v, pawl_down, pawl_force, stroke, touching, button_touching, stop_force,
                ))
            if button_touching:
                self.button_contact_steps += 1
                self.press_peak_m = max(self.press_peak_m, stroke)
                if self.first_button_contact_step is None:
                    self.first_button_contact_step = self.timestep
                if locked and self.timestep > self.first_latched_open_step:
                    self.press_peak_while_locked_m = max(self.press_peak_while_locked_m, stroke)
                    if self.first_button_contact_while_locked_step is None:
                        self.first_button_contact_while_locked_step = self.timestep
                    if self.first_press_step is None and stroke >= PRESS_TRAVEL_M:
                        self.first_press_step = self.timestep
            return super()._post_action(action)

        def endpoint(self):
            results = super().endpoint()
            u, v = results["slider_travel_m"], self._joint(self.blind_joint)
            _, pawl_force = self._contact_forces()
            pawl_down = self._joint(PAWL_JOINT)
            slider_touching = self._touching_slider()
            button_touching = self.check_contact(self.robots[0].gripper, self.button)
            button_travel = self._joint(self.button.joints[0])
            latched = (
                self.lock_streak >= LATCH_HOLD_STEPS
                and self._unloaded_lock(u, pawl_down, pawl_force, slider_touching)
            )
            hand_clear = results["hand_clear"] and not (slider_touching or button_touching)
            button_released = not button_touching and button_travel <= 0.003
            successor_complete = (
                latched and self.first_press_step is not None and button_released
                and self.lock_loss_after_press_steps == 0
            )
            results.update(
                slider_contact=slider_touching,
                hand_clear=hand_clear,
                slider_start_world_xy_m=start_xy,
                slider_world_xy_m=tuple(self.sim.data.xpos[self.slider_body, :2].tolist()),
                slider_u_m=u,
                slider_v_m=v,
                slider_peak_open_m=self.open_peak_m,
                slider_return_from_peak_m=self.open_peak_m - u,
                gripper_contact_steps=self.gripper_contact_steps,
                first_gripper_contact_step=self.first_gripper_contact_step,
                first_native_open_step=self.first_native_open_step,
                first_wrong_contact_step=self.first_wrong_contact_step,
                wrong_stop_steps=self.wrong_stop_steps,
                max_wrong_stop_normal_force_n=self.max_wrong_stop_normal_force_n,
                wrong_branch_peak_m=self.wrong_branch_peak_m,
                wrong_branch_backoff_m=self.wrong_branch_backoff_m,
                first_wrong_unload_step=self.first_wrong_unload_step,
                pawl_face_u_m=face_m,
                pawl_down_m=pawl_down,
                pawl_peak_down_m=self.peak_pawl_down_m,
                pawl_normal_force_n=pawl_force,
                pawl_peak_normal_force_n=self.peak_pawl_normal_force_n,
                first_pawl_contact_step=self.first_pawl_contact_step,
                rail_return_spring_force_n=RETURN_SPRING_N_PER_M * u,
                latched_open=latched,
                first_latched_open_step=self.first_latched_open_step,
                locked_steps=self.locked_steps,
                lock_loss_after_press_steps=self.lock_loss_after_press_steps,
                button_contact=button_touching,
                button_contact_steps=self.button_contact_steps,
                first_button_contact_step=self.first_button_contact_step,
                first_button_contact_while_locked_step=self.first_button_contact_while_locked_step,
                button_travel_m=button_travel,
                peak_press_m=self.press_peak_m,
                peak_press_while_locked_m=self.press_peak_while_locked_m,
                first_press_step=self.first_press_step,
                button_released=button_released,
                successor_complete=successor_complete,
                contact_sample_columns=CONTACT_SAMPLE_COLUMNS,
                contact_samples=tuple(self.contact_samples),
            )
            if reach_evidence:
                results.update(
                    first_arm_recontact=self.first_arm_recontact,
                    first_bearing_loss_step=self.first_bearing_loss_step,
                    reach_sample_columns=(
                        "step", "pawl_force_n", "bearing", "gripper_slider_clearance_m",
                        "wrist_slider_clearance_m", "button_contact_peak_m",
                    ),
                    reach_samples=self.reach_samples,
                )
            return results

        def _check_success(self):
            endpoint = self.endpoint()
            return bool(self.gripper_contact_steps and endpoint["hand_clear"] and endpoint["successor_complete"])

    def make_env(task):
        return SliderLockAndPressButton(
            condition="m1",
            goal=goal,
            robots=task.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=task.camera_names,
            camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE,
            camera_depths=True,
            horizon=max_steps,
            hard_reset=False,
        )

    adapter = SliderInvalidDepthAdapter if invalid_sensor else RobosuiteAdapter
    return adapter(
        registry=RobosuiteTaskRegistry((TASK,)),
        env_factory=make_env,
        run_observer=recorder,
        camera_height=CAMERA_SIZE,
        camera_width=CAMERA_SIZE,
        horizon=max_steps,
    )


def main() -> int:
    """Run one registered request in the existing worker protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
    execute_episode(
        request,
        args.output_root,
        task=TASK,
        adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
