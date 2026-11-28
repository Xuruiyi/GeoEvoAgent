"""Robosuite host for a slider with a hidden, spring-return blind branch."""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
from xml.etree.ElementTree import SubElement

from cap_harness.robosuite.registry import RobosuiteTaskMetadata, RobosuiteTaskRegistry
from geoevo.constraint_scene import CONDITIONS, geometry_offset
from geoevo.experiments import ExperimentRequest, execute_episode

CAMERA = "agentview"
CAMERA_SIZE = 128
TASK = RobosuiteTaskMetadata(
    task_name="blind_branch_slider_open_and_clear",
    environment="BlindBranchSliderOpenAndClear",
    language="Push the red slider open along its rail, then lift the hand clear of it.",
    robots=("Panda",),
    camera_names=(CAMERA,),
    family="geoevo_mechanism",
)
WORKER_MODULE = "geoevo.stop_scene"

PIN = "blind_branch_pin"
CORNER = "blind_branch_corner"
STOP = "blind_branch_stop"
FACES = ("slider_push_negative", "slider_push_positive")
PIN_RADIUS_M = 0.004
PIN_Z_M = 0.778
WRONG_STOP_NORMAL_THRESHOLD_N = 0.5
WRONG_RELEASE_V_M = 0.009


def _xml_numbers(values):
    return " ".join(str(value) for value in values)


def _add_keyway(body, worldbody, start_xy, sign):
    """Build the blocked quadrant and blind end beneath the common tabletop."""
    c = math.sqrt(0.5)
    center = (start_xy[0], start_xy[1], 0.88)
    body.set("pos", _xml_numbers(center))
    long_axis = (c, sign * c, 0)
    blind_axis = (c, -sign * c, 0)
    joint = body.find("joint")
    joint.set("axis", _xml_numbers(long_axis))
    blind_joint = "red_slider_blind_branch"
    SubElement(
        body,
        "joint",
        name=blind_joint,
        type="slide",
        axis=_xml_numbers(blind_axis),
        limited="true",
        range="0 0.05",
        stiffness="260",
        damping="3.0",
        frictionloss="0.12",
    )

    SubElement(
        body,
        "geom",
        name=PIN,
        type="cylinder",
        pos=_xml_numbers((0, 0, PIN_Z_M - center[2])),
        size=_xml_numbers((PIN_RADIUS_M, 0.008)),
        mass="0.012",
        group="0",
        contype="2",
        conaffinity="0",
        rgba="0 0 0 0",
        friction="0.1 0.005 0.0001",
    )
    for name, (u0, u1), (v0, v1) in (
        (CORNER, (0.020, 0.145), (0.013, 0.075)),
        (STOP, (-0.010, 0.025), (0.025, 0.045)),
    ):
        u, v = (u0 + u1) / 2, (v0 + v1) / 2
        position = (start_xy[0] + c * (u + v), start_xy[1] + sign * c * (u - v), PIN_Z_M)
        SubElement(
            worldbody,
            "geom",
            name=name,
            type="box",
            pos=_xml_numbers(position),
            size=_xml_numbers(((u1 - u0) / 2, (v1 - v0) / 2, 0.010)),
            euler=_xml_numbers((0, 0, sign * math.pi / 4)),
            group="0",
            contype="0",
            conaffinity="2",
            rgba="0 0 0 0",
            friction="0.1 0.005 0.0001",
            solref="0.008 1",
            solimp="0.95 0.99 0.001",
        )
    return blind_joint


def _add_push_faces(body):
    """Add identical inclined contacts on either shoulder of the slider."""
    for side, name in zip((-1, 1), FACES, strict=True):
        attributes = {
            "type": "box",
            "pos": _xml_numbers((-0.032, side * 0.026, 0.020)),
            "size": "0.011314 0.003 0.032",
            "euler": _xml_numbers((0, 0, -side * math.pi / 4)),
        }
        SubElement(
            body,
            "geom",
            name=name,
            **attributes,
            mass="0.025",
            group="0",
            contype="1",
            conaffinity="1",
            rgba="0 0 0 0",
        )
        SubElement(
            body,
            "geom",
            name=f"{name}_visual",
            **attributes,
            mass="0",
            group="1",
            contype="0",
            conaffinity="0",
            rgba="0.92 0.05 0.05 1",
        )


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    """Construct an independent episode and keep mechanical scoring on the host."""
    import mujoco
    import numpy as np
    from robosuite.controllers import load_controller_config

    from geoevo.robosuite_bridge import (
        OPEN_TRAVEL_M,
        RobosuiteAdapter,
        SliderInvalidDepthAdapter,
        SliderOpenAndClear,
    )

    if condition not in CONDITIONS or goal != "open_clear":
        raise ValueError(f"unknown blind branch fixture assignment {(condition, goal)}")
    offset_x, offset_y = geometry_offset(seed)
    start_xy = (0.02 + offset_x, offset_y)
    sign = 1 if condition == "positive" else -1

    class BlindBranchSliderOpenAndClear(SliderOpenAndClear):
        def _load_model(self):
            super()._load_model()
            body = self.slider.get_obj()
            self.blind_joint = _add_keyway(body, self.model.worldbody, start_xy, sign)
            _add_push_faces(body)

        def _setup_references(self):
            super()._setup_references()
            self.slider_contacts = self.slider.contact_geoms + list(FACES)
            self.slider_body = self.sim.model.body_name2id(self.slider.root_body)
            self.stop_pair = frozenset(self.sim.model.geom_name2id(name) for name in (PIN, STOP))
            self.contact_force = np.zeros(6)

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

        def _touching_slider(self):
            return self.check_contact(self.robots[0].gripper, self.slider_contacts)

        def _stop_normal_force(self):
            normal_force = 0.0
            for index in range(self.sim.data.ncon):
                contact = self.sim.data.contact[index]
                if {contact.geom1, contact.geom2} == self.stop_pair:
                    mujoco.mj_contactForce(
                        self.sim.model._model, self.sim.data._data, index, self.contact_force
                    )
                    normal_force += self.contact_force[0]
            return float(normal_force)

        def _post_action(self, action):
            touching = self._touching_slider()
            if touching:
                self.gripper_contact_steps += 1
                if self.first_gripper_contact_step is None:
                    self.first_gripper_contact_step = self.timestep

            v = float(self.sim.data.get_joint_qpos(self.blind_joint))
            self.wrong_branch_peak_m = max(self.wrong_branch_peak_m, v)
            force = self._stop_normal_force()
            if force >= WRONG_STOP_NORMAL_THRESHOLD_N:
                self.wrong_stop_steps += 1
                self.max_wrong_stop_normal_force_n = max(self.max_wrong_stop_normal_force_n, force)
                if self.first_wrong_contact_step is None:
                    self.first_wrong_contact_step = self.timestep
            if self.first_wrong_contact_step is not None and self.first_native_open_step is None:
                self.wrong_branch_backoff_m = max(
                    self.wrong_branch_backoff_m, self.wrong_branch_peak_m - v
                )
                if not touching and v <= WRONG_RELEASE_V_M and self.first_wrong_unload_step is None:
                    self.first_wrong_unload_step = self.timestep

            u = float(self.sim.data.get_joint_qpos(self.slider.joints[0]))
            if u >= OPEN_TRAVEL_M and self.first_native_open_step is None:
                self.first_native_open_step = self.timestep
            return super()._post_action(action)

        def endpoint(self):
            scores = super().endpoint()
            touching = self._touching_slider()
            hand_clear = scores["hand_clear"] and not touching
            scores.update(
                slider_contact=touching,
                hand_clear=hand_clear,
                successor_complete=hand_clear,
                slider_start_world_xy_m=tuple(
                    self.sim.model.body_pos[self.slider_body, :2].tolist()
                ),
                slider_world_xy_m=tuple(self.sim.data.xpos[self.slider_body, :2].tolist()),
                slider_u_m=scores["slider_travel_m"],
                slider_v_m=float(self.sim.data.get_joint_qpos(self.blind_joint)),
                gripper_contact_steps=self.gripper_contact_steps,
                first_gripper_contact_step=self.first_gripper_contact_step,
                first_wrong_contact_step=self.first_wrong_contact_step,
                wrong_stop_steps=self.wrong_stop_steps,
                max_wrong_stop_normal_force_n=self.max_wrong_stop_normal_force_n,
                wrong_branch_peak_m=self.wrong_branch_peak_m,
                wrong_branch_backoff_m=self.wrong_branch_backoff_m,
                first_wrong_unload_step=self.first_wrong_unload_step,
                first_native_open_step=self.first_native_open_step,
            )
            return scores

        def _check_success(self):
            return self.gripper_contact_steps > 0 and super()._check_success()

    def make_env(task):
        return BlindBranchSliderOpenAndClear(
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
