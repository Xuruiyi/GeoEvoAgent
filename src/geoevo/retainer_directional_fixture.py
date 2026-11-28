"""Synthetic RGB-D and state transitions for the normal directional CaP entry."""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    Observation,
    Pose,
    RobotAction,
    RobotState,
    StepResult,
    TaskContext,
)
from geoevo.experiments import ExperimentRequest
from geoevo.m3_supplement import read
from geoevo.retainer_directional import FRAME, execute, public_workorder
from geoevo.retainer_directional_policy import (
    CORRIDOR_OUTER_M,
    CORRIDOR_X_M,
    MIN_OPEN_M,
    SCORING_VERSION,
)

WORKER_MODULE = "geoevo.retainer_directional_fixture"
CAMERA = "agentview"
CAMERA_XYZ = np.array([.535, .04, .55])
INTRINSICS = np.array([[188., 0., 64.], [0., 188., 64.], [0., 0., 1.]])
CLOSED_TAB = np.array([.529, -.045, -.009])
CLOSED_PAYLOAD = np.array([.500, .037, -.073])
PAD = np.array([.608, .163, -.102])
HOME = np.array([0., math.pi / 16., 0., -math.pi / 1.2, 0., 2.941592653589793, math.pi / 4.])


def _forward(joints):
    """Invert the public synthetic Panda calibration used to request waypoints."""
    yaw, q2, _, q4, _, _, _ = joints
    pitch = .127
    shoulder = q2 + math.atan2(.0825, .316)
    bend = -q4 - math.atan2(.0825, .316) - math.atan2(.0825, .384)
    radial = math.hypot(.316, .0825) * math.sin(shoulder) + math.hypot(.384, .0825) * math.sin(shoulder + bend)
    radial += .088 * math.cos(pitch) + .2035 * math.sin(pitch)
    height = math.hypot(.316, .0825) * math.cos(shoulder) + math.hypot(.384, .0825) * math.cos(shoulder + bend)
    height += .333 + .088 * math.sin(pitch) - .2035 * math.cos(pitch)
    return np.array([radial * math.cos(yaw), radial * math.sin(yaw), height])


class FixtureAdapter:
    """Execute public tools against deterministic synthetic state, without Robosuite starts."""

    arms = ("primary",)
    embodiment = "panda"
    gripper_holds_intermediate = False
    contact_height_tolerance_m = .015

    def __init__(self, recorder, *, condition, goal, public_workorder=None, **_):
        self.native_env = self
        self.recorder = recorder
        self.condition = condition
        self.order = public_workorder
        if self.order is None:
            raise ValueError(f"Fixture requires a structured {goal} order")
        self.joints = HOME.copy()
        self.target = self.joints.copy()
        self.gripper = 1.
        self.closed = False
        self.travel = 0.
        self.rebound_on_release = False
        self.rebounded_travel = .055
        self.closed_tab = CLOSED_TAB.copy()
        self.closed_payload = CLOSED_PAYLOAD.copy()
        self.pad = PAD.copy()
        self.payload = self.closed_payload.copy()
        self.grasped = self.on_pad = False
        self.carrier_contact = self.payload_contact = False
        self.open_step = self.unload_step = self.lift_step = self.place_step = None
        self.unloaded_ticks = self.placed_ticks = 0
        self.samples = []
        self.context = None

    def reset(self, task_ref, seed):
        self.context = TaskContext("robosuite", 0, "retainer_directional", self.order["instruction"],
                                   "geoevo_mechanism", {"public_workorder": self.order})
        self.samples.append(self._sample(0, 0.))
        observation = self.get_observation()
        self.recorder.on_reset(observation, {"task_ref": task_ref, "seed": seed, "evidence_class": "synthetic"})
        return observation

    def get_task_context(self):
        return self.context

    def get_robot_state(self):
        return RobotState(self.joints, np.zeros(7), Pose(_forward(self.joints), [1., 0., 0., 0.], FRAME),
                          self.gripper, FRAME, timestamp_s=(len(self.samples) - 1) / 20)

    def _rgbd(self):
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        depth = np.zeros((128, 128))
        tab = self.closed_tab + np.array([self.travel, 0., 0.])
        top = self.payload + np.array([0., 0., .02])
        for channel, point in enumerate((tab, top, self.pad)):
            x, y, z = point - CAMERA_XYZ
            distance = -z
            col = round(64 + 188 * x / distance)
            row = round(64 - 188 * y / distance)
            patch = np.s_[row - 2:row + 3, col - 2:col + 3]
            rgb[patch] = 0
            rgb[patch + (channel,)] = 215
            depth[patch] = distance
        return CameraObservation(rgb, depth, INTRINSICS, CAMERA, Pose(CAMERA_XYZ, [0., 1., 0., 0.], FRAME),
                                 timestamp_s=(len(self.samples) - 1) / 20)

    def get_observation(self):
        robot = self.get_robot_state()
        return Observation({CAMERA: self._rgbd()}, robot, self.context, robot.timestamp_s)

    def _sample(self, step, minimum):
        return {
            "step": step, "travel_m": self.travel, "minimum_travel_m": minimum,
            "hand_from_payload_m": (_forward(self.joints) - self.payload).tolist(),
            "carrier_contact": bool(self.carrier_contact), "payload_contact": bool(self.payload_contact),
            "supported": self.lift_step is None and not self.grasped, "grasped": self.grasped,
        }

    def _advance(self, step, target_gripper):
        hand = _forward(self.joints)
        previous_travel = self.travel
        tab = self.closed_tab + np.array([self.travel, 0., 0.])
        was_contact = self.carrier_contact
        self.carrier_contact = (abs(hand[1] - tab[1]) < .018
                                and abs(hand[2] - tab[2] + .039) < self.contact_height_tolerance_m) and (
            abs(hand[0] - tab[0] + .024) < .055 and hand[0] >= tab[0] - .029
        )
        if self.carrier_contact and target_gripper == 0.:
            self.travel = max(self.travel, min(.10, float(hand[0] - self.closed_tab[0] + .024)))
            if self.condition == "returning":
                self.rebound_on_release = self.travel < .091
            if self.travel >= MIN_OPEN_M and self.open_step is None:
                self.open_step = step
        elif was_contact and self.rebound_on_release:
            self.travel = min(self.travel, self.rebounded_travel)
        if self.open_step is not None and self.unload_step is None:
            self.unloaded_ticks = 0 if self.carrier_contact else self.unloaded_ticks + 1
            if self.unloaded_ticks >= 3:
                self.unload_step = step
        if self.lift_step is None and not self.grasped:
            self.payload = self.closed_payload + np.array([self.travel, 0., 0.])
        close_enough = np.linalg.norm(hand - self.payload) <= .018
        if target_gripper == 0. and self.gripper == 1. and close_enough:
            self.grasped = True
        if target_gripper == 1. and self.grasped:
            self.grasped = False
            self.on_pad = np.linalg.norm(hand[:2] - self.pad[:2]) <= .023
            if self.on_pad:
                self.payload = self.pad + np.array([0., 0., .02])
        self.gripper = target_gripper
        self.payload_contact = close_enough
        if self.grasped:
            self.payload = hand - np.array([0., 0., .008])
            if self.payload[2] >= -.010 and self.lift_step is None:
                self.lift_step = step
        self.placed_ticks = self.placed_ticks + 1 if self.on_pad and not self.grasped else 0
        if self.placed_ticks >= 4 and self.place_step is None:
            self.place_step = step
        self.samples.append(self._sample(step, min(previous_travel, self.travel)))

    def step(self, action):
        self.recorder.before_step(action)
        command = action.arms["primary"]
        if not np.array_equal(command.target, self.target):
            self.target = command.target.copy()
            self.origin = self.joints.copy()
            self.progress = 0
        if not np.array_equal(self.joints, self.target):
            self.progress += 1
            self.joints = (self.origin + (self.target - self.origin) * self.progress / 8
                           if self.progress < 8 else self.target.copy())
        self._advance(len(self.samples), float(command.gripper_position))
        result = StepResult(ok=True, observation=self.get_observation(), reward=0.)
        self.recorder.after_step(action, result)
        return result

    def set_gripper(self, value, *, arm):
        result = self.step(RobotAction({arm: ArmCommand("joint_position", self.joints, value)}))
        return ExecutionResult(ok=result.ok, steps_executed=1, final_observation=result.observation)

    def endpoint(self):
        hand_clear = bool(_forward(self.joints)[2] >= .079 and not self.carrier_contact and not self.payload_contact)
        return {
            "scoring_version": SCORING_VERSION, "slider_open": self.open_step is not None,
            "open_step": self.open_step, "unload_step": self.unload_step, "lift_step": self.lift_step,
            "place_step": self.place_step, "hand_clear": hand_clear, "placed_ticks": self.placed_ticks,
            "payload_speed_m_per_s": 0., "payload_on_pad": self.on_pad, "payload_grasped": self.grasped,
            "directional_initial": self.samples[0], "directional_samples": self.samples.copy(),
            "physical_violations": {},
        }

    def check_success(self):
        return False  # Independent scorer is authoritative for this task.

    def close(self):
        self.closed = True


class QualificationFixture(FixtureAdapter):
    """Two usable openings with a direction-dependent grasp obstruction."""

    def __init__(self, recorder, *, seed, **kwargs):
        super().__init__(recorder, **kwargs)
        self.closed_payload[1] += (seed % 6 - 3) * .003
        self.pad[0] += (seed % 6 - 3) * .003
        self.payload = self.closed_payload.copy()
        self.rebounded_travel = .079
        self.ingress_side = None

    def _advance(self, step, target_gripper):
        previous_payload = self.payload.copy()
        previous_grasp = self.grasped
        # Both strokes keep a usable opening after release. The hand must
        # physically arrive via the unblocked side to grasp.
        super()._advance(step, target_gripper)
        dx, dy, dz = _forward(self.joints) - previous_payload
        if self.unload_step is not None and self.lift_step is None and (
            abs(dx) <= CORRIDOR_X_M and .012 <= dz <= .098 and CORRIDOR_OUTER_M <= abs(dy) <= .105
        ):
            self.ingress_side = 1 if dy > 0 else -1
        required_side = 1 if self.travel >= .091 else -1
        if self.grasped and not previous_grasp and self.ingress_side != required_side:
            self.grasped = False
            self.payload = previous_payload
            self.samples[-1] = self._sample(step, self.samples[-1]["minimum_travel_m"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest.from_dict(read(args.output_root / "request.json"))
    qualification = (request.sampling or {}).get("qualification_rehearsal") is True
    if request.partition != "directional-fixture" and not (
        qualification and request.partition in ("source-development", "source-qualification", "target-qualification")
    ):
        raise ValueError("Synthetic worker requires a directional-fixture assignment")
    if request.workorder != public_workorder(request.goal):
        raise ValueError("Synthetic worker requires one of the registered example work orders")
    execute(request, args.output_root, adapter_factory=partial(QualificationFixture if qualification else FixtureAdapter))


if __name__ == "__main__":
    main()
