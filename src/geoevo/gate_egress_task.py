"""Use the frozen diversion fixture and retain axial contact evidence on the host."""

import argparse
from functools import partial
from pathlib import Path

import mujoco
from robosuite.controllers import load_controller_config

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo.decision_window_gate_task import (
    CAMERA_SIZE,
    CONDITIONS,
    GOAL,
    MAX_STEPS,
    PUBLIC_SNAPSHOTS,
    TASK,
    TIMEOUT_S,
    host_constraints,
)
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.gate_access_report import RED_PUSHES
from geoevo.gate_access_task import CONTACT_COLUMNS, GateAccessDiversionGate
from geoevo.gate_egress_policy import VERSION
from geoevo.m3_supplement import read

__all__ = ("GOAL", "MAX_STEPS", "TIMEOUT_S", "VERSION", "make_adapter")

WORKER_MODULE = "geoevo.gate_egress_task"


class GateEgressDiversionGate(GateAccessDiversionGate):
    def _read_events(self, sample, substep):
        super(GateAccessDiversionGate, self)._read_events(sample, substep)
        self._contact_substeps += 1
        model, data = self.sim.model._model, self.sim.data._data
        step, clock, gate, chute, release, stopper = sample[:6]
        for index, contact in enumerate(data.contact[:data.ncon]):
            first, second = int(contact.geom1), int(contact.geom2)
            # The contact normal points from geom1 to geom2.
            direction = 1
            if second in self._contact_gripper:
                first, second = second, first
                direction = -1
            if first not in self._contact_gripper or second not in self._contact_others:
                continue
            geom, surface = self._contact_gripper[first]
            force = self._contact_force
            mujoco.mj_contactForce(model, data, index, force)
            self._contact_samples.append((
                step, substep, clock, geom, surface, self._contact_others[second],
                tuple(map(float, contact.pos)), float(contact.dist), float(force[0]),
                gate, chute, release, stopper, direction * float(contact.frame[0]),
            ))

    def endpoint(self):
        return {**super().endpoint(),
                "contact_sample_columns": (*CONTACT_COLUMNS, "directed_normal_x")}


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if max_steps != MAX_STEPS or condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown egress assignment")

    def make_environment(metadata):
        return GateEgressDiversionGate(
            condition=condition, seed=seed, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE, camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return RobosuiteAdapter(
        registry=RobosuiteTaskRegistry((TASK,)), env_factory=make_environment,
        run_observer=recorder, camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE, horizon=max_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**read(args.output_root / "request.json"))
    if request.version != VERSION or request.timeout_s != TIMEOUT_S:
        raise ValueError("Egress worker requires the frozen motion revision and time limit")
    snapshots = tuple(dict.fromkeys(PUBLIC_SNAPSHOTS + tuple(
        f"{prefix}_{phase}" for prefix in (*RED_PUSHES, "release") for phase in ("loaded", "withdrawn")
    )))
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=snapshots, host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
