"""Frozen v2 diversion physics with host-only gripper contact diagnostics."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import mujoco
import numpy as np
from robosuite.controllers import load_controller_config

from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo.decision_window_gate_diagnostic import ReachableHandleDiversionGate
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

__all__ = ("GOAL", "MAX_STEPS", "TIMEOUT_S", "make_adapter")

VERSION = "diversion-gate-v3-wrist"
WORKER_MODULE = "geoevo.gate_access_task"
QUALIFICATION_MODULE = "geoevo.gate_access_report"
CONTACT_COLUMNS = (
    "step", "substep", "native_s", "gripper_geom", "gripper_surface", "other_geom",
    "position_world_m", "distance_m", "normal_force_n", "gate_handle_m",
    "chute_rad", "release_handle_m", "stopper_m",
)


def _gripper_surface(name: str) -> str:
    if name.endswith("hand_collision"):
        return "palm"
    if name.endswith(("finger1_pad_collision", "finger2_pad_collision")):
        return "fingerpad"
    return "finger"


class GateAccessDiversionGate(ReachableHandleDiversionGate):
    def _setup_references(self):
        super()._setup_references()
        name = self.sim.model.geom_id2name
        self._contact_gripper = {
            ident: (name(ident), _gripper_surface(name(ident))) for ident in self.robot_geoms
        }
        self._contact_others = {
            ident: name(ident) for ident in self.fixture_geoms | self.part_geoms
        }

    def _reset_internal(self):
        super()._reset_internal()
        self._contact_samples = []
        self._contact_substeps = 0
        self._contact_force = np.empty(6)

    def _read_events(self, sample, substep):
        super()._read_events(sample, substep)
        self._contact_substeps += 1
        model, data = self.sim.model._model, self.sim.data._data
        step, clock, gate, chute, release, stopper = sample[:6]
        force = self._contact_force
        for index, contact in enumerate(data.contact[:data.ncon]):
            first, second = int(contact.geom1), int(contact.geom2)
            if second in self._contact_gripper:
                first, second = second, first
            if first not in self._contact_gripper or second not in self._contact_others:
                continue
            geom, surface = self._contact_gripper[first]
            mujoco.mj_contactForce(model, data, index, force)
            self._contact_samples.append((
                step, substep, clock, geom, surface, self._contact_others[second],
                tuple(map(float, contact.pos)), float(contact.dist), float(force[0]),
                gate, chute, release, stopper,
            ))

    def endpoint(self):
        return {
            **super().endpoint(),
            "contact_sample_columns": CONTACT_COLUMNS,
            "contact_samples": list(self._contact_samples),
            "contact_integrator_substeps": self._contact_substeps,
            "expected_substeps_per_control": int(self.control_timestep / self.model_timestep),
        }


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if condition not in CONDITIONS or goal != GOAL or invalid_sensor:
        raise ValueError("Unknown diversion gate assignment")

    def make_environment(metadata):
        return GateAccessDiversionGate(
            condition=condition, seed=seed, robots=metadata.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=metadata.camera_names, camera_heights=CAMERA_SIZE,
            camera_widths=CAMERA_SIZE, camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return RobosuiteAdapter(
        registry=RobosuiteTaskRegistry((TASK,)), env_factory=make_environment,
        run_observer=recorder, camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE,
        horizon=max_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
    if request.version != VERSION:
        raise ValueError(f"Gate worker requires version {VERSION}")
    snapshots = PUBLIC_SNAPSHOTS + tuple(
        f"{prefix}_{phase}"
        for prefix in ("q", "inline", "control_first", "control_redirect",
                       "reference_first", "reference_redirect", "release")
        for phase in ("loaded", "withdrawn")
        if f"{prefix}_{phase}" not in PUBLIC_SNAPSHOTS
    )
    execute_episode(
        request, args.output_root, task=TASK, adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True, save_public_stages=snapshots, host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
