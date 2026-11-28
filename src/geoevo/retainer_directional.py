"""Normal-closed retainer worker with source inspection or a directional successor."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.retainer_directional_policy import (
    CORRIDOR_INNER_M,
    CORRIDOR_OUTER_M,
    CORRIDOR_X_M,
    CORRIDOR_Z_MAX_M,
    CORRIDOR_Z_MIN_M,
    DIRECTIONS,
    GOALS,
    GRASP_FRAME_PHASES,
    HANDOFF_TTL_STEPS,
    MAX_OPEN_M,
    MIN_OPEN_M,
    READOUT_MARGIN_M,
    SCORING_VERSION,
    STABLE_STEPS,
    UNLOAD_FRAME_PHASES,
    VERSION,
)
from geoevo.workorder import bind_workorder, make_workorder

WORKER_MODULE = "geoevo.retainer_directional"
MAX_STEPS = 1100
TIMEOUT_S = 210
CONDITIONS = ("retained", "returning")
# A lower spring and dry friction keep the second condition from having the
# historical returning task's unconditionally closed relaxed state.
PASSIVE_SETTINGS = {"retained": (0., 4.5), "returning": (12., .95)}
FRAME = "robot0_base"
SIDE_VIEW = "retainer_sideview"


def public_workorder(goal):
    """Define both target directions and the opening-only source goal."""
    if goal not in GOALS:
        raise ValueError(f"Unknown directional retainer work order: {goal}")
    side = DIRECTIONS.get(goal)
    objects = {"carrier": "red_tab_carrier", "payload": "green_cube", "receiver": "blue_pad"}
    successor = {"kind": "none"}
    instruction = (
        "Open the closed carrier at least 60 mm with the red tab, unload without displacing "
        "the green cube, check that the opening holds, and clear the mechanism."
    )
    if side is not None:
        successor = {
            "kind": "pick_place", "object": "payload", "destination": "receiver",
            "direction": {"from_vector": [0, side, 0], "frame": FRAME},
            "valid_for": {"value": HANDOFF_TTL_STEPS, "unit": "control_step"},
            "corridor": {
                "outer_offset_m": CORRIDOR_OUTER_M, "inner_offset_m": CORRIDOR_INNER_M,
                "max_lateral_error_m": CORRIDOR_X_M,
                "height_above_payload_center_m": [CORRIDOR_Z_MIN_M, CORRIDOR_Z_MAX_M],
            },
        }
        instruction += (
            f" Keep the opening held through lift. Enter from {'+Y (left)' if side > 0 else '-Y (right)'} "
            "in the robot base, cross the side corridor, grasp the cube, and release it stably "
            "on the blue pad before lifting clear."
        )
    return make_workorder(
        WORKER_MODULE, goal, objects=objects, reference={"role": "carrier", "frame": FRAME},
        targets=({"metric": "opening_from_closed", "object": "carrier", "unit": "m",
                  "bound": "min", "value": MIN_OPEN_M},),
        limits=(
            {"metric": "maximum_travel", "object": "carrier", "unit": "m",
             "bound": "max", "value": MAX_OPEN_M},
            {"metric": "no_payload_displacement_before_pick", "object": "payload", "expected": True},
        ),
        stability={
            "steps": STABLE_STEPS, "unit": "control_step",
            "predicates": ["unloaded", "opening_held", "payload_supported"],
            "opening_range_tolerance_m": READOUT_MARGIN_M,
        },
        successor=successor,
        clearance=({"metric": "released_hand_clear", "expected": True},),
        instruction=instruction, source="registered_directional_goal",
    )


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False, public_workorder=None,
                 side_view=False):
    """Extend the legacy closed-carrier plant with independent native geometry."""
    from xml.etree.ElementTree import SubElement

    import numpy as np
    from robosuite import macros
    from robosuite.controllers import load_controller_config
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    from cap_harness.robosuite.adapter import RobosuiteAdapter
    from cap_harness.robosuite.registry import RobosuiteTaskRegistry
    from geoevo.retainer_task import DECK_Z, PAYLOAD_HALF, TASK, SlidingRetainerPickPlace
    from geoevo.robosuite_bridge import CAMERA_SIZE
    from geoevo.workorder import PublicWorkOrderAdapter

    order = bind_workorder(WORKER_MODULE, goal, public_workorder)
    if condition not in CONDITIONS or invalid_sensor:
        raise ValueError("Unknown directional retainer assignment")
    metadata = replace(TASK, task_name="retainer_directional", language=order["instruction"])

    class DirectionalEnvironment(SlidingRetainerPickPlace):
        def _load_model(self):
            super()._load_model()
            if side_view:
                SubElement(self.model.worldbody, "camera", name=SIDE_VIEW, mode="fixed", fovy="43",
                           pos="0.58 0.22 1.24", quat="0.51651888 0.28783359 0.39256167 0.70445397")

        def _setup_references(self):
            super()._setup_references()
            stiffness, friction = PASSIVE_SETTINGS[self.condition]
            self.sim.model.jnt_stiffness[self.tray_joint] = stiffness
            self.sim.model.dof_frictionloss[self.tray_dof] = friction
            self.directional_base = self.sim.model.body_name2id(FRAME)

        def _reset_internal(self):
            super()._reset_internal()
            self.minimum_travel_m = 0.
            self.directional_samples = []

        def _directional_native_sample(self):
            step, travel, _, _, carrier, x, y, z, supported, grasped, _, _, _ = self._read()
            grip = self.robots[0].gripper
            hand = self.sim.data.get_site_xpos(grip.important_sites["grip_site"])
            base_rotation = self.sim.data.body_xmat[self.directional_base].reshape(3, 3)
            offset = base_rotation.T @ (hand - np.asarray((x, y, z)))
            if step == 0 and abs(z - DECK_Z - .007 - PAYLOAD_HALF) <= .003:
                supported = supported or np.linalg.norm(np.asarray((x, y)) - self.cube_start[:2]) <= .003
            return {
                "step": step, "travel_m": travel, "minimum_travel_m": self.minimum_travel_m,
                "hand_from_payload_m": offset.tolist(), "carrier_contact": carrier,
                "payload_contact": bool(self.check_contact(grip, self.cube)),
                "supported": bool(supported), "grasped": grasped,
            }

        def _check_motion_limits(self, travel, substep):
            super()._check_motion_limits(travel, substep)
            self.minimum_travel_m = min(self.minimum_travel_m, travel)

        def step(self, action):
            if not self.directional_samples:
                self.directional_samples.append(self._directional_native_sample())
            self.minimum_travel_m = self.directional_samples[-1]["travel_m"]
            result = super().step(action)
            self.directional_samples.append(self._directional_native_sample())
            return result

        def endpoint(self):
            base = super().endpoint()
            initial = self.directional_samples[0] if self.directional_samples else self._directional_native_sample()
            return {
                **base, "scoring_version": SCORING_VERSION, "directional_initial": initial,
                "directional_samples": self.directional_samples.copy() or [initial],
            }

    class DirectionalAdapter(PublicWorkOrderAdapter, RobosuiteAdapter):
        _during_step = False

        def native_step(self, action):
            self._during_step = True
            try:
                return super().native_step(action)
            finally:
                self._during_step = False

        def get_observation(self):
            obs = super().get_observation()
            if not side_view or self._during_step:
                return obs
            sim = self._require_env().sim
            rgb, depth = sim.render(camera_name=SIDE_VIEW, width=CAMERA_SIZE, height=CAMERA_SIZE, depth=True)
            convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
            raw = self._raw_observation
            rgb_key, depth_key = f"{SIDE_VIEW}_image", f"{SIDE_VIEW}_depth"
            raw[rgb_key], raw[depth_key] = rgb[::convention], depth[::convention]
            try:
                side = self._camera_observation(SIDE_VIEW)
            finally:
                del raw[rgb_key], raw[depth_key]
            return replace(obs, cameras={**obs.cameras, SIDE_VIEW: side})

    def make_environment(task):
        return DirectionalEnvironment(
            condition=condition, seed=seed, robots=task.robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            initialization_noise=None, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=task.camera_names, camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE,
            camera_depths=True, horizon=max_steps, hard_reset=False,
        )

    return DirectionalAdapter(
        public_workorder=order, registry=RobosuiteTaskRegistry((metadata,)), env_factory=make_environment,
        run_observer=recorder, camera_height=CAMERA_SIZE, camera_width=CAMERA_SIZE, horizon=max_steps,
    )


def execute(request, output_root, *, adapter_factory=make_adapter, prepare_program=None):
    """Use the normal CaP episode, same-run history and host score."""
    from geoevo.retainer_directional_score import evaluate, project
    from geoevo.retainer_task import TASK, host_constraints

    if request.workorder is None or request.version != VERSION:
        raise ValueError("Directional retainer requires a versioned, structured request")
    order = bind_workorder(WORKER_MODULE, request.goal, request.workorder)
    metadata = replace(TASK, task_name="retainer_directional", language=order["instruction"])
    adapter_options = {"seed": request.seed}
    if (request.sampling or {}).get("retainer_side_view") is True:
        adapter_options["side_view"] = True
        metadata = replace(metadata, camera_names=(*metadata.camera_names, SIDE_VIEW))
    execute_episode(
        request, output_root, task=metadata,
        adapter_factory=partial(adapter_factory, **adapter_options), public_workorder=order,
        save_public_entry=True,
        save_public_stages=("before_q", "after_stroke", "after_u", "opening_window_begin", "opening_window_end",
                            *UNLOAD_FRAME_PHASES, *GRASP_FRAME_PHASES),
        host_constraint_events=host_constraints, host_evaluate=partial(evaluate, goal=request.goal),
        host_project=project, prepare_program=prepare_program,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest.from_dict(json.loads((args.output_root / "request.json").read_text()))
    execute(request, args.output_root)


if __name__ == "__main__":
    main()
