"""A bounded spring-button successor following the original bearing rail latch."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo import m3_lock_scene
from geoevo.experiments import ExperimentRequest, execute_episode
from geoevo.m3_lock_reach import reach_constraints
from geoevo.open_task_policy import (
    INITIAL_QS,
    INITIAL_US,
    PUBLIC_API,
    SHARED_FREE_SOURCE,
    SHARED_Q,
    compile_free,
    compile_route,
    public_helpers,
)

__all__ = (
    "INITIAL_QS", "INITIAL_US", "PUBLIC_API", "SHARED_FREE_SOURCE", "SHARED_Q",
    "compile_free", "compile_route", "public_helpers",
)

VERSION = "stop-lock-bounded-spring-v1"
GOAL = "open_lock_press_bounded"
WORKER_MODULE = "geoevo.open_task"
MAX_STEPS = 900
TIMEOUT_S = 240
BUTTON_LIMIT_M = 0.015
STIFFNESS_N_PER_M = {
    "compliant": 160.0,
    "stiff": 950.0,
    "very-compliant": 90.0,
    "very-stiff": 1600.0,
}
CONDITIONS = tuple(STIFFNESS_N_PER_M)
TASK = replace(
    m3_lock_scene.TASK,
    task_name="slider_lock_and_press_bounded_button",
    language=(
        "Open the red slider by at least 75 mm and release it so the latch holds it open. "
        "With the latch bearing, press the exposed blue button at least 9 mm and keep its "
        "actual travel at or below 15 mm, release it within 3 mm of rest, then lift clear. "
        "Maintain the bearing latch and avoid touching the slider after latching."
    ),
)


class BoundedLockEnvironment:
    """Change only the passive joint stiffness and record the true travel cap."""

    def __init__(self, native, stiffness, rail):
        self.native = native
        self.stiffness = stiffness
        self.rail = rail

    def __getattr__(self, name):
        return getattr(self.native, name)

    def reset(self):
        model = self.sim.model
        joint = self.button.joints[0]
        joint_id = model.joint_name2id(joint)
        if float(model.jnt_range[joint_id, 1]) != BUTTON_LIMIT_M:
            raise ValueError("Registered travel cap differs from the existing guide")
        model.jnt_stiffness[joint_id] = self.stiffness
        self.button_qpos = model.get_joint_qpos_addr(joint)
        self.substep = 0
        self.first_overtravel = None
        self.button_samples = []
        return self.native.reset()

    def step(self, action):
        sim = self.sim
        native_step = sim.step
        first = self.substep + 1
        action_peak = 0.0

        def record_substep():
            nonlocal action_peak
            native_step()
            self.substep += 1
            travel = float(sim.data.qpos[self.button_qpos])
            action_peak = max(action_peak, travel)
            if self.first_overtravel is None and travel > BUTTON_LIMIT_M:
                self.first_overtravel = (self.timestep, self.substep)

        sim.step = record_substep
        try:
            result = self.native.step(action)
        finally:
            del sim.step
        self.button_samples.append((self.timestep, first, self.substep, action_peak))
        return result

    def endpoint(self):
        result = self.native.endpoint()
        result.update(
            button_stiffness_n_per_m=self.stiffness,
            rail_orientation=self.rail,
            button_travel_limit_m=BUTTON_LIMIT_M,
            first_button_overtravel=self.first_overtravel,
            button_integrator_sample_columns=(
                "step", "first_substep", "last_substep", "peak_travel_m",
            ),
            button_integrator_samples=self.button_samples,
        )
        return result

    def _check_success(self):
        return self.native._check_success() and self.first_overtravel is None


def host_constraints(endpoint):
    yield from reach_constraints(endpoint)
    if endpoint["first_button_overtravel"] is not None:
        yield "button_overtravel"


def make_adapter(recorder, *, max_steps, condition, goal, seed, invalid_sensor=False):
    if condition not in STIFFNESS_N_PER_M or goal != GOAL:
        raise ValueError(f"Unknown bounded-lock assignment {(condition, goal)}")
    rail = "positive" if seed % 2 else "negative"
    adapter = m3_lock_scene.make_adapter(
        recorder,
        max_steps=max_steps,
        condition=rail,
        goal=m3_lock_scene.GOAL,
        seed=seed,
        invalid_sensor=invalid_sensor,
        reach_evidence=True,
    )
    original_factory = adapter._env_factory

    def make_environment(metadata):
        return BoundedLockEnvironment(original_factory(metadata), STIFFNESS_N_PER_M[condition], rail)

    adapter.registry = RobosuiteTaskRegistry((TASK,))
    adapter._env_factory = make_environment
    return adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    request = ExperimentRequest(**json.loads((args.output_root / "request.json").read_text()))
    execute_episode(
        request,
        args.output_root,
        task=TASK,
        adapter_factory=partial(make_adapter, seed=request.seed),
        save_public_entry=True,
        save_public_stages=("before_q", "after_q"),
        host_constraint_events=host_constraints,
    )


if __name__ == "__main__":
    main()
