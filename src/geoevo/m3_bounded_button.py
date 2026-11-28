"""Host scoring of the bounded-travel M3 spring-button supplement."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cap_harness.robosuite.registry import RobosuiteTaskRegistry
from geoevo import m3_task
from geoevo.experiments import ExperimentRequest, execute_episode

if TYPE_CHECKING:
    from cap_harness.artifacts import RunRecorder
    from cap_harness.robosuite.adapter import RobosuiteAdapter

VERSION = "slider-spring-button-bounded-v1"
WORKER_MODULE = "geoevo.m3_bounded_button"
GOAL = "open_press_bounded"
CONDITIONS = m3_task.CONDITIONS
MAX_STEPS = m3_task.MAX_STEPS
TIMEOUT_S = m3_task.TIMEOUT_S
PRESS_TRAVEL_M = m3_task.PRESS_TRAVEL_M
PRESS_LIMIT_M = 0.015  # Nominal upper end of the existing button guide's stroke.
RELEASE_TRAVEL_M = 0.001  # Includes the soft button's gravity sag at rest.
EVIDENCE_PATH = "evaluation/button-steps.jsonl"

TASK = replace(
    m3_task.TASK,
    task_name="slider_reveal_and_press_button_bounded",
    language=(
        "Open the red slider at least 75 mm. Then press the revealed blue button "
        "at least 9 mm, let it return within 1 mm of rest, and lift the hand "
        "clear while the slider stays open. At any time after opening, actual "
        "button travel beyond 15 mm fails the request even if the button returns. "
        "The request has at most 500 control steps and 150 wall seconds."
    ),
)


class _BoundedButtonEnvironment:
    """Apply the independent scorer while retaining the v6 native environment."""

    def __init__(self, native: Any, recorder: RunRecorder | None, open_travel_m: float):
        self._native = native
        self._recorder = recorder
        self._open_travel_m = open_travel_m
        self._trace = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)

    def reset(self):
        observations = self._native.reset()
        model = self.sim.model
        self._slider_qpos = model.get_joint_qpos_addr(self.slider.joints[0])
        self._button_qpos = model.get_joint_qpos_addr(self.button.joints[0])
        nominal_limit_m = float(model.jnt_range[model.joint_name2id(self.button.joints[0]), 1])
        if nominal_limit_m != PRESS_LIMIT_M:
            raise ValueError("registered travel limit differs from the v6 button guide")
        self._substep = 0
        self._first_open_step = self._first_open_substep = None
        self._first_button_contact_step = None
        self._first_press_step = self._first_press_substep = None
        self._first_overtravel_step = self._first_overtravel_substep = None
        self._peak_after_open_m = self._contact_peak_after_open_m = 0.0
        if self._recorder is not None:
            self._trace = (self._recorder.root / EVIDENCE_PATH).open("w", encoding="utf-8")
        return observations

    def step(self, action):
        sim = self.sim
        native_step = sim.step
        first_substep = self._substep + 1
        action_peak_m = action_contact_peak_m = None
        action_touched = False

        def observe_substep():
            nonlocal action_peak_m, action_contact_peak_m, action_touched
            native_step()
            self._substep += 1
            slide = float(sim.data.qpos[self._slider_qpos])
            travel = float(sim.data.qpos[self._button_qpos])
            gripper_touching = self.check_contact(self.robots[0].gripper, self.button)
            action_touched |= gripper_touching
            if gripper_touching and self._first_button_contact_step is None:
                self._first_button_contact_step = self.timestep
            if self._first_open_substep is None:
                if slide >= self._open_travel_m:
                    self._first_open_step = self.timestep
                    self._first_open_substep = self._substep
                return

            action_peak_m = travel if action_peak_m is None else max(action_peak_m, travel)
            self._peak_after_open_m = max(self._peak_after_open_m, travel)
            if travel > PRESS_LIMIT_M and self._first_overtravel_step is None:
                self._first_overtravel_step = self.timestep
                self._first_overtravel_substep = self._substep
            if gripper_touching and slide >= self._open_travel_m:
                action_contact_peak_m = (
                    travel if action_contact_peak_m is None else max(action_contact_peak_m, travel)
                )
                self._contact_peak_after_open_m = max(self._contact_peak_after_open_m, travel)
                if travel >= PRESS_TRAVEL_M and self._first_press_step is None:
                    self._first_press_step = self.timestep
                    self._first_press_substep = self._substep

        # Robosuite applies multiple MuJoCo integrator updates for each control action.
        # Observe each one so an overshoot between control endpoints cannot disappear.
        sim.step = observe_substep
        try:
            result = self._native.step(action)
        finally:
            del sim.step

        if self._trace is not None:
            record = {
                "step_index": self.timestep,
                "first_integrator_step": first_substep,
                "last_integrator_step": self._substep,
                "simulator_time_s": float(sim.data.time),
                "native_action": action.tolist(),
                "slider_travel_m": float(sim.data.qpos[self._slider_qpos]),
                "button_travel_m": float(sim.data.qpos[self._button_qpos]),
                "button_contact": action_touched,
                "action_button_peak_after_open_m": action_peak_m,
                "action_button_contact_peak_after_open_m": action_contact_peak_m,
                "button_travel_limit_violated": self._first_overtravel_step is not None,
            }
            self._trace.write(json.dumps(record, allow_nan=False) + "\n")
            self._trace.flush()
        return result

    def endpoint(self):
        result = self._native.endpoint()
        released = not result["button_contact"] and abs(result["button_travel_m"]) <= RELEASE_TRAVEL_M
        result.update(
            first_open_step=self._first_open_step,
            first_open_integrator_step=self._first_open_substep,
            first_button_contact_step=self._first_button_contact_step,
            first_press_after_open_step=self._first_press_step,
            first_press_after_open_integrator_step=self._first_press_substep,
            first_button_overtravel_step=self._first_overtravel_step,
            first_button_overtravel_integrator_step=self._first_overtravel_substep,
            button_peak_travel_after_open_m=self._peak_after_open_m,
            button_peak_contact_travel_after_open_m=self._contact_peak_after_open_m,
            button_travel_limit_m=PRESS_LIMIT_M,
            button_travel_limit_violated=self._first_overtravel_step is not None,
            button_release_travel_m=RELEASE_TRAVEL_M,
            button_released=released,
            successor_complete=(self._first_press_step is not None and released and result["hand_clear"]),
        )
        return result

    def _check_success(self):
        result = self.endpoint()
        return (
            result["slider_open"]
            and result["slider_contact_steps"] > 0
            and result["successor_complete"]
            and not result["button_travel_limit_violated"]
        )

    def close(self):
        try:
            self._native.close()
        finally:
            if self._trace is not None:
                self._trace.close()


def host_constraint_events(endpoint: dict[str, Any]) -> list[str]:
    """Expose the host's latched travel violation to the episode recorder."""
    return ["button_overtravel"] if endpoint["button_travel_limit_violated"] else []


def make_adapter(
    recorder: RunRecorder | None,
    *,
    max_steps: int,
    condition: str,
    goal: str,
    seed: int,
    invalid_sensor: bool = False,
) -> RobosuiteAdapter:
    """Use the v6 plant and adapter with the new public task and host scoring."""
    from geoevo.robosuite_bridge import OPEN_TRAVEL_M

    if goal != GOAL:
        raise ValueError(f"unknown bounded M3 goal {goal!r}")
    adapter = m3_task.make_adapter(
        recorder, max_steps=max_steps, condition=condition, goal=m3_task.GOAL,
        seed=seed, invalid_sensor=invalid_sensor,
    )
    native_factory = adapter._env_factory

    def make_environment(metadata):
        return _BoundedButtonEnvironment(native_factory(metadata), recorder, OPEN_TRAVEL_M)

    adapter.registry = RobosuiteTaskRegistry((TASK,))
    adapter._env_factory = make_environment
    return adapter


def main() -> int:
    """Run one registered bounded-button episode in its worker process."""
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
        host_constraint_events=host_constraint_events,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
